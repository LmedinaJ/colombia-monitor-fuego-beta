import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import support

try:
    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
    from shapely.geometry import box
    HAVE = True
except ImportError:
    HAVE = False

TOML = """
[corrida]
mes = "2025-02"
regiones = [1]
max_escenas = 2

[descarga]
tiles = ["18NWF", "18NWG"]

[modelo]
modo = "unico"
nombre = "rf_r01_2025-02"
entrenar_si_falta = false

[salida]
gee = "prueba"

[rutas]
proyecto = "p"
escenas = "gs://bucket/escenas"
regiones = "gs://bucket/aux/regiones.geojson"
modelos = "gs://bucket/models"
resultados = "gs://bucket/res"
muestras = "muestras"
gee_proyecto = "gp"
gee_coleccion = "projects/gp/assets/c"
trabajo = "trabajo"
"""


def write_config(folder, text=TOML):
    path = Path(folder) / "monitor.toml"
    path.write_text(text)
    return path


def fake_ee():
    ee = MagicMock()
    ee.EEException = type("EEException", (Exception,), {})

    def get_asset(path):
        raise ee.EEException("not found")

    ee.data.getAsset.side_effect = get_asset
    ee.data.newTaskId.return_value = ["task"]
    ee.data.startIngestion.return_value = {"id": "ingestion"}
    return ee


class ConfigTests(unittest.TestCase):
    def load(self, text=TOML, **overrides):
        from s2gcs.monitor_config import load_monitor_config
        with tempfile.TemporaryDirectory() as tmp:
            return load_monitor_config(write_config(tmp, text), **overrides)

    def test_the_shipped_file_is_valid(self):
        from s2gcs.monitor_config import load_monitor_config
        config = load_monitor_config(support.ROOT / "monitor.toml")
        self.assertEqual((config.corrida.mes, config.corrida.regiones), ("2025-02", [1]))
        self.assertEqual(config.salida.gee, "prueba")

    def test_overrides_and_relative_paths(self):
        from s2gcs.monitor_config import load_monitor_config, local_path
        with tempfile.TemporaryDirectory() as tmp:
            config = load_monitor_config(write_config(tmp), mes="2026-11", regiones="todas", max_escenas=5, gee="crear",
                                         reemplazar=True)
            self.assertTrue(config.clasificacion.reemplazar)
            self.assertEqual((config.corrida.mes, config.corrida.regiones, config.corrida.max_escenas, config.salida.gee),
                             ("2026-11", "todas", 5, "crear"))
            self.assertEqual(local_path(config, "muestras"), Path(tmp).resolve() / "muestras")

    def test_wrong_values_say_what_to_fix(self):
        from s2gcs.monitor_config import MonitorConfigError
        bad = [
            (TOML.replace('mes = "2025-02"', 'mes = "2025-13"'), "AAAA-MM"),
            (TOML.replace("regiones = [1]", 'regiones = "uno"'), "regiones"),
            (TOML.replace('modo = "unico"', 'modo = "otro"'), "modo"),
            (TOML.replace('gee = "prueba"', 'gee = "si"'), "gee"),
            (TOML.replace("[descarga]", '[descarga]\nfuente = "otra"'), "fuente"),
            (TOML.replace('tiles = ["18NWF", "18NWG"]', "tiles = []"), "tiles"),
            (TOML.replace('modelos = "gs://bucket/models"', 'modelos = "carpeta"'), "gs://"),
            (TOML.replace('modo = "unico"\nnombre = "rf_r01_2025-02"', 'modo = "por_region"\npor_region = { 3 = "x" }'), "por_region"),
            (TOML + "\n[otra]\nx = 1\n", "otra"),
            (TOML.replace("[salida]", "[salida]\nmodo_raro = 1"), "modo_raro"),
        ]
        for text, word in bad:
            with self.assertRaises(MonitorConfigError, msg=word) as caught:
                self.load(text)
            self.assertIn(word, str(caught.exception))

    def test_per_region_models_are_read_with_number_keys(self):
        text = TOML.replace('modo = "unico"\nnombre = "rf_r01_2025-02"',
                            'modo = "por_region"\npor_region = { 1 = "rf_r01_2025-02", 3 = "rf_r03_2025-04" }')
        config = self.load(text, regiones=[1, 3])
        self.assertEqual(config.modelo.por_region, {1: "rf_r01_2025-02", 3: "rf_r03_2025-04"})


@unittest.skipUnless(HAVE, "requiere pandas, shapely y scikit-learn")
class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        from s2gcs.monitor_config import load_monitor_config
        self.config = load_monitor_config(write_config(self.tmp.name))
        self.client = support.FakeClient()

    def write_samples(self, name="samples_minnbr_r01_a_2025_02.csv", n=300):
        folder = Path(self.tmp.name) / "muestras"
        folder.mkdir(exist_ok=True)
        rng = np.random.default_rng(0)
        fire = rng.integers(0, 2, n)
        pd.DataFrame(dict(
            blue=rng.normal(5, 0.5, n), green=rng.normal(6, 0.5, n), red=rng.normal(np.where(fire, 8, 4), 0.5),
            nir=rng.normal(np.where(fire, 9, 30), 2), swir1=rng.normal(np.where(fire, 25, 20), 2),
            swir2=rng.normal(np.where(fire, 24, 9), 2), fire=fire, lon=-74 + rng.random(n) * 2,
            lat=1 + rng.random(n) * 2)).to_csv(folder / name, index=False)

    def test_month_range(self):
        from s2gcs.months import month_range
        self.assertEqual(month_range("2025-02"), ("2025-02-01", "2025-03-01"))
        self.assertEqual(month_range("2025-12"), ("2025-12-01", "2026-01-01"))

    def test_the_model_is_read_from_gcs(self):
        from s2gcs.fire_rf import save_bundle_gcs, train_rf
        from s2gcs.monitor import get_model
        self.write_samples()
        from s2gcs.fire_rf import load_training
        bundle, _ = train_rf(load_training([str(next((Path(self.tmp.name) / "muestras").glob("*.csv")))]),
                             n_estimators=5, folds=2, block_deg=0.5)
        save_bundle_gcs(self.client, bundle, "gs://bucket/models/rf_r01_2025-02.joblib")
        cache = {}
        got = get_model(self.config, self.client, self.client, "rf_r01_2025-02", 1, cache, log=lambda m: None)
        self.assertEqual(got["trained_on"], 300)
        self.assertIn("rf_r01_2025-02", cache)

    def test_a_missing_model_is_an_error_that_lists_the_ones_there_are(self):
        from s2gcs.fire_rf import save_bundle_gcs
        from s2gcs.monitor import ModeloNoEncontrado, get_model
        self.client.bucket("bucket").blob("models/rf_r09_2024-01.joblib").upload_from_string(b"x")
        with self.assertRaises(ModeloNoEncontrado) as caught:
            get_model(self.config, self.client, self.client, "rf_r01_2025-02", 1, {}, log=lambda m: None)
        self.assertIn("rf_r09_2024-01", str(caught.exception))
        self.assertIn("entrenar_si_falta", str(caught.exception))

    def test_a_missing_model_is_trained_and_saved_when_allowed(self):
        from s2gcs.monitor import get_model
        self.write_samples()
        self.config.modelo.entrenar_si_falta = True
        self.config.entrenamiento.arboles = 5
        messages = []
        bundle = get_model(self.config, self.client, self.client, "rf_r01_2025-02", 1, {}, log=messages.append)
        self.assertEqual(bundle["params"]["n_estimators"], 5)
        self.assertIn("models/rf_r01_2025-02.joblib", self.client.bucket("bucket").objects)
        self.assertTrue(any("se entrena" in m for m in messages))

    def test_training_without_samples_says_so(self):
        from s2gcs.monitor import ModeloNoEncontrado, get_model
        self.config.modelo.entrenar_si_falta = True
        with self.assertRaises(ModeloNoEncontrado) as caught:
            get_model(self.config, self.client, self.client, "rf_r01_2025-02", 1, {}, log=lambda m: None)
        self.assertIn("no hay muestras", str(caught.exception))

    def test_samples_per_region_mode_takes_only_that_region(self):
        from s2gcs.monitor import sample_files_for
        self.write_samples("samples_minnbr_r01_a_2025_02.csv")
        self.write_samples("samples_minnbr_r03_b_2025_04.csv")
        self.assertEqual(len(sample_files_for(self.config, 1)), 2)
        self.config.modelo.modo = "por_region"
        self.assertEqual([Path(p).name for p in sample_files_for(self.config, 3)], ["samples_minnbr_r03_b_2025_04.csv"])

    def scenes(self):
        return [dict(tile="18NWG", day="2025-02-06", source="s", level="L2A", product="P3"),
                dict(tile="18NWF", day="2025-02-01", source="s", level="L2A", product="P1"),
                dict(tile="18NWF", day="2025-02-06", source="s", level="L2A", product="P2")]

    def fake_fetch(self, fail_on=None):
        """Escribe el resultado en el bucket falso, como lo hace fetch_and_classify."""
        calls = []

        def fetch(config, client, write_client, scene, geometry, bundle, *, tag, out_uri, existing, log):
            calls.append(scene["product"])
            if scene["product"] == fail_on:
                raise RuntimeError("falló la descarga")
            name = f"rf_{tag}_{scene['day']}_{scene['tile']}_{scene['product']}.tif"
            if name in existing:
                return dict(file=name, status="exists")
            bucket, prefix = out_uri[5:].split("/", 1)
            write_client.bucket(bucket).blob(f"{prefix}/{name}").upload_from_string(b"tif")
            return dict(file=name, status="done", region_pixels=100, clear_pixels=80, fire_pixels=250, seconds=1.0)
        return fetch, calls

    def run_region(self, fetch, ee, scenes=None):
        from s2gcs import monitor
        with patch.object(monitor, "source_scenes", return_value=scenes or self.scenes()[1:]), \
                patch.object(monitor, "fetch_and_classify", fetch):
            return monitor.process_region(self.config, self.client, self.client, (1, "r1", box(0, 0, 1, 1)), {},
                                          ["18NWF"], ee=ee, log=lambda m: None)

    def test_each_scene_is_classified_and_sent_to_gee_before_the_next(self):
        fetch, calls = self.fake_fetch()
        ee = fake_ee()
        self.config.salida.gee = "crear"
        rows = self.run_region(fetch, ee)
        self.assertEqual(calls, ["P1", "P2"])
        self.assertEqual([r["gee"] for r in rows], ["started", "started"])
        self.assertEqual([r["fuego_ha"] for r in rows], [10.0, 10.0])      # 250 píxeles de 0,04 ha
        sent = [c.args[1]["name"] for c in ee.data.startIngestion.call_args_list]
        self.assertEqual(sent, ["projects/gp/assets/c/r01_18NWF_2025-02-01", "projects/gp/assets/c/r01_18NWF_2025-02-06"])

    def test_the_test_mode_does_not_touch_gee(self):
        fetch, _ = self.fake_fetch()
        ee = fake_ee()
        rows = self.run_region(fetch, ee)
        self.assertEqual([r["gee"] for r in rows], ["dry_run", "dry_run"])
        ee.data.startIngestion.assert_not_called()

    def test_a_failing_scene_does_not_stop_the_run(self):
        fetch, calls = self.fake_fetch(fail_on="P1")
        rows = self.run_region(fetch, fake_ee())
        self.assertEqual(calls, ["P1", "P2"])
        self.assertIn("falló la descarga", rows[0]["error"])
        self.assertEqual(rows[1]["clasificacion"], "done")

    def test_run_monitor_writes_a_report_and_reports_missing_models(self):
        from s2gcs import monitor
        fetch, _ = self.fake_fetch()
        self.config.corrida.regiones = [1, 3]
        self.config.modelo.modo = "por_region"
        self.config.modelo.por_region = {1: "rf_r01_2025-02", 3: "rf_r03_x"}
        regions = [(1, "a", box(0, 0, 1, 1)), (3, "c", box(2, 2, 3, 3))]
        with patch.object(monitor, "load_regions", return_value=regions), \
                patch.object(monitor, "get_model", side_effect=[{}, monitor.ModeloNoEncontrado("falta rf_r03_x")]), \
                patch.object(monitor, "source_scenes", return_value=self.scenes()[1:]), \
                patch.object(monitor, "fetch_and_classify", fetch):
            report = monitor.run_monitor(self.config, self.client, self.client, ee=fake_ee(), log=lambda m: None)
        self.assertEqual(report["region"].tolist(), [1, 1, 3])
        self.assertIn("falta rf_r03_x", report["error"].iloc[2])
        reports = list((Path(self.tmp.name) / "trabajo" / "informes").glob("corrida_2025-02_*.csv"))
        self.assertEqual(len(reports), 1)

    def test_fetch_downloads_from_the_source_classifies_and_cleans_up(self):
        from s2gcs import monitor
        scene = dict(day="2025-02-01", tile="18NWF", product="P1", scene=MagicMock(acquisition="2025-02-01T15:00:00Z"))
        folder = Path(self.tmp.name) / "trabajo" / "descarga" / "P1"

        def download(assets, calibration, dest, **kw):
            dest.mkdir(parents=True)
            (dest / "SCL.tif").write_bytes(b"x")
            return MagicMock(), dict(output_bytes=1e6, download_s=1)
        result = dict(file="x", status="done", fire_pixels=3)
        with patch("s2gcs.stac.calibrated_assets", return_value=({}, {"B02": {}}, 0)), \
                patch("s2gcs.stac.product_uri", return_value="P1"), \
                patch("s2gcs.download.download_scene", side_effect=download) as down, \
                patch("s2gcs.daily_classify.classify_downloaded", return_value=result) as classify:
            got = monitor.fetch_and_classify(self.config, self.client, self.client, scene, box(0, 0, 1, 1), {},
                                             tag="t", out_uri="gs://bucket/res/r01", existing=set(), log=lambda m: None)
            self.assertEqual(got["status"], "done")
            self.assertEqual(down.call_count, 1)
            self.assertEqual(Path(classify.call_args.args[0]).resolve(), folder.resolve())
            self.assertFalse(folder.exists())                              # los archivos locales se borran
            existing = {"rf_t_2025-02-01_18NWF_P1.tif"}
            again = monitor.fetch_and_classify(self.config, self.client, self.client, scene, box(0, 0, 1, 1), {},
                                               tag="t", out_uri="gs://bucket/res/r01", existing=existing,
                                               log=lambda m: None)
            self.assertEqual(again["status"], "exists")
            self.assertEqual(down.call_count, 1)                           # lo que ya está no se baja otra vez

    def test_the_plan_counts_scenes_results_and_model(self):
        from s2gcs import monitor
        with patch.object(monitor, "load_regions", return_value=[(1, "a", box(0, 0, 1, 1))]), \
                patch.object(monitor, "source_scenes", return_value=self.scenes()[1:]):
            before = monitor.plan(self.config, self.client, log=lambda m: None)
            self.assertEqual(before.loc[0, "modelo_en_gcs"], "NO EXISTE")
            self.config.modelo.entrenar_si_falta = True
            self.assertEqual(monitor.plan(self.config, self.client).loc[0, "modelo_en_gcs"], "se entrena")
        self.assertEqual((before.loc[0, "escenas"], before.loc[0, "ya_clasificadas"]), (2, 0))


if __name__ == "__main__":
    unittest.main()


class TagAndLagsTests(unittest.TestCase):
    def test_tag_matches_the_notebook(self):
        from s2gcs.monitor import tag_of
        from unittest import mock
        config = mock.Mock()
        config.clasificacion.excluir_scl = [0, 1, 3, 8, 9, 10]
        self.assertEqual(tag_of(config, 1, 20), "r01_scl0138910_20m")
        self.assertEqual(tag_of(config, 1), "r01_scl0138910")

    def test_a_model_with_lags_is_refused_before_classifying(self):
        from s2gcs.monitor import _refuse_lags
        with self.assertRaises(NotImplementedError):
            _refuse_lags({"lags": [1, 3]})
