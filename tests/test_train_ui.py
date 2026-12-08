import tempfile
import unittest
from pathlib import Path

import support

try:
    import ipywidgets  # noqa: F401
    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


def write_table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    fire = rng.integers(0, 2, n)
    return dict(
        blue=rng.normal(5, 0.5, n), green=rng.normal(6, 0.5, n), red=rng.normal(np.where(fire, 8, 4), 0.5),
        nir=rng.normal(np.where(fire, 9, 30), 2), swir1=rng.normal(np.where(fire, 25, 20), 2),
        swir2=rng.normal(np.where(fire, 24, 9), 2), fire=fire, lon=-74 + rng.random(n) * 2, lat=1 + rng.random(n) * 2,
        source_file=["a.csv"] * n)


def write_csv(folder, name, seed, n=300):
    rng = np.random.default_rng(seed)
    fire = rng.integers(0, 2, n)
    pd.DataFrame(dict(
        blue=rng.normal(5, 0.5, n), green=rng.normal(6, 0.5, n), red=rng.normal(np.where(fire, 8, 4), 0.5),
        nir=rng.normal(np.where(fire, 9, 30), 2), swir1=rng.normal(np.where(fire, 25, 20), 2),
        swir2=rng.normal(np.where(fire, 24, 9), 2), fire=fire,
        lon=-74 + rng.random(n) * 2, lat=1 + rng.random(n) * 2)).to_csv(Path(folder) / name, index=False)


class ListTests(unittest.TestCase):
    def test_lists_and_parses_the_files(self):
        from s2gcs.sample_files import file_label, list_sample_files
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("samples_minnbr_r03_arco_caqueta_putumayo_2025_01.csv",
                         "samples_minnbr_r01_arco_macarena_caguan_2025_02.csv", "samples_minnbr_otro.csv",
                         "samples_bands_r01_x_2025_02.csv"):
                (Path(tmp) / name).write_text("fire\n1\n")
            rows = list_sample_files(tmp)
        self.assertEqual([r["region"] for r in rows], [1, 3, None])
        self.assertEqual(rows[0]["month"], 2)
        self.assertTrue(file_label(rows[0]).startswith("r01 arco_macarena_caguan  2025-02"))


@unittest.skipUnless(HAVE, "requiere ipywidgets, scikit-learn y pandas")
class PanelTests(unittest.TestCase):
    def test_filters_keep_the_selection_and_training_saves_the_model(self):
        from s2gcs.train_ui import ALL, TrainingPanel
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples"
            samples.mkdir()
            write_csv(samples, "samples_minnbr_r01_a_2025_02.csv", 1)
            write_csv(samples, "samples_minnbr_r02_b_2025_03.csv", 2)
            client = support.FakeClient()
            panel = TrainingPanel(samples, "gs://bucket/models/", client)
            self.assertEqual(len(panel.list.options), 2)

            panel.region.value = 1
            self.assertEqual(len(panel.list.options), 1)
            panel.list.value = (panel.list.options[0][1],)
            panel.region.value = 2
            panel.list.value = (panel.list.options[0][1],)
            panel.region.value = ALL
            self.assertEqual(len(panel.chosen), 2)
            self.assertEqual(len(panel.list.value), 2)

            panel.trees.value, panel.depth.value, panel.folds.value, panel.block.value = 20, 5, 3, 0.5
            panel.features.value, panel.weight.value = "all", "none"
            panel.name.value = "mi_modelo"
            panel.button.click()
            self.assertEqual(panel.bundle["params"]["n_estimators"], 20)
            self.assertEqual(panel.bundle["params"]["max_depth"], 5)
            self.assertIsNone(panel.bundle["params"]["max_features"])
            self.assertIsNone(panel.bundle["params"]["class_weight"])
            self.assertEqual(panel.bundle["trained_on"], 600)
            self.assertIn("models/mi_modelo.joblib", client.bucket("bucket").objects)
            self.assertIs(panel.require_bundle(), panel.bundle)
            self.assertEqual(len(panel.model_list.options), 1)                    # el modelo nuevo está en la lista de guardados

            # mismo nombre otra vez: no se reemplaza salvo que se pida
            first_bytes = client.bucket("bucket").objects["models/mi_modelo.joblib"].content
            panel.trees.value = 10
            panel.button.click()
            self.assertEqual(client.bucket("bucket").objects["models/mi_modelo.joblib"].content, first_bytes)
            panel.overwrite.value = True
            panel.button.click()
            self.assertNotEqual(client.bucket("bucket").objects["models/mi_modelo.joblib"].content, first_bytes)

    def test_bands_are_listed_chosen_and_stored_in_the_model(self):
        from s2gcs.train_ui import TrainingPanel
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples"
            samples.mkdir()
            write_csv(samples, "samples_minnbr_r01_a_2025_02.csv", 1)
            panel = TrainingPanel(samples, "gs://bucket/models/", support.FakeClient())
            self.assertEqual(panel.band_checks, {})
            panel.list.value = (panel.list.options[0][1],)
            self.assertEqual(list(panel.band_checks)[:8], ["blue", "green", "red", "nir", "swir1", "swir2", "ndvi", "nbr"])
            self.assertEqual(len(panel._selected_bands()), 8)                         # las ocho de siempre
            panel.band_checks["blue"].value = False
            panel.band_checks["nbr2"].value = True
            panel.trees.value, panel.folds.value, panel.block.value, panel.save.value = 10, 2, 0.5, False
            panel.button.click()
            self.assertEqual(panel.bundle["features"], ("green", "red", "nir", "swir1", "swir2", "ndvi", "nbr", "nbr2"))
            self.assertNotIn("no se pueden calcular", panel.band_note.value)
            for box in panel.band_checks.values():
                box.value = False
            panel.button.click()                                                       # nada elegido: sin modelo nuevo
            self.assertEqual(len(panel.bundle["features"]), 8)

    def test_a_v2_table_offers_its_columns_and_warns_about_the_ones_a_scene_does_not_give(self):
        from s2gcs.train_ui import TrainingPanel
        rng = np.random.default_rng(0)
        fire = rng.integers(0, 2, 300)
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples"
            samples.mkdir()
            pd.DataFrame(dict(nir_qualityNBR=np.where(fire, 9, 30) + rng.normal(0, 1, 300), NBR_min=rng.normal(0, 1, 300),
                              NBR_12m_pre=rng.normal(0, 1, 300), fire=fire, lon=-74 + rng.random(300) * 2,
                              lat=1 + rng.random(300) * 2)).to_csv(samples / "samples_minnbr_r01_a_2025_02.csv", index=False)
            panel = TrainingPanel(samples, "gs://bucket/models/", support.FakeClient())
            panel.list.value = (panel.list.options[0][1],)
            self.assertEqual(list(panel.band_checks), ["nir_qualityNBR", "NBR_min", "NBR_12m_pre"])
            self.assertEqual(panel._selected_bands(), ("nir_qualityNBR", "NBR_min", "NBR_12m_pre"))   # las 13 que existen
            self.assertIn("no se pueden calcular", panel.band_note.value)
            panel.band_buttons[3].click()                                              # Ninguna
            self.assertEqual(panel._selected_bands(), ())
            panel.band_buttons[2].click()                                              # Todas
            panel.trees.value, panel.folds.value, panel.block.value, panel.save.value = 10, 2, 0.5, False
            panel.button.click()
            self.assertEqual(panel.bundle["features"], ("nir_qualityNBR", "NBR_min", "NBR_12m_pre"))

    def test_the_presets_on_a_v3_table_mark_what_exists_and_say_what_is_missing(self):
        from s2gcs.train_ui import TrainingPanel
        rng = np.random.default_rng(0)
        n = 200
        fire = rng.integers(0, 2, n)
        columns = {"red_qualityNBR": 5, "nir_qualityNBR": 30, "swir1_qualityNBR": 20, "swir2_qualityNBR": 9,
                   "green_qualityNBR": 6, "NDMI_qualityNBR": 0.1, "NBR_min": 0.5, "NBR2_min": 0.2, "AWEInsh_min": -1.0,
                   "BAI_max": 100.0, "NDVI_12m_pre": 0.7, "NBR_12m_pre": 0.5, "MIRBI_12m_pre": 1.0, "MIRBI_3m_pre": 1.0,
                   "NBR_3m_pre": 0.4}
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples"
            samples.mkdir()
            frame = pd.DataFrame({k: v + rng.normal(0, 0.1, n) for k, v in columns.items()})
            frame["fire"], frame["lon"], frame["lat"] = fire, -74 + rng.random(n), 1 + rng.random(n)
            frame["band_set"], frame["scale_m"] = "v3", 10
            frame.to_csv(samples / "samples_minnbr_0001_20261116_r01_a_2025_02.csv", index=False)
            panel = TrainingPanel(samples, "gs://bucket/models/", support.FakeClient())
            panel.list.value = (panel.list.options[0][1],)
            self.assertEqual(len(panel.band_checks), 20)                      # 5 bandas, 7 índices derivados y 8 de mes y ventanas
            labels = [box.description for box in panel.band_checks.values()]
            self.assertEqual(labels[:5], ["red_qualityNBR", "nir_qualityNBR", "swir1_qualityNBR", "swir2_qualityNBR",
                                          "NDMI_qualityNBR"])                 # los nombres y el orden de la lista del proyecto
            self.assertIn("NBR_min", labels)
            self.assertNotIn("red", labels)
            self.assertIn("Rojo", panel.band_checks["red"].tooltip)           # la clave sigue siendo la variable de la escena
            panel.band_buttons[0].click()                                      # Las 13
            self.assertEqual(len(panel._selected_bands()), 12)
            self.assertIn("faltan", panel.band_note.value)                    # el CSV de la prueba no trae NBR_min_anterior
            panel.band_buttons[1].click()                                      # Las 6
            self.assertEqual(sorted(panel._selected_bands()), ["nir", "red", "swir1", "swir2"])
            self.assertIn("NDVI_mediana_anterior", panel.band_note.value)

    def test_what_a_daily_scene_cannot_give_can_be_chosen_with_a_warning_and_the_window_bands_have_none(self):
        from s2gcs.train_ui import TrainingPanel
        rng = np.random.default_rng(1)
        n = 200
        fire = rng.integers(0, 2, n)
        with tempfile.TemporaryDirectory() as tmp:
            samples = Path(tmp) / "samples"
            samples.mkdir()
            frame = pd.DataFrame(dict(
                red_qualityNBR=5 + rng.normal(0, 1, n), nir_qualityNBR=np.where(fire, 9, 30) + rng.normal(0, 1, n),
                swir1_qualityNBR=20 + rng.normal(0, 1, n), swir2_qualityNBR=np.where(fire, 24, 9) + rng.normal(0, 1, n),
                green_qualityNBR=6 + rng.normal(0, 1, n), NBR_12m_pre=rng.normal(0.4, 0.1, n), NBR_3m_pre=rng.normal(0.4, 0.1, n),
                temperatura=rng.normal(0.3, 0.1, n), fire=fire, lon=-74 + rng.random(n), lat=1 + rng.random(n),
                band_set="v3", scale_m=10))
            frame.to_csv(samples / "samples_minnbr_0001_20261116_r01_a_2025_02.csv", index=False)
            panel = TrainingPanel(samples, "gs://bucket/models/", support.FakeClient())
            panel.list.value = (panel.list.options[0][1],)
            for name, box in panel.band_checks.items():
                box.value = name in ("nir", "NBR_12m_pre", "NBR_3m_pre")
            self.assertNotIn("no se pueden calcular", panel.band_note.value)          # las ventanas sí se pueden usar
            panel.band_checks["temperatura"].value = True
            self.assertIn("no se pueden calcular", panel.band_note.value)             # se puede elegir, con aviso
            self.assertIn("temperatura", panel.band_note.value)
            panel.trees.value, panel.folds.value, panel.block.value, panel.save.value = 10, 2, 0.5, False
            panel.button.click()
            self.assertEqual(set(panel.bundle["features"]), {"nir", "temperatura", "NBR_12m_pre", "NBR_3m_pre"})

    def test_picking_all_keeps_the_dropdowns_selected(self):
        from s2gcs.train_ui import ALL, TrainingPanel
        with tempfile.TemporaryDirectory() as tmp:
            panel = TrainingPanel(tmp, "gs://bucket/models", support.FakeClient())
            for dropdown, value in ((panel.features, "all"), (panel.weight, "none"), (panel.region, ALL)):
                dropdown.index = 0 if dropdown is panel.region else 1
                dropdown.index = [o[1] for o in dropdown.options].index(value)
                self.assertIsNotNone(dropdown.index)
                self.assertEqual(dropdown.value, value)

    def test_a_saved_model_can_be_listed_and_loaded(self):
        from s2gcs.fire_rf import save_bundle_gcs, train_rf
        from s2gcs.train_ui import TrainingPanel
        client = support.FakeClient()
        bundle, _ = train_rf(__import__("pandas").DataFrame(write_table()), n_estimators=7, folds=2, block_deg=0.5)
        for name in ("rf_r01_2025-02", "rf_r03_2025-04"):
            save_bundle_gcs(client, bundle, f"gs://bucket/models/{name}.joblib")
        with tempfile.TemporaryDirectory() as tmp:
            panel = TrainingPanel(tmp, "gs://bucket/models", client, name="rf_r03_2025-04")
            self.assertEqual(panel.mode.value, "saved")                       # hay modelos, así que empieza ahí
            self.assertEqual(len(panel.model_list.options), 2)
            self.assertTrue(panel.model_list.value.endswith("rf_r03_2025-04.joblib"))   # el de la región y el mes
            self.assertIsNone(panel.bundle)
            panel.load_button.click()
            self.assertEqual(panel.bundle["params"]["n_estimators"], 7)
            self.assertIn("Modelo cargado", panel.model_view.value)
            self.assertIn("n_estimators=7", panel.model_view.value)
            self.assertIs(panel.require_bundle(), panel.bundle)
            panel.show()
            self.assertEqual((panel.saved_box.layout.display, panel.new_box.layout.display), ("", "none"))
            panel.mode.value = "new"
            self.assertEqual((panel.saved_box.layout.display, panel.new_box.layout.display), ("none", ""))

    def test_without_saved_models_it_starts_in_new_and_a_bad_file_does_not_load(self):
        from s2gcs.train_ui import TrainingPanel
        client = support.FakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            panel = TrainingPanel(tmp, "gs://bucket/models", client)
            self.assertEqual(panel.mode.value, "new")
            self.assertIn("No hay modelos", panel.model_view.value)
            client.bucket("bucket").blob("models/roto.joblib").upload_from_string(b"no es un modelo")
            panel._list_models()
            panel.load_button.click()
            self.assertIsNone(panel.bundle)
            self.assertIn("No se pudo cargar", panel.model_view.value)

    def test_training_without_files_gives_no_model(self):
        from s2gcs.train_ui import TrainingPanel
        with tempfile.TemporaryDirectory() as tmp:
            panel = TrainingPanel(tmp, "gs://bucket/models", support.FakeClient())
            panel.button.click()
            self.assertIsNone(panel.bundle)
            with self.assertRaises(ValueError):
                panel.require_bundle()


if __name__ == "__main__":
    unittest.main()
