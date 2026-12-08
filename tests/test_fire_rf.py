import contextlib
import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401

try:
    import numpy as np
    import pandas as pd
    import rasterio
    import sklearn  # noqa: F401
    from rasterio.transform import from_origin
    from shapely.geometry import box
    HAVE = True
except ImportError:
    HAVE = False

CALIBRATION = {band: dict(scale=0.0001, offset=0.0) for band in ("B02", "B03", "B04", "B08", "B11", "B12")}


def training_table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    fire = rng.integers(0, 2, n)
    table = pd.DataFrame(dict(
        blue=rng.normal(5, 0.5, n), green=rng.normal(6, 0.5, n), red=rng.normal(np.where(fire, 8, 4), 0.5),
        nir=rng.normal(np.where(fire, 9, 30), 2), swir1=rng.normal(np.where(fire, 25, 20), 2),
        swir2=rng.normal(np.where(fire, 24, 9), 2), fire=fire,
        lon=-74 + rng.random(n), lat=1 + rng.random(n)))
    table["source_file"] = "a.csv"
    return table


@unittest.skipUnless(HAVE, "requiere scikit-learn, rasterio y pandas")
class FireRfTests(unittest.TestCase):
    def test_features_have_ndvi_and_nbr(self):
        from s2gcs.fire_rf import features_from_bands
        x = features_from_bands([5], [6], [10], [30], [20], [10])
        self.assertEqual(x.shape, (1, 8))
        self.assertAlmostEqual(float(x[0, 6]), 0.5, places=4)     # (30 - 10) / (30 + 10)
        self.assertAlmostEqual(float(x[0, 7]), 0.5, places=4)

    def test_scene_features_and_their_indices(self):
        from s2gcs.fire_rf import FEATURES, SCENE_FEATURES, features_from_bands, scene_matrix
        bands = dict(blue=[5], green=[6], red=[10], nir=[30], swir1=[20], swir2=[10])
        x = scene_matrix(SCENE_FEATURES, **bands)
        by_name = dict(zip(SCENE_FEATURES, x[0]))
        self.assertAlmostEqual(float(by_name["ndmi"]), 0.2, places=4)           # (30 - 20) / (30 + 20)
        self.assertAlmostEqual(float(by_name["nbr2"]), 1 / 3, places=4)          # (20 - 10) / (20 + 10)
        self.assertAlmostEqual(float(by_name["awei"]), 4 * (0.06 - 0.2) - (0.25 * 0.3 + 2.75 * 0.1), places=4)
        self.assertAlmostEqual(float(by_name["bai"]), 1 / ((0.1 - 0.1) ** 2 + (0.06 - 0.3) ** 2), places=2)
        self.assertAlmostEqual(float(by_name["mirbi"]), 10 * 0.1 - 9.8 * 0.2 + 2, places=4)
        self.assertTrue(np.array_equal(scene_matrix(FEATURES, **bands), features_from_bands(**bands)))
        self.assertEqual(scene_matrix(["nbr2", "red"], **bands).shape, (1, 2))   # el orden pedido

    def test_selectable_features_of_the_two_tables(self):
        from s2gcs.fire_rf import SCENE_FEATURES, selectable_features
        legacy = pd.DataFrame(dict(blue=[1], green=[1], red=[1], nir=[1], swir1=[1], swir2=[1], nbr=[1], dayOfYear=[1],
                                   fire=[1], lon=[1], lat=[1], scale_m=[10], blue_m1=[1], d_blue_m1=[1], table=["a"]))
        self.assertEqual(selectable_features(legacy), [*SCENE_FEATURES, "dayOfYear"])
        v2 = pd.DataFrame(dict(red_qualityNBR=[1], NBR_min=[1], NBR_12m_pre=[1], fire=[1], lon=[1], lat=[1], year=[2025],
                               sample_id=[1], band_set=["v2"]))
        self.assertEqual(selectable_features(v2), ["red_qualityNBR", "NBR_min", "NBR_12m_pre"])

    def test_training_with_chosen_columns_of_the_v2_table(self):
        from s2gcs.fire_rf import load_training, table_features, train_rf, unsupported_features
        rng = np.random.default_rng(0)
        fire = rng.integers(0, 2, 300)
        frame = pd.DataFrame(dict(NBR_min=np.where(fire, -0.2, 0.5) + rng.normal(0, 0.05, 300),
                                  AWEInsh_min=rng.normal(0, 1, 300), NBR_12m_pre=rng.normal(0.4, 0.1, 300),
                                  fire=fire, lon=-74 + rng.random(300), lat=1 + rng.random(300)))
        frame.loc[:20, "NBR_12m_pre"] = -9999          # sin píxel despejado en los 12 meses anteriores
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.csv"
            frame.to_csv(path, index=False)
            table = load_training([path], features=["NBR_min", "NBR_12m_pre"])
            self.assertEqual(len(table), 300)               # un valor faltante no descarta la fila
            X = table_features(table, features=["NBR_min", "NBR_12m_pre"])
            self.assertEqual(X.shape, (300, 2))
            self.assertEqual(float(X[0, 1]), -999.0)
            bundle, _ = train_rf(table, features=["NBR_min", "NBR_12m_pre"], n_estimators=10, folds=2, block_deg=0.5)
            self.assertEqual(bundle["features"], ("NBR_min", "NBR_12m_pre"))
            self.assertEqual(unsupported_features(bundle), ["NBR_min"])          # NBR_12m_pre se lee de los mosaicos mensuales
            with self.assertRaisesRegex(ValueError, "AWEInsh_x"):
                load_training([path], features=["AWEInsh_x"])

    def test_the_v3_table_is_renamed_to_scene_variables_and_a_model_trained_on_it_can_classify(self):
        from s2gcs.daily_classify import _refuse_lags
        from s2gcs.fire_rf import BAND_SETS, csv_features, load_training, table_features, train_rf, unsupported_features
        rng = np.random.default_rng(1)
        n = 300
        fire = rng.integers(0, 2, n)
        nir, swir2 = rng.normal(np.where(fire, 9, 30), 2).round(), rng.normal(np.where(fire, 24, 9), 2).round()
        frame = pd.DataFrame({
            "red_qualityNBR": rng.normal(5, 1, n).round(), "nir_qualityNBR": nir, "swir1_qualityNBR": rng.normal(20, 2, n).round(),
            "swir2_qualityNBR": swir2, "green_qualityNBR": rng.normal(6, 1, n).round(),
            "NDMI_qualityNBR": rng.normal(0.1, 0.1, n), "NBR_min": (nir - swir2) / (nir + swir2),
            "NBR2_min": rng.normal(0.2, 0.1, n), "NBR_12m_pre": rng.normal(0.4, 0.1, n),
            "fire": fire, "lon": -74 + rng.random(n), "lat": 1 + rng.random(n), "band_set": "v3", "scale_m": 10})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v3.csv"
            frame.to_csv(path, index=False)
            offered = csv_features(path)
            for name in ("red", "nir", "swir1", "swir2", "green", "ndmi", "nbr", "ndvi", "nbr2", "awei", "bai", "mirbi"):
                self.assertIn(name, offered)
            self.assertNotIn("blue", offered)                       # el CSV v3 no trae blue
            self.assertNotIn("red_qualityNBR", offered)
            self.assertIn("NBR2_min", offered)                      # sin equivalente en una escena: sigue con su nombre
            features = ["red", "nir", "swir1", "swir2", "green", "ndmi", "nbr", "ndvi", "mirbi"]
            table = load_training([path], features=features)
            self.assertEqual(table_features(table, features=features).shape, (n, len(features)))
            bundle, _ = train_rf(table, features=features, n_estimators=5, folds=2, block_deg=0.5)
            self.assertTrue(bundle["quantized"])
            self.assertEqual(bundle["band_sets"], ["v3"])
            self.assertEqual(unsupported_features(bundle), [])
            _refuse_lags(bundle)
            self.assertEqual(unsupported_features({"features": ["nir", "NBR2_min", "NBR_12m_pre", "NBR_min_anterior", "NDVI_mediana_anterior",
                                                                "temperatura"]}), ["temperatura"])
        self.assertIn("nir", BAND_SETS["Las 13"])
        self.assertIn("NBR2_min", BAND_SETS["Las 13"])

    def test_old_tables_keep_their_float_bands_and_are_not_flagged_as_quantized(self):
        from s2gcs.fire_rf import train_rf
        bundle, _ = train_rf(training_table(200), n_estimators=5, folds=2, block_deg=0.5)
        self.assertFalse(bundle["quantized"])

    def test_month_stats_are_accepted_by_the_classifier_and_one_or_more_scenes_give_the_same_for_equal_scenes(self):
        from s2gcs.daily_classify import _refuse_lags, classify_scene
        from s2gcs.fire_rf import train_rf, unsupported_features
        rng = np.random.default_rng(3)
        table = training_table()
        table["NBR2_min"] = np.where(table.fire == 1, 0.05, 0.3) + rng.normal(0, 0.02, len(table))
        table["BAI_max"] = np.where(table.fire == 1, 40, 150) + rng.normal(0, 5, len(table))
        features = ["nir", "swir2", "NBR2_min", "BAI_max"]
        bundle, _ = train_rf(table, features=features, n_estimators=10, folds=2, block_deg=0.2)
        self.assertEqual(unsupported_features(bundle), [])
        _refuse_lags(bundle)
        region = box(-74.95, 1.85, -74.85, 1.95)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a", Path(tmp) / "b"
            first.mkdir()
            second.mkdir()
            self.write_scene(first)
            self.write_scene(second)
            result = {}
            for name, kwargs in (("escena", dict(minmax="escena")),
                                 ("mes", dict(minmax="mes", month_scenes=[dict(base=str(second), calibration=CALIBRATION)])),
                                 ("sola", dict(minmax="mes"))):
                out = Path(tmp) / f"{name}.tif"
                counts = classify_scene(str(first), CALIBRATION, region, bundle, out, **kwargs)
                with rasterio.open(out) as src:
                    result[name] = (counts["valid"], src.read(1), src.read(2))
            self.assertGreater(result["escena"][0], 0)
            for other in ("mes", "sola"):                    # escenas iguales o una sola: mismo mínimo y máximo
                self.assertEqual(result[other][0], result["escena"][0])
                self.assertTrue((result[other][1] == result["escena"][1]).all())
                self.assertTrue((result[other][2] == result["escena"][2]).all())
            with self.assertRaisesRegex(ValueError, "minmax"):
                classify_scene(str(first), CALIBRATION, region, bundle, Path(tmp) / "x.tif", minmax="otro")

    def test_classify_scenes_gives_each_scene_the_other_scenes_of_its_tile(self):
        from unittest.mock import patch
        import support
        from s2gcs import daily_classify
        from s2gcs.fire_rf import train_rf
        table = training_table()
        table["BAI_max"] = np.where(table.fire == 1, 40, 150) + np.random.default_rng(0).normal(0, 5, len(table))
        bundle, _ = train_rf(table, features=["nir", "BAI_max"], n_estimators=5, folds=2, block_deg=0.2)

        def scene(tile, day, number):
            return dict(tile=tile, day=day, source="earth-search", level="L2A", product=f"P{number}", complete=True)
        scenes = [scene("18NWF", "2025-02-01", 1), scene("18NWF", "2025-02-06", 2), scene("18NWF", "2025-02-11", 3),
                  scene("18NVG", "2025-02-06", 4)]
        seen = {}

        def fake(base, calibration, region, bundle, out_path, **kwargs):
            seen[base.rsplit("/", 1)[-1]] = kwargs
            return None

        client = support.FakeClient()
        for mode in ("mes", "acumulado", "escena"):
            seen.clear()
            with patch.object(daily_classify, "classify_scene", fake), \
                    patch.object(daily_classify.SceneArchive, "calibration", return_value=CALIBRATION), \
                    patch.object(daily_classify.SceneArchive, "read_env", return_value=contextlib.nullcontext()):
                with tempfile.TemporaryDirectory() as tmp:
                    daily_classify.classify_scenes(client, "gs://bucket/base", scenes, box(0, 0, 1, 1), bundle, tmp,
                                                   "gs://bucket/out", minmax=mode, log=lambda *_: None)
            others = {name: sorted(o["base"].rsplit("/", 1)[-1] for o in kw.get("month_scenes", [])) for name, kw in seen.items()}
            if mode == "escena":
                self.assertTrue(all(not v for v in others.values()))
            elif mode == "mes":
                self.assertEqual(others["P2"], ["P1", "P3"])      # las otras del mismo tile, no la de otro tile
                self.assertEqual(others["P4"], [])
            else:
                self.assertEqual(others["P1"], [])                # solo las de ese día o anteriores
                self.assertEqual(others["P2"], ["P1"])
                self.assertEqual(others["P3"], ["P1", "P2"])
        with self.assertRaises(NotImplementedError):
            daily_classify.classify_scenes(client, "gs://bucket/base", scenes, box(0, 0, 1, 1), bundle, "x",
                                           "gs://bucket/out", local=True)

    def test_a_model_with_windows_classifies_using_the_monthly_mosaics(self):
        from s2gcs.daily_classify import _refuse_lags, classify_scene
        from s2gcs.fire_rf import train_rf, unsupported_features
        from s2gcs.month_windows import MonthWindows, previous_months
        from shapely.geometry import box as shapely_box
        rng = np.random.default_rng(5)
        table = training_table()
        table["NBR_12m_pre"] = np.where(table.fire == 1, 0.6, 0.2) + rng.normal(0, 0.02, len(table))
        bundle, _ = train_rf(table, features=["nir", "swir2", "NBR_12m_pre"], n_estimators=10, folds=2, block_deg=0.2)
        self.assertEqual(unsupported_features(bundle), [])
        _refuse_lags(bundle)
        calls = []

        class Windows(MonthWindows):
            def strip(self, key, transform, rows, width, crs=None):
                calls.append((key, rows, width))
                high = np.full((rows, width), 0.6, dtype="float32")
                return {name: high for name in ("NDVI_12m_pre", "NBR_12m_pre", "MIRBI_12m_pre", "MIRBI_3m_pre", "NBR_3m_pre")}

        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            scene.mkdir()
            self.write_scene(scene)
            region = shapely_box(-74.95, 1.85, -74.85, 1.95)
            with self.assertRaisesRegex(ValueError, "windows"):
                classify_scene(str(scene), CALIBRATION, region, bundle, Path(tmp) / "a.tif")
            windows = Windows(lambda m, b: None, "2025-02")
            out = Path(tmp) / "b.tif"
            classify_scene(str(scene), CALIBRATION, region, bundle, out, windows=windows, tile="18NWF")
            with rasterio.open(out) as src:
                fire = src.read(1)
        self.assertTrue(calls)
        self.assertTrue(all(key.startswith("18NWF_") for key, _, _ in calls))
        self.assertTrue((fire[fire != 255] == 1).any())             # NBR_12m_pre alto empuja hacia fuego
        self.assertEqual(previous_months("2025-02")[-1], "2025-01")

    def test_a_subset_of_the_scene_bands_keeps_the_order_and_is_accepted_by_the_classifier(self):
        from s2gcs.daily_classify import _refuse_lags
        from s2gcs.fire_rf import train_rf
        bundle, _ = train_rf(training_table(200), features=["nbr2", "red", "ndmi"], n_estimators=5, folds=2, block_deg=0.5)
        self.assertEqual(bundle["features"], ("nbr2", "red", "ndmi"))
        self.assertEqual(bundle["model"].n_features_in_, 3)
        _refuse_lags(bundle)

    def test_the_classifier_refuses_columns_a_scene_does_not_give(self):
        from s2gcs.daily_classify import _refuse_lags
        with self.assertRaisesRegex(NotImplementedError, "temperatura"):
            _refuse_lags({"features": ["nir", "temperatura"]})
        _refuse_lags({"features": ["nir", "NBR_min_anterior", "NDVI_mediana_anterior"]})
        _refuse_lags({})                                                           # un modelo antiguo sin el campo

    def test_train_reports_a_spatial_cv(self):
        from s2gcs.fire_rf import importances, train_rf
        bundle, report = train_rf(training_table(), n_estimators=20, folds=4, block_deg=0.2)
        self.assertEqual(report.iloc[-1]["fold"], "all")
        self.assertGreater(report.iloc[-1]["f1"], 0.9)
        self.assertEqual(bundle["trained_on"], 400)
        self.assertEqual(len(importances(bundle)), 8)

    def test_save_and_load(self):
        from s2gcs.fire_rf import load_bundle, save_bundle, train_rf
        bundle, _ = train_rf(training_table(100), n_estimators=5, folds=2, block_deg=0.2)
        with tempfile.TemporaryDirectory() as tmp:
            save_bundle(bundle, Path(tmp) / "m.joblib")
            self.assertEqual(load_bundle(Path(tmp) / "m.joblib")["trained_on"], 100)

    def test_model_name_has_region_and_month(self):
        from s2gcs.fire_rf import model_name
        self.assertEqual(model_name(1, "2025-02"), "rf_r01_2025-02")
        self.assertEqual(model_name("12", "2024-11"), "rf_r12_2024-11")

    def test_the_model_keeps_the_sklearn_version_and_a_different_one_warns(self):
        import warnings
        import sklearn
        from s2gcs.fire_rf import check_version, train_rf
        bundle, _ = train_rf(training_table(100), n_estimators=3, folds=2, block_deg=0.2)
        self.assertEqual(bundle["sklearn_version"], sklearn.__version__)
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                   # la misma versión: sin advertencia
            check_version(bundle)
        with self.assertWarns(UserWarning) as caught:
            check_version(dict(bundle, sklearn_version="0.0.1"))
        self.assertIn("0.0.1", str(caught.warning))
        check_version({"model": None})                                       # un modelo antiguo sin el campo: nada que comparar

    def test_list_models_only_joblib_files_of_the_folder(self):
        import support
        from s2gcs.fire_rf import list_models
        client = support.FakeClient()
        for name in ("MODELS/rf_r03_2025-04.joblib", "MODELS/rf_r01_2025-02.joblib", "MODELS/notas.txt", "OTRA/rf_x.joblib"):
            client.bucket("bucket").blob(name).upload_from_string(b"x" * 1500)
        rows = list_models(client, "gs://bucket/MODELS")
        self.assertEqual([r["name"] for r in rows], ["rf_r01_2025-02", "rf_r03_2025-04"])
        self.assertEqual(rows[0]["uri"], "gs://bucket/MODELS/rf_r01_2025-02.joblib")

    def test_models_go_to_and_come_from_gcs(self):
        import support
        from s2gcs.fire_rf import load_bundle_gcs, save_bundle_gcs, train_rf
        client = support.FakeClient()
        bundle, _ = train_rf(training_table(100), n_estimators=5, folds=2, block_deg=0.2)
        uri = "gs://bucket/MODELS/rf_r01_2025-02.joblib"
        self.assertEqual(save_bundle_gcs(client, bundle, uri), uri)
        self.assertEqual(load_bundle_gcs(client, uri)["trained_on"], 100)
        with self.assertRaises(FileExistsError):
            save_bundle_gcs(client, bundle, uri)
        save_bundle_gcs(client, bundle, uri, overwrite=True)
        with self.assertRaises(FileNotFoundError):
            load_bundle_gcs(client, "gs://bucket/MODELS/falta.joblib")

    def test_classify_scene_writes_fire_and_masks(self):
        from s2gcs.daily_classify import classify_scene
        from s2gcs.fire_rf import train_rf
        bundle, _ = train_rf(training_table(), n_estimators=20, folds=2, block_deg=0.2)
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            scene.mkdir()
            self.write_scene(scene)
            out = Path(tmp) / "out" / "rf.tif"
            counts = classify_scene(str(scene), CALIBRATION, box(-74.95, 1.85, -74.85, 1.95), bundle, out)
            with rasterio.open(out) as src:
                fire, probability = src.read(1), src.read(2)
        self.assertGreater(counts["valid"], 0)
        left, right = fire[:, : fire.shape[1] // 2 - 3], fire[:, fire.shape[1] // 2 + 3:]
        self.assertTrue((left[left != 255] == 1).all())
        self.assertTrue((right[(right != 255)] == 0).all())
        self.assertTrue((fire == 255).any())                  # parche de nube y esquinas fuera de la caja
        self.assertTrue((probability[fire == 1] >= 50).all())

    def test_classify_scene_at_10_m_uses_the_b08_grid(self):
        from s2gcs.daily_classify import classify_scene
        from s2gcs.fire_rf import train_rf
        bundle, _ = train_rf(training_table(), n_estimators=20, folds=2, block_deg=0.2)
        self.assertEqual(bundle["pixel_m"], 20)               # las tablas sin scale_m se exportaron a 20 m
        bundle["pixel_m"] = 10
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            scene.mkdir()
            self.write_scene(scene)
            region = box(-74.95, 1.85, -74.85, 1.95)
            counts = classify_scene(str(scene), CALIBRATION, region, bundle, Path(tmp) / "a.tif")   # toma 10 del modelo
            counts20 = classify_scene(str(scene), CALIBRATION, region, dict(bundle, pixel_m=None), Path(tmp) / "b.tif")
            with rasterio.open(Path(tmp) / "a.tif") as a, rasterio.open(Path(tmp) / "b.tif") as b:
                fire = a.read(1)
                self.assertAlmostEqual(a.transform.a, 0.001)
                self.assertAlmostEqual(b.transform.a, 0.002)
        self.assertAlmostEqual(counts["region_pixels"] / counts20["region_pixels"], 4, delta=0.3)
        left, right = fire[:, : fire.shape[1] // 2 - 6], fire[:, fire.shape[1] // 2 + 6:]
        self.assertTrue((left[left != 255] == 1).all())
        self.assertTrue((right[right != 255] == 0).all())

    def test_asking_for_another_pixel_size_than_the_model_fails(self):
        from s2gcs.daily_classify import classify_scene
        from s2gcs.fire_rf import train_rf
        bundle, _ = train_rf(training_table(), n_estimators=5, folds=2, block_deg=0.2)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "20 m"):
                classify_scene(tmp, CALIBRATION, box(0, 0, 1, 1), bundle, Path(tmp) / "x.tif", pixel_m=10)

    def test_exclude_decides_which_scl_classes_are_left_out(self):
        from s2gcs.daily_classify import classify_scene
        from s2gcs.fire_rf import train_rf
        bundle, _ = train_rf(training_table(), n_estimators=10, folds=2, block_deg=0.2)
        region = box(-74.95, 1.85, -74.85, 1.95)
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            scene.mkdir()
            self.write_scene(scene, patch=3)                  # parche de sombra dentro de la región
            default = classify_scene(str(scene), CALIBRATION, region, bundle, Path(tmp) / "a.tif")
            relaxed = classify_scene(str(scene), CALIBRATION, region, bundle, Path(tmp) / "b.tif",
                                     exclude=(0, 1, 8, 9, 10))
        self.assertEqual(relaxed["valid"] - default["valid"], 100)   # los 10 x 10 píxeles del parche

    def write_scene(self, folder, patch=9):
        twenty, ten = from_origin(-75, 2, 0.002, 0.002), from_origin(-75, 2, 0.001, 0.001)
        # mitad izquierda de la región quemada (nir bajo, swir2 alto), mitad derecha verde, parche de nube arriba a la derecha
        def data(shape, burned, green):
            height, width = shape
            out = np.empty(shape, dtype="uint16")
            out[:, : width // 2] = burned
            out[:, width // 2:] = green
            return out
        # aquí los valores crudos son reflectancia x 100 x 100; la calibración de la prueba no tiene offset
        layers = {
            "SCL": (data((100, 100), 4, 4), twenty),
            "B02": (data((200, 200), 500, 500), ten), "B03": (data((200, 200), 600, 600), ten),
            "B04": (data((200, 200), 800, 400), ten), "B08": (data((200, 200), 900, 3000), ten),
            "B11": (data((100, 100), 2500, 2000), twenty), "B12": (data((100, 100), 2400, 900), twenty),
        }
        layers["SCL"][0][30:40, 60:70] = patch
        for name, (array, transform) in layers.items():
            with rasterio.open(Path(folder) / f"{name}.tif", "w", driver="GTiff", height=array.shape[0],
                               width=array.shape[1], count=1, dtype="uint16", crs="EPSG:4326",
                               transform=transform) as dst:
                dst.write(array, 1)


if __name__ == "__main__":
    unittest.main()
