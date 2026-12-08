import datetime as dt
import unittest

import support
from s2gcs import cleanup

try:
    import pandas as pd
    HAVE = True
except ImportError:
    HAVE = False

MODELS = "gs://bucket/MONITOR/MODELS"
RESULTS = "gs://bucket/MONITOR/RF_DAILY"


def put(client, name, size=1500, when=None):
    blob = client.bucket("bucket").blob(name)
    blob.upload_from_string(b"x" * size)
    blob.updated = when or dt.datetime(2026, 12, 8)
    return blob


def tif(folder, tag, day="2025-02-06", tile="18NWF", product="S2B_P"):
    return f"MONITOR/RF_DAILY/{folder}/rf_{tag}_{day}_{tile}_{product}.tif"


class FakeImages:
    """Lo mínimo de ee para listar y borrar imágenes de una colección."""
    class EEException(Exception):
        pass

    def __init__(self, features):
        self.features = {f["id"]: f for f in features}
        self.deleted = []
        outer = self

        class Collection:
            def __init__(self, path):
                self.path = path

            def limit(self, n):
                return self

            def getInfo(self):
                return {"features": list(outer.features.values())}

        class Data:
            @staticmethod
            def getAsset(asset):
                if asset not in outer.features:
                    raise FakeImages.EEException("no existe")
                return outer.features[asset]

            @staticmethod
            def deleteAsset(asset):
                outer.deleted.append(asset)
                outer.features.pop(asset)

        self.ImageCollection, self.data = Collection, Data


def image(asset, region, month, tag="r01_scl013810_10m"):
    return {"id": asset, "properties": dict(region=region, month=month, date=f"{month}-06", tile="18NWF", tag=tag,
                                           model="rf_r01_2025-02", classified_at="2026-12-08")}


@unittest.skipUnless(HAVE, "requiere pandas")
class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        for name in ("rf_r01_2025-02", "rf_r03_2025-04"):
            put(self.client, f"MONITOR/MODELS/{name}.joblib", 2_000_000)
            put(self.client, f"MONITOR/MODELS/{name}.json", 800)
        put(self.client, "MONITOR/MODELS/notas.txt")
        for folder, tag, day in (("r01_2025-02", "r01_scl013810_10m", "2025-02-03"), ("r01_2025-02", "r01_scl013810_10m", "2025-02-06"),
                                 ("r01_2025-02", "r01_scl01810_10m", "2025-02-06"), ("r03_2025-04", "r03_scl013810_20m", "2025-04-02")):
            put(self.client, tif(folder, tag, day, product=f"P{day}"), 3_000_000)
        put(self.client, "MONITOR/RF_DAILY/r01_2025-02/otro_archivo.tif")        # no es un resultado: nunca se toca
        put(self.client, "MONITOR/RF_DAILY/r01_2025-02/informe.csv")

    def test_listing_models_and_results(self):
        models = cleanup.available_models(self.client, MODELS)
        self.assertEqual(list(models["modelo"]), ["rf_r01_2025-02", "rf_r03_2025-04"])
        self.assertTrue(models["json"].all())
        self.assertEqual(models.loc[0, "actualizado"], "2026-12-08")
        folders = cleanup.result_folders(self.client, RESULTS)
        self.assertEqual(len(folders), 3)
        first = folders[(folders["carpeta"] == "r01_2025-02") & (folders["tag"] == "r01_scl013810_10m")].iloc[0]
        self.assertEqual((first["escenas"], first["desde"], first["hasta"]), (2, "2025-02-03", "2025-02-06"))
        self.assertEqual(first["mb"], 6.0)

    def test_deleting_models_is_a_dry_run_by_default_and_takes_the_json_too(self):
        plan = cleanup.delete_models(self.client, MODELS, ["rf_r01_2025-02"])
        self.assertEqual(set(plan["estado"]), {"dry_run"})
        self.assertEqual(len(plan), 2)
        self.assertEqual(len(cleanup.available_models(self.client, MODELS)), 2)              # no se borró nada
        done = cleanup.delete_models(self.client, MODELS, ["rf_r01_2025-02", "no_existe"], dry_run=False)
        self.assertEqual(sorted(done["estado"]), ["deleted", "deleted", "missing", "missing"])
        self.assertEqual(list(cleanup.available_models(self.client, MODELS)["modelo"]), ["rf_r03_2025-04"])
        self.assertIsNotNone(self.client.bucket("bucket").get_blob("MONITOR/MODELS/notas.txt"))   # otros archivos, intactos
        for bad in ("", "carpeta/rf_x", ):
            with self.assertRaises(ValueError):
                cleanup.delete_models(self.client, MODELS, [bad])

    def test_deleting_results_by_folder_and_tag_only_touches_rf_tifs(self):
        plan = cleanup.delete_results(self.client, RESULTS, ["r01_2025-02"])
        self.assertEqual(len(plan), 3)
        self.assertEqual(set(plan["estado"]), {"dry_run"})
        self.assertEqual(len(cleanup.delete_results(self.client, RESULTS, ["r01_2025-02"], tag="r01_scl013810_10m")), 2)
        done = cleanup.delete_results(self.client, RESULTS, ["r01_2025-02"], tag="r01_scl013810_10m", dry_run=False)
        self.assertEqual(set(done["estado"]), {"deleted"})
        left = cleanup.result_folders(self.client, RESULTS)
        self.assertEqual(sorted(zip(left["carpeta"], left["tag"])),
                         [("r01_2025-02", "r01_scl01810_10m"), ("r03_2025-04", "r03_scl013810_20m")])
        bucket = self.client.bucket("bucket")
        self.assertIsNotNone(bucket.get_blob("MONITOR/RF_DAILY/r01_2025-02/otro_archivo.tif"))
        self.assertIsNotNone(bucket.get_blob("MONITOR/RF_DAILY/r01_2025-02/informe.csv"))
        for bad in ("", "r01_2025-02/otra", ):
            with self.assertRaises(ValueError):
                cleanup.delete_results(self.client, RESULTS, [bad])

    def test_gee_images_listed_selected_by_folder_and_deleted(self):
        ee = FakeImages([image("c/r01_18NWF_2025-02-03", 1, "2025-02"), image("c/r01_18NWF_2025-02-06", 1, "2025-02", "r01_scl01810_10m"),
                         image("c/r03_18NWF_2025-04-02", 3, "2025-04", "r03_scl013810_20m")])
        images = cleanup.gee_images(ee, "c")
        self.assertEqual(len(images), 3)
        self.assertEqual(cleanup.folder_fields("r01_2025-02"), (1, "2025-02"))
        self.assertEqual(cleanup.folder_fields("raro"), (None, None))
        chosen = cleanup.gee_images_of(images, ["r01_2025-02"])
        self.assertEqual(list(chosen["asset"]), ["c/r01_18NWF_2025-02-03", "c/r01_18NWF_2025-02-06"])
        self.assertEqual(list(cleanup.gee_images_of(images, ["r01_2025-02"], tag="r01_scl01810_10m")["asset"]), ["c/r01_18NWF_2025-02-06"])
        self.assertTrue(cleanup.gee_images_of(images, ["raro"]).empty)
        plan = cleanup.delete_gee_images(ee, list(chosen["asset"]))
        self.assertEqual(set(plan["estado"]), {"dry_run"})
        self.assertEqual(ee.deleted, [])
        done = cleanup.delete_gee_images(ee, list(chosen["asset"]) + ["c/no_existe"], dry_run=False)
        self.assertEqual(sorted(done["estado"]), ["deleted", "deleted", "missing"])
        self.assertEqual(list(cleanup.gee_images(ee, "c")["asset"]), ["c/r03_18NWF_2025-04-02"])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE, "requiere pandas")
class CleanupPanelTests(unittest.TestCase):
    setUp = CleanupTests.setUp

    def test_the_selection_is_a_dry_run_until_asked_to_delete(self):
        from s2gcs.cleanup_ui import run_selection
        ee = FakeImages([image("c/r01_18NWF_2025-02-03", 1, "2025-02")])
        images = cleanup.gee_images(ee, "c")
        parts = run_selection(self.client, MODELS, RESULTS, models=["rf_r01_2025-02"], folders=["r01_2025-02"], gee=images, ee=ee)
        self.assertEqual([title.split(" (")[0] for title, _ in parts], ["Modelos", "Resultados en GCS", "Imágenes de GEE"])
        self.assertTrue(all(set(table["estado"]) == {"dry_run"} for _, table in parts))
        self.assertEqual(ee.deleted, [])
        run_selection(self.client, MODELS, RESULTS, folders=["r01_2025-02"], tag="r01_scl01810_10m", delete=True)
        self.assertEqual(len(cleanup.result_folders(self.client, RESULTS)), 2)
        self.assertEqual(run_selection(self.client, MODELS, RESULTS), [])

    def test_the_panel_only_deletes_with_the_switch_off_and_the_word(self):
        try:
            import ipywidgets  # noqa: F401
        except ImportError:
            self.skipTest("requiere ipywidgets")
        from s2gcs.cleanup_ui import CleanupPanel
        panel = CleanupPanel(cleanup.available_models(self.client, MODELS), cleanup.result_folders(self.client, RESULTS), None,
                             self.client, MODELS, RESULTS)
        self.assertEqual([v for _, v in panel.folders.options], ["r01_2025-02", "r03_2025-04"])
        self.assertTrue(panel.in_gee.disabled)
        panel.models.value = ("rf_r01_2025-02",)
        panel.click()                                                                  # solo mostrar: no borra
        self.assertEqual(len(cleanup.available_models(self.client, MODELS)), 2)
        panel.only_show.value = False
        panel.click()                                                                  # sin la palabra: tampoco
        self.assertEqual(len(cleanup.available_models(self.client, MODELS)), 2)
        panel.confirm.value = "BORRAR"
        panel.click()
        self.assertEqual(list(cleanup.available_models(self.client, MODELS)["modelo"]), ["rf_r03_2025-04"])
