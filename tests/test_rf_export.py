import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import support

try:
    import pandas  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

NAME = "rf_r01_scl013810_2025-02-06_18NWF_S2B_MSIL2A_20250206T152649_N0511_R025_T18NWF_20250206T190000.tif"


def make_files(folder, names=(NAME, "rf_r01_scl013810_2025-02-13_18NWG_S2A_X.tif")):
    for name in names:
        (Path(folder) / name).write_bytes(b"x" * 1000)
    (Path(folder) / "otro.txt").write_text("no")


def fake_ee(existing=()):
    ee = MagicMock()
    ee.EEException = type("EEException", (Exception,), {})

    def get_asset(path):
        if path not in existing:
            raise ee.EEException("not found")
        return {}

    ee.data.getAsset.side_effect = get_asset
    ee.data.newTaskId.return_value = ["task-1"]
    ee.data.startIngestion.return_value = {"id": "ingest-1"}
    return ee


@unittest.skipUnless(HAVE, "requiere pandas")
class GcsUploadTests(unittest.TestCase):
    def test_lists_only_the_results(self):
        from s2gcs.rf_export import result_files
        with tempfile.TemporaryDirectory() as tmp:
            make_files(tmp)
            self.assertEqual(len(result_files(tmp)), 2)

    def test_dry_run_uploads_nothing(self):
        from s2gcs.rf_export import result_files, upload_to_gcs
        client = support.FakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            make_files(tmp)
            table = upload_to_gcs(client, result_files(tmp), "gs://bucket/out/r01")
        self.assertEqual(set(table["status"]), {"dry_run"})
        self.assertEqual(client.bucket("bucket").objects, {})
        self.assertTrue(table["gcs_uri"].iloc[0].startswith("gs://bucket/out/r01/rf_r01"))

    def test_uploads_and_does_not_overwrite(self):
        from s2gcs.rf_export import result_files, upload_to_gcs
        client = support.FakeClient()
        with tempfile.TemporaryDirectory() as tmp:
            make_files(tmp)
            first = upload_to_gcs(client, result_files(tmp), "gs://bucket/out", dry_run=False)
            second = upload_to_gcs(client, result_files(tmp), "gs://bucket/out", dry_run=False)
        self.assertEqual(set(first["status"]), {"uploaded"})
        self.assertEqual(set(second["status"]), {"exists"})
        self.assertEqual(len(client.bucket("bucket").objects), 2)


@unittest.skipUnless(HAVE, "requiere pandas")
class GcsResultsTests(unittest.TestCase):
    def client(self):
        client = support.FakeClient()
        bucket = client.bucket("bucket")
        for name, size in (("res/r01/rf_r01_scl013810_2025-02-06_18NWF_a.tif", 10),
                           ("res/r01/rf_r01_scl0138910_2025-02-06_18NWF_a.tif", 20),
                           ("res/r01/otro.txt", 5), ("res/r02/rf_r02_scl013810_2025-02-06_18NWF_a.tif", 7)):
            bucket.blob(name).upload_from_string(b"x" * size)
        return client

    def test_lists_the_results_of_a_folder_and_of_a_run(self):
        from s2gcs.rf_export import gcs_results
        client = self.client()
        table = gcs_results(client, "gs://bucket/res/r01")
        self.assertEqual(table["file"].tolist(), ["rf_r01_scl013810_2025-02-06_18NWF_a.tif",
                                                  "rf_r01_scl0138910_2025-02-06_18NWF_a.tif"])
        self.assertEqual(set(table["status"]), {"exists"})
        self.assertEqual(table["gcs_uri"][0], "gs://bucket/res/r01/rf_r01_scl013810_2025-02-06_18NWF_a.tif")
        self.assertEqual(len(gcs_results(client, "gs://bucket/res/r01", tag="r01_scl013810")), 1)
        self.assertEqual(len(gcs_results(client, "gs://bucket/vacia")), 0)

    def test_the_table_works_for_ingest_to_gee(self):
        from s2gcs.rf_export import gcs_results, ingest_to_gee
        table = gcs_results(self.client(), "gs://bucket/res/r01", tag="r01_scl013810")
        result = ingest_to_gee(table, "projects/p/assets/c", dry_run=True, ee=fake_ee())
        self.assertEqual(result["asset"].tolist(), ["projects/p/assets/c/r01_18NWF_2025-02-06"])

    def test_download_results(self):
        import tempfile
        from s2gcs.rf_export import download_results
        client = self.client()
        with tempfile.TemporaryDirectory() as tmp:
            paths = download_results(client, "gs://bucket/res/r01", f"{tmp}/maps", tag="r01_scl013810")
            self.assertEqual([p.name for p in paths], ["rf_r01_scl013810_2025-02-06_18NWF_a.tif"])
            self.assertEqual(paths[0].stat().st_size, 10)
            again = download_results(client, "gs://bucket/res/r01", f"{tmp}/maps", tag="r01_scl013810")
            self.assertEqual(again, paths)


@unittest.skipUnless(HAVE, "requiere pandas")
class GeeTests(unittest.TestCase):
    def table(self, status="uploaded"):
        import pandas as pd
        return pd.DataFrame([dict(file=NAME, gcs_uri="gs://bucket/out/" + NAME, mb=1.0, status=status),
                             dict(file="rf_bad.tif", gcs_uri="gs://bucket/out/rf_bad.tif", mb=1.0, status="error")])

    def test_manifest(self):
        from s2gcs.rf_export import asset_name, gee_manifest
        manifest = gee_manifest("gs://bucket/out/" + NAME, "projects/p/assets/c/" + asset_name(NAME), NAME)
        self.assertEqual(manifest["tilesets"][0]["sources"][0]["uris"], ["gs://bucket/out/" + NAME])
        self.assertEqual([b["id"] for b in manifest["bands"]], ["fire", "probability"])
        self.assertEqual(manifest["bands"][0]["pyramidingPolicy"], "MODE")
        self.assertEqual(manifest["bands"][0]["missingData"], {"values": [255]})
        self.assertEqual(manifest["startTime"], "2025-02-06T00:00:00Z")
        properties = manifest["properties"]
        self.assertEqual((properties["region"], properties["date"], properties["tile"]), (1, "2025-02-06", "18NWF"))
        self.assertEqual((properties["month"], properties["tag"]), ("2025-02", "r01_scl013810"))
        self.assertNotIn("product", properties)
        self.assertNotIn("file", properties)
        self.assertEqual(manifest["name"], "projects/p/assets/c/r01_18NWF_2025-02-06")
        self.assertEqual(asset_name(NAME), "r01_18NWF_2025-02-06")

    def test_short_names_and_duplicates(self):
        from s2gcs.rf_export import asset_name, asset_names
        self.assertEqual(asset_name("rf_r12_scl0138910_2025-02-01_18NVG_S2C_MSIL2A_20250201T152721_N0511.tif"),
                         "r12_18NVG_2025-02-01")
        self.assertEqual(asset_name("algo raro.tif"), "algo_raro")
        same_day = ["rf_r01_scl013810_2025-02-09_18NWF_S2B_b.tif", "rf_r01_scl013810_2025-02-09_18NWF_S2A_a.tif",
                    "rf_r01_scl013810_2025-02-09_18NWG_S2A_a.tif"]
        names = asset_names(same_day)
        self.assertEqual(sorted(names.values()),
                         ["r01_18NWF_2025-02-09", "r01_18NWF_2025-02-09_2", "r01_18NWG_2025-02-09"])
        self.assertEqual(names["rf_r01_scl013810_2025-02-09_18NWF_S2A_a.tif"], "r01_18NWF_2025-02-09")

    def test_dry_run_does_not_touch_gee(self):
        from s2gcs.rf_export import ingest_to_gee
        ee = fake_ee()
        result = ingest_to_gee(self.table("dry_run"), "projects/p/assets/c", dry_run=True, ee=ee)
        self.assertEqual(result["status"].tolist(), ["dry_run"])
        ee.data.startIngestion.assert_not_called()
        ee.data.createAsset.assert_not_called()

    def test_starts_the_ingestion_and_creates_the_collection(self):
        from s2gcs.rf_export import asset_name, ingest_to_gee
        ee = fake_ee()
        result = ingest_to_gee(self.table(), "projects/p/assets/folder/c", dry_run=False, ee=ee)
        self.assertEqual(result["status"].tolist(), ["started"])
        self.assertEqual(result["task"].tolist(), ["ingest-1"])
        types = [call.args[0]["type"] for call in ee.data.createAsset.call_args_list]
        self.assertEqual(types, ["FOLDER", "IMAGE_COLLECTION"])
        sent = ee.data.startIngestion.call_args.args[1]
        self.assertEqual(sent["name"], "projects/p/assets/folder/c/" + asset_name(NAME))

    def test_existing_assets_are_skipped(self):
        from s2gcs.rf_export import asset_name, ingest_to_gee
        collection = "projects/p/assets/c"
        ee = fake_ee(existing={collection, f"{collection}/{asset_name(NAME)}"})
        result = ingest_to_gee(self.table(), collection, dry_run=False, ee=ee)
        self.assertEqual(result["status"].tolist(), ["exists"])
        ee.data.startIngestion.assert_not_called()

    def test_properties_and_overwrite(self):
        from s2gcs.rf_export import asset_name, ingest_to_gee, model_properties
        collection = "projects/p/assets/c"
        ee = fake_ee(existing={collection, f"{collection}/{asset_name(NAME)}"})
        table = self.table()
        table["classified_at"] = "2026-12-03"
        props = model_properties({"name": "rf_r01_2025-02", "trained_at": "2026-12-01", "pixel_m": 20})
        result = ingest_to_gee(table, collection, dry_run=False, ee=ee, overwrite=True, properties=props)
        self.assertEqual(result["status"].tolist(), ["replaced"])
        ee.data.deleteAsset.assert_called_once_with(f"{collection}/{asset_name(NAME)}")
        sent = ee.data.startIngestion.call_args.args[1]["properties"]
        self.assertEqual((sent["model"], sent["pixel_m"], sent["classified_at"]), ("rf_r01_2025-02", 20, "2026-12-03"))


if __name__ == "__main__":
    unittest.main()
