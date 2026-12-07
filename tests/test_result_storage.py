import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import support
from s2gcs.gcs import file_sha256
from s2gcs.mosaic.storage import ResultPublisher, asset_folder, copy_artifact, mount_drive


class MissingAsset(Exception):
    code = 404


class FakeEarthEngine:
    def __init__(self):
        self.assets, self.operations, self.tasks = {}, {}, []
        self.data = self
        self.authenticated, self.project = False, None

    def Authenticate(self):
        self.authenticated = True

    def Initialize(self, project):
        self.project = project

    def getAsset(self, name):
        if name not in self.assets:
            raise MissingAsset(name)
        return self.assets[name]

    def createAsset(self, asset, name):
        self.assets[name] = dict(asset)
        return self.assets[name]

    def newTaskId(self):
        return [f"task-{len(self.tasks) + 1}"]

    def startIngestion(self, task_id, manifest, allow_overwrite=False):
        self.tasks.append((task_id, manifest, allow_overwrite))
        name = f"projects/test-project/operations/{task_id}"
        self.operations[name] = dict(done=False, metadata=dict(state="RUNNING"))
        return dict(name=name, id=task_id)

    def getOperation(self, name):
        return self.operations[name]

    def complete(self):
        for task_id, manifest, _ in self.tasks:
            self.operations[f"projects/test-project/operations/{task_id}"] = dict(done=True)
            self.assets[manifest["name"]] = dict(type="IMAGE", properties=manifest["properties"])


class ResultStorageTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.result = SimpleNamespace(path=self.root / "fire_rf_region_1_2026-01-v1.tif")
        with rasterio.open(self.result.path, "w", driver="GTiff", width=4, height=4, count=1, dtype="uint8",
                           nodata=255, crs="EPSG:32618", transform=from_origin(500000, 600000, 20, 20)) as dst:
            dst.write(np.array([[0, 1, 255, 0]] * 4, dtype="uint8"), 1)
        for key, filename in (("metrics_path", "metrics.json"), ("resources_path", "resources.csv"),
                              ("samples_path", "samples.geojson"), ("model_path", "model-v1.joblib"),
                              ("importance_path", "importance.csv")):
            path = self.root / filename
            path.write_text("test " + key)
            setattr(self.result, key, path)
        self.client = support.FakeClient()
        self.ee = FakeEarthEngine()
        self.options = dict(gee_project="test-project", gee_folder="projects/test-project/assets/fire/classifications")
        self.publisher = ResultPublisher(self.client, "gs://bucket/monthly", self.root / "drive",
                                         region_id=1, start_date="2026-01-01", end_date="2026-02-01",
                                         source="earth-search")
        with patch.dict(sys.modules, {"ee": self.ee}):
            self.publisher.prepare(self.options)

    def test_save_keeps_classes_nodata_and_publishes_without_overwrite(self):
        record = self.publisher.save(self.result, self.options)
        self.assertEqual(record["state"], "submitted")
        self.assertEqual(record["drive_status"], "ok")
        for key, filename in record["drive_files"].items():
            self.assertEqual(Path(filename).read_bytes(), getattr(self.result, key).read_bytes())
        task, manifest, overwrite = self.ee.tasks[0]
        self.assertFalse(overwrite)
        self.assertEqual(manifest["bands"][0]["pyramidingPolicy"], "MODE")
        self.assertEqual(manifest["bands"][0]["missingData"], dict(values=[255]))
        self.assertEqual(manifest["startTime"], "2026-01-01T00:00:00Z")
        self.assertEqual(manifest["endTime"], "2026-02-01T00:00:00Z")
        self.assertEqual(manifest["properties"]["sha256"], file_sha256(self.result.path))
        collection = self.options["gee_folder"] + "/model-v1"
        self.assertEqual(self.ee.assets[collection]["type"], "IMAGE_COLLECTION")
        self.assertEqual(manifest["name"], collection + "/1_2026_01_" + file_sha256(self.result.path)[:12])
        self.assertEqual(manifest["properties"]["model_id"], "model-v1")
        self.assertEqual(manifest["properties"]["period"], "2026_01")
        self.assertEqual(self.publisher.save(self.result, self.options)["state"], "submitted")
        self.assertEqual(len(self.ee.tasks), 1)
        self.ee.complete()
        completed = self.publisher.status(record)
        self.assertEqual(completed["state"], "done")
        self.assertEqual(json.loads(Path(record["record_path"]).read_text())["gee_status"], "complete")
        self.assertEqual(self.publisher.save(self.result, self.options)["state"], "done")
        self.assertEqual(len(self.ee.tasks), 1)

    def test_failed_ingestion_is_not_reported_as_saved(self):
        record = self.publisher.save(self.result, self.options)
        self.ee.operations[record["operation"]] = dict(done=True, error=dict(message="permission denied"))
        failed = self.publisher.status(record)
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["drive_status"], "ok")
        self.assertIn("permission denied", failed["error"])

    def test_transient_status_failure_keeps_pending_task(self):
        record = self.publisher.save(self.result, self.options)
        with patch.object(self.ee, "getOperation", side_effect=ConnectionError("offline")):
            pending = self.publisher.status(record)
        self.assertEqual(pending["state"], "submitted")
        self.assertIn("offline", pending["status_error"])

    def test_conflicting_existing_asset_is_never_overwritten(self):
        digest = file_sha256(self.result.path)
        target = self.options["gee_folder"] + "/model-v1/1_2026_01_" + digest[:12]
        self.ee.assets[target] = dict(type="IMAGE", properties=dict(sha256="different"))
        with self.assertRaisesRegex(ValueError, "otro contenido"):
            self.publisher.save(self.result, self.options)
        self.assertEqual(self.ee.tasks, [])
        self.assertEqual(self.ee.assets[target]["properties"]["sha256"], "different")
        self.assertTrue((self.root / "drive/classification" / self.result.path.name).is_file())

    def test_gcs_failure_retains_drive_and_retry_reuses_upload(self):
        bucket = self.client.bucket("bucket")
        with patch.object(bucket, "get_blob", side_effect=ConnectionError("offline")):
            with self.assertRaises(ConnectionError):
                self.publisher.save(self.result, self.options)
        self.assertTrue((self.root / "drive/classification" / self.result.path.name).is_file())
        self.assertEqual(self.publisher.save(self.result, self.options)["state"], "submitted")

    def test_different_drive_content_is_preserved(self):
        folder = self.root / "saved"
        original = copy_artifact(self.result.path, folder)
        before = original.read_bytes()
        self.result.path.write_bytes(b"changed")
        changed = copy_artifact(self.result.path, folder)
        self.assertNotEqual(original, changed)
        self.assertEqual(original.read_bytes(), before)
        self.assertEqual(changed.read_bytes(), b"changed")

    def test_destination_and_mount_validation(self):
        self.assertEqual(asset_folder("users/test/fire/"), "projects/earthengine-legacy/assets/users/test/fire")
        for value in ("", "projects/p/assets/../fire", "gs://b/x", "projects/p/assets/fire?token=1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                asset_folder(value)
        self.assertTrue(self.ee.authenticated)
        self.assertEqual(self.ee.project, "test-project")
        with patch("s2gcs.mosaic.storage.Path.is_dir", return_value=False), \
                patch.dict(sys.modules, {"google.colab": SimpleNamespace(drive=SimpleNamespace(mount=lambda _: None))}):
            with self.assertRaisesRegex(RuntimeError, "no quedó montado"):
                mount_drive("/content/drive/MyDrive/FuegoMonitor")


if __name__ == "__main__":
    unittest.main()
