import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import support
from s2gcs import gcs, reports, scene_job
from s2gcs.config import load_settings, override, validate
from s2gcs.context import RunContext
from s2gcs.download import DownloadError
from s2gcs.stac import Scene
from test_stac import make_item


class SceneJobTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.client = support.FakeClient()
        self.item = make_item(**{"earthsearch:boa_offset_applied": True})
        self.scene = Scene(product_id=support.PRODUCT, acquisition=support.ACQUISITION, geometry={"type": "Polygon"},
                           tile="17NRG", source="earth-search", item=self.item)
        self.downloads = 0
        patches = [
            patch("s2gcs.scene_job.calibrated_assets",
                  return_value=(support.fake_assets("http://x"), {"B02": {"scale": 0.0001, "offset": 0.0}}, 0)),
            patch("s2gcs.scene_job.download_scene", side_effect=self.fake_download),
            patch("s2gcs.scene_job.upload_scene", side_effect=self.fake_upload),
            patch("s2gcs.gcs.time.sleep"),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def fake_download(self, assets, calibration, folder, **kwargs):
        self.downloads += 1
        files = support.make_scene_files(folder)
        return files, dict(download_s=1.0, received_bytes=1000, output_bytes=1000, requests=13,
                           download_workers=13, downloaded_layers=13)

    def fake_upload(self, *args, **kwargs):
        return gcs.upload_scene(*args, describe=support.fake_describe, **kwargs)

    def context(self, **options):
        settings = validate(override(load_settings(support.ROOT / "config" / "config.toml"),
                                     {"run.output_dir": str(self.dir), "gcs.root": support.GCS_ROOT, **options}))
        log = reports.EventLog(self.dir / "log.jsonl", "run")
        return RunContext(settings=settings, run_id="run", run_dir=self.dir, scenes_dir=self.dir / "scenes",
                          log=log, client=self.client)

    def test_download_upload_and_cleanup(self):
        ctx = self.context()
        row = scene_job.process_source(ctx, self.scene, "earth-search")
        self.assertEqual((row["status"], row["gcs_status"]), ("ok", "ok"))
        self.assertEqual(row["local_cleanup_status"], "ok")
        self.assertEqual(row["source_product_id"], support.PRODUCT)
        folder = self.dir / "scenes" / support.PRODUCT.replace("/", "_") / "earth-search"
        self.assertEqual(list(folder.glob("*.tif")), [])
        record = json.loads((folder / "scene_inputs.json").read_text())
        self.assertEqual(sorted(record["bands"]), sorted(support.BANDS))
        self.assertIsNotNone(gcs.stored_scene(self.client, support.GCS_ROOT, support.PRODUCT,
                                              support.ACQUISITION, "earth-search"))

    def test_files_are_kept_without_cleanup(self):
        ctx = self.context(**{"run.cleanup_after_upload": False})
        scene_job.process_source(ctx, self.scene, "earth-search")
        folder = self.dir / "scenes" / support.PRODUCT / "earth-search"
        self.assertEqual(len(list(folder.glob("*.tif"))), 13)

    def test_archived_scene_is_not_downloaded(self):
        ctx = self.context()
        scene_job.process_source(ctx, self.scene, "earth-search")
        self.downloads = 0
        row = scene_job.process_source(ctx, self.scene, "earth-search")
        self.assertEqual(row["status"], "already_in_gcs")
        self.assertEqual(self.downloads, 0)

    def test_upload_failure_keeps_the_files(self):
        ctx = self.context()
        with patch("s2gcs.scene_job.upload_scene", side_effect=ConnectionError("down")):
            row = scene_job.process_source(ctx, self.scene, "earth-search")
        self.assertEqual((row["status"], row["gcs_status"], row["gcs_error"]), ("ok", "failed", "ConnectionError"))
        folder = self.dir / "scenes" / support.PRODUCT / "earth-search"
        self.assertEqual(len(list(folder.glob("*.tif"))), 13)

    def test_download_failure(self):
        ctx = self.context()
        with patch("s2gcs.scene_job.download_scene", side_effect=DownloadError("HTTP 403", False)):
            row = scene_job.process_source(ctx, self.scene, "earth-search")
        self.assertEqual((row["status"], row["error"]), ("failed", "DownloadError"))
        self.assertNotIn("gcs_status", row)

    def test_gcs_disabled(self):
        ctx = self.context(**{"gcs.enabled": False})
        ctx.client = None
        row = scene_job.process_source(ctx, self.scene, "earth-search")
        self.assertEqual((row["status"], row["gcs_status"]), ("ok", "not_selected"))
        folder = self.dir / "scenes" / support.PRODUCT / "earth-search"
        self.assertEqual(len(list(folder.glob("*.tif"))), 13)

    def test_scene_time_is_added_to_every_row(self):
        ctx = self.context()
        rows = scene_job.process_scene(ctx, self.scene)
        self.assertEqual(len(rows), 1)
        self.assertIn("scene_elapsed_s", rows[0])


if __name__ == "__main__":
    unittest.main()
