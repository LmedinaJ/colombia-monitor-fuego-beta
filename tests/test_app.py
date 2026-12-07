import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import support
from s2gcs import app, gcs
from s2gcs.config import load_settings, override, validate
from s2gcs.stac import Scene
from test_stac import make_item

PRODUCTS = [f"S2B_MSIL2A_202601{day:02d}T153629_N0511_R068_T17NRG_20260105T205850.SAFE" for day in (5, 6, 7)]


class AppTests(unittest.TestCase):
    def test_full_run_with_fakes(self):
        out = Path(tempfile.mkdtemp())
        client = support.FakeClient()
        scenes = [Scene(product_id=product, acquisition=f"2026-01-{day:02d}T15:41:35Z", geometry={},
                        tile="17NRG", source="earth-search", item=make_item(product=product))
                  for product, day in zip(PRODUCTS, (5, 6, 7))]

        def fake_download(assets, calibration, folder, **kwargs):
            files = support.make_scene_files(folder)
            return files, dict(download_s=1.0, received_bytes=10, output_bytes=10, requests=13,
                               download_workers=13, downloaded_layers=13)

        patches = [
            patch("s2gcs.gcs.authenticate", return_value=client),
            patch("s2gcs.batch.list_scenes", return_value=scenes),
            patch("s2gcs.scene_job.calibrated_assets",
                  return_value=(support.fake_assets("http://x"), {"B02": {"scale": 1, "offset": 0}}, 0)),
            patch("s2gcs.scene_job.download_scene", side_effect=fake_download),
            patch("s2gcs.scene_job.upload_scene",
                  side_effect=lambda *a, **k: gcs.upload_scene(*a, describe=support.fake_describe, **k)),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

        settings = validate(override(load_settings(support.ROOT / "config" / "config.toml"), {
            "run.output_dir": str(out), "gcs.root": support.GCS_ROOT, "search.tiles": ["17NRG"],
            "run.scene_workers": 2}))
        result = app.execute(settings)

        bucket = client.bucket("bucket")
        manifests = [name for name in bucket.objects if name.endswith("/manifest.json") and "_logs" not in name]
        self.assertEqual(len(manifests), 3)
        logs = [name for name in bucket.objects if "/_logs/" in name]
        self.assertEqual(sorted(name.rsplit("/", 1)[-1] for name in logs),
                         ["batch_state.json", "download_log.jsonl", "download_summary.csv",
                          "upload_test_results.json"])
        self.assertEqual(sum(row["gcs_status"] == "ok" for row in result["rows"]), 3)
        state = json.loads(Path(result["download_summary"]).with_name("batch_state.json").read_text())
        self.assertTrue(state["complete"])
        self.assertTrue(result["gcs_logs"].startswith("gs://bucket/base/path/_logs/"))

        # Una segunda corrida encuentra todo archivado y no descarga nada.
        again = app.execute(settings)
        self.assertEqual({row["status"] for row in again["rows"]}, {"already_in_gcs"})


if __name__ == "__main__":
    unittest.main()
