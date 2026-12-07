import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import support
from s2gcs import batch, reports
from s2gcs.config import load_settings, override, validate
from s2gcs.context import RunContext
from s2gcs.stac import Scene


def make_scene(number):
    product = f"S2B_MSIL2A_202601{number:02d}T153629_N0511_R068_T17NRG_20260105T205850.SAFE"
    return Scene(product_id=product, acquisition=f"2026-01-{number:02d}T15:41:35Z", geometry={},
                 tile="17NRG", source="earth-search", item=None)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.scenes = [make_scene(n) for n in range(1, 8)]
        self.processed = []
        patches = [patch("s2gcs.batch.list_scenes", side_effect=lambda *args: list(self.scenes)),
                   patch("s2gcs.batch.process_scene", side_effect=self.fake_process),
                   patch("s2gcs.batch.find_archived", side_effect=self.fake_archived)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.archived_ids = set()
        self.failing = set()

    def fake_archived(self, client, root, targets, log=None):
        return {(product, source): dict(status="already_in_gcs", gcs_status="already_complete",
                                        gcs_manifest=f"gs://b/{product}/manifest.json")
                for product, _, source in targets if product in self.archived_ids}

    def fake_process(self, ctx, scene):
        self.processed.append(scene.product_id)
        if scene.product_id in self.failing:
            raise RuntimeError("boom")
        return [dict(source="earth-search", status="ok", gcs_status="ok", reference_product=scene.product_id,
                     received_bytes=10)]

    def run_batch(self, **run_options):
        settings = validate(override(load_settings(support.ROOT / "config" / "config.toml"),
                                     {"run.output_dir": str(self.dir), **run_options}))
        log = reports.EventLog(self.dir / "log.jsonl", "run")
        ctx = RunContext(settings=settings, run_id="run", run_dir=self.dir, scenes_dir=self.dir / "scenes",
                         log=log, client=object())
        return batch.run_batch(ctx, reports.RunReports(self.dir, log), ["17NRG"])

    def test_processes_every_pending_scene(self):
        self.archived_ids = {self.scenes[0].product_id, self.scenes[1].product_id}
        result = self.run_batch()
        self.assertEqual(sorted(self.processed), sorted(s.product_id for s in self.scenes[2:]))
        self.assertEqual(len(result["rows"]), 7)
        self.assertEqual(sum(row["status"] == "already_in_gcs" for row in result["rows"]), 2)

    def test_pilot_counts_only_pending_scenes(self):
        self.archived_ids = {self.scenes[0].product_id}
        result = self.run_batch(**{"run.all_scenes": False, "run.max_scenes": 2, "run.pending_only": True})
        self.assertEqual(len(self.processed), 2)
        self.assertEqual(result["deferred_scenes"], 4)
        self.assertEqual(len(result["rows"]), 3)

    def test_pilot_on_first_scenes(self):
        self.archived_ids = {self.scenes[0].product_id}
        self.run_batch(**{"run.all_scenes": False, "run.max_scenes": 2, "run.pending_only": False})
        self.assertEqual(self.processed, [self.scenes[1].product_id])

    def test_failed_scene_does_not_stop_the_batch(self):
        self.failing = {self.scenes[2].product_id}
        result = self.run_batch(**{"run.scene_workers": 2})
        self.assertEqual(len(self.processed), 7)
        failed = [row for row in result["rows"] if row["status"] == "failed"]
        self.assertEqual([row["reference_product"] for row in failed], [self.scenes[2].product_id])
        state = json.loads((self.dir / "batch_state.json").read_text())
        self.assertFalse(state["complete"])
        self.assertEqual(sum(item["status"] == "failed" for item in state["items"]), 1)

    def test_state_is_complete_when_everything_is_done(self):
        self.run_batch()
        state = json.loads((self.dir / "batch_state.json").read_text())
        self.assertTrue(state["complete"])

    def test_upload_failure_marks_the_scene_failed(self):
        original = self.fake_process

        def failing_upload(ctx, scene):
            rows = original(ctx, scene)
            rows[0]["gcs_status"] = "failed"
            return rows
        with patch("s2gcs.batch.process_scene", side_effect=failing_upload):
            self.run_batch()
        state = json.loads((self.dir / "batch_state.json").read_text())
        self.assertEqual(sum(item["status"] == "failed" for item in state["items"]), 7)

    def test_nothing_found(self):
        self.scenes = []
        with self.assertRaises(ValueError):
            self.run_batch()


class ReportTests(unittest.TestCase):
    def test_csv_uses_every_column(self):
        folder = Path(tempfile.mkdtemp())
        reports.write_csv(folder / "a.csv", [{"x": 1}, {"y": 2}])
        self.assertEqual((folder / "a.csv").read_text().split(), ["x,y", "1,", ",2"])

    def test_mirror_is_throttled_and_updates_the_same_object(self):
        client = support.FakeClient()
        mirror = reports.RunMirror(client, support.GCS_ROOT, "run1", every_s=3600)
        self.assertTrue(mirror.due("reports"))
        self.assertFalse(mirror.due("reports"))
        self.assertTrue(mirror.due("reports", force=True))
        path = Path(tempfile.mkdtemp()) / "download_summary.csv"
        path.write_text("a")
        mirror.upload(path)
        path.write_text("ab")
        mirror.upload(path)
        blob = client.bucket("bucket").objects["base/path/_logs/run1/download_summary.csv"]
        self.assertEqual(blob.content, b"ab")

    def test_finish_writes_the_timing_block(self):
        folder = Path(tempfile.mkdtemp())
        log = reports.EventLog(folder / "download_log.jsonl", "run")
        log.event("run_started")
        run_reports = reports.RunReports(folder, log)
        rows = [dict(source="earth-search", status="ok", gcs_status="ok", gcs_upload_s=3.14159,
                     received_bytes=2_000_000, gcs_uploaded_raster_bytes=2_000_000, reference_product="p"),
                dict(source="earth-search", status="already_in_gcs", reference_product="q")]
        run_reports.save_state({"items": []})
        result = run_reports.finish(rows, dict(run_id="run"))
        timing = json.loads(Path(result["upload_test_results"]).read_text())
        self.assertEqual(timing["skipped_complete"], 1)
        self.assertEqual(len(timing["scenes"]), 1)
        self.assertEqual(timing["scenes"][0]["gcs_upload_s"], 3.142)
        self.assertEqual(timing["scenes"][0]["uploaded_MB"], 2.0)


if __name__ == "__main__":
    unittest.main()
