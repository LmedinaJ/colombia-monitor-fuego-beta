import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support
from s2gcs import gcs
from s2gcs.config import MaskConfig
from s2gcs.download import SceneFiles
from s2gcs.masks import batch, runner
from test_masks import HAS_RASTERIO, make_scene

OTHER = "S2C_MSIL2A_20260118T145731_N0511_R039_T19NEC_20260118T174110.SAFE"


class ItemTests(unittest.TestCase):
    def test_parse_items(self):
        items = batch.parse_items(["a", " b  # note", "", "# only a comment", "a", "gs://x/manifest.json"])
        self.assertEqual(items, ["a", "b", "gs://x/manifest.json"])

    def test_day_in_the_product_name_and_neighbours(self):
        client = support.FakeClient()
        bucket = client.bucket("bucket")
        # La escena está guardada bajo el día anterior al de su nombre.
        key = "base/path/17NRG/2026-01-04/earth-search/L2A/" + support.PRODUCT.removesuffix(".SAFE") + "/manifest.json"
        bucket.objects[key] = bucket.blob(key)
        url = batch.resolve_manifest(client, support.GCS_ROOT, support.PRODUCT, "earth-search")
        self.assertEqual(url, "gs://bucket/" + key)

    def test_missing_product(self):
        with self.assertRaises(FileNotFoundError):
            batch.resolve_manifest(support.FakeClient(), support.GCS_ROOT, support.PRODUCT, "earth-search")
        with self.assertRaises(ValueError):
            batch.resolve_manifest(support.FakeClient(), support.GCS_ROOT, "no-date", "earth-search")


def sample_report():
    methods = {"scl_default": dict(seconds=1.0, timings=dict(read=0.4, write=0.5), not_clear_pct=29.7, device=None,
                                   excluded_classes=[0, 1, 3, 8, 9, 10]),
               "cloudsen12": dict(seconds=100.0, timings=dict(read=30.0, model=50.0, blend=15.0, write=5.0),
                                  not_clear_pct=31.4, device="cuda")}
    ok = dict(item="A", status="ok", product="A.SAFE", fetch_s=40.0, fetch_MB=1100.0, fetch_MB_s=27.5,
              figure_s=9.0, figure="/x/a.png", methods=methods, total_s=150.0)
    bad = dict(item="B", status="failed", error="FileNotFoundError: no manifest", total_s=1.0)
    return dict(hardware=dict(gpu="Tesla T4", gpu_memory_gb=15.8, cpus=2, ram_gb=12.7, torch="2.9"),
                model_load_s=dict(cloudsen12=3.5, omnicloudmask=6.0), batch_s=300.0, scenes=[ok, bad])


class ReportTests(unittest.TestCase):
    def test_markdown(self):
        text = batch.format_markdown(sample_report())
        for expected in ("Tesla T4", "1 correctas de 2", "cloudsen12 3.5 s", "5.0 min", "| 1 | A | 40.0 | 28 | 1.0 | 100.0 | 9.0 | 150.0 |",
                         "↳ FileNotFoundError", "**Suma**", "**Media**", "| CloudSEN12 | 30.0 | 50.0 | 15.0 | 5.0 |",
                         "31.4", "/x/a.png"):
            self.assertIn(expected, text)

    def test_flat_rows(self):
        rows = batch.flat_rows(sample_report())
        self.assertEqual(rows[0]["cloudsen12_model_s"], 50.0)
        self.assertEqual(rows[0]["scl_default_not_clear_pct"], 29.7)
        self.assertEqual(rows[1]["status"], "failed")

    def test_markdown_without_any_scene(self):
        report = sample_report()
        report["scenes"] = [report["scenes"][1]]
        self.assertIn("0 correctas de 1", batch.format_markdown(report))

    def test_files_are_written(self):
        folder = Path(tempfile.mkdtemp())
        files = batch.write_reports(sample_report(), folder)
        self.assertEqual(json.loads(Path(files["json"]).read_text())["batch_s"], 300.0)
        self.assertIn("cloudsen12_s", Path(files["csv"]).read_text().splitlines()[0])


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class RunBatchTests(unittest.TestCase):
    def setUp(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
        except ImportError:
            self.skipTest("matplotlib no está instalado")
        self.dir = Path(tempfile.mkdtemp())
        self.client = support.FakeClient()
        scene = make_scene(self.dir / "source", scl_values=np.tile(np.array([[4, 9]], dtype="uint8"), (60, 30)))
        files = SceneFiles(folder=self.dir / "source", calibration=scene.calibration,
                           paths={band: (path, 1) for band, path in scene.files.items()})
        gcs.upload_scene(self.client, support.GCS_ROOT, files, product_id=support.PRODUCT,
                         acquisition=support.ACQUISITION, geometry=None, source="earth-search", workers=2,
                         chunk_mib=1, attempts=2)
        self.cfg = dataclasses.replace(MaskConfig(), weights_dir=str(self.dir), device="cpu")

    def run_batch(self, items, **kwargs):
        options = dict(client=self.client, root=support.GCS_ROOT, work_dir=self.dir / "work", out_dir=self.dir / "out",
                       log=lambda *a: None)
        options.update(kwargs)
        return batch.run_batch(items, self.cfg, **options)

    def test_product_id_end_to_end(self):
        report = self.run_batch([support.PRODUCT, OTHER], methods=["scl"])
        first, second = report["scenes"]
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["methods"]["scl_default"]["not_clear_pct"], 50.0)
        self.assertEqual(set(first["methods"]), {"scl_default", "scl_clouds", "scl_clouds_cirrus"})
        self.assertIn("Clases SCL", Path(report["files"]["markdown"]).read_text())
        self.assertGreater(first["fetch_MB"], 0)
        self.assertTrue(Path(first["figure"]).exists())
        self.assertEqual(second["status"], "failed")
        self.assertIn("FileNotFoundError", second["error"])
        self.assertFalse((self.dir / "work" / support.PRODUCT.removesuffix(".SAFE")).exists())
        self.assertTrue(Path(report["files"]["markdown"]).exists())
        self.assertIn("1 correctas de 2", Path(report["files"]["markdown"]).read_text())

    def test_keep_scenes_and_manifest_url(self):
        _, prefix = gcs.scene_location(support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")
        report = self.run_batch([f"gs://bucket/{prefix}"], methods=["scl"], keep=True)
        self.assertEqual(report["scenes"][0]["status"], "ok")
        self.assertTrue((self.dir / "work" / support.PRODUCT.removesuffix(".SAFE") / "B02.tif").exists())

    def test_local_folder_and_crop(self):
        record = self.dir / "source" / "scene_inputs.json"
        scene = make_scene(self.dir / "local")
        record = self.dir / "local" / "scene_inputs.json"
        record.write_text(json.dumps(dict(product_id="LOCAL", calibration=scene.calibration,
                                          bands={b: dict(file=str(p), channel=1) for b, p in scene.files.items()})))
        report = self.run_batch([str(self.dir / "local")], methods=["scl"], crop=(30, 60, 60), client=None)
        row = report["scenes"][0]
        self.assertEqual((row["status"], row["fetch_s"], row["window"]["height"]), ("ok", 0.0, 60))

    def test_models_are_loaded_once_and_timed(self):
        loads = []

        class Model:
            bands = list(support.BANDS[:-1])

        def load(weights_dir, device):
            loads.append(1)
            return Model(), "cpu"

        def scores(model, array):
            out = np.zeros((4,) + array.shape[1:], dtype="float32")
            out[1] = 1.0
            return out

        with patch("s2gcs.masks.cloudsen12.load_model", side_effect=load), \
                patch("s2gcs.masks.cloudsen12.probabilities", side_effect=scores), \
                patch.object(runner.Models, "warm_up_omnicloudmask",
                             lambda self: self.load_seconds.update(omnicloudmask=1.5)), \
                patch("s2gcs.masks.omnicloudmask.classify",
                      side_effect=lambda scene, window, **kw: np.zeros((window.height, window.width), dtype="uint8")):
            report = self.run_batch([support.PRODUCT, support.PRODUCT],
                                    methods=["scl", "cloudsen12", "omnicloudmask"])
        self.assertEqual(len(loads), 1)
        self.assertEqual(set(report["model_load_s"]), {"cloudsen12", "omnicloudmask"})
        for row in report["scenes"]:
            self.assertEqual(row["status"], "ok")
            self.assertEqual(set(row["methods"]["cloudsen12"]["timings"]), {"read", "model", "blend", "write"})
            self.assertEqual(row["methods"]["cloudsen12"]["not_clear_pct"], 100.0)
            self.assertEqual(row["methods"]["omnicloudmask"]["not_clear_pct"], 0.0)
        text = Path(report["files"]["markdown"]).read_text()
        self.assertIn("Modelo", text)
        self.assertIn("OmniCloudMask", text)


if __name__ == "__main__":
    unittest.main()
