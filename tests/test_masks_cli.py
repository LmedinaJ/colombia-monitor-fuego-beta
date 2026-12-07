import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support
import masks_batch
from s2gcs import gcs
from s2gcs.config import load_settings
from s2gcs.download import SceneFiles
from test_masks import HAS_RASTERIO, make_scene

PRODUCTS = [("S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850.SAFE", "2026-01-05T15:41:35Z"),
            ("S2B_MSIL2A_20260110T153629_N0511_R068_T17NRG_20260110T205850.SAFE", "2026-01-10T15:41:35Z"),
            ("S2C_MSIL2A_20260118T145731_N0511_R039_T19NEC_20260118T174110.SAFE", "2026-01-18T15:02:22Z")]


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class SelectionCliTests(unittest.TestCase):
    def setUp(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
        except ImportError:
            self.skipTest("matplotlib no está instalado")
        self.dir = Path(tempfile.mkdtemp())
        self.client = support.FakeClient()
        self.root = load_settings(support.ROOT / "config" / "config.toml").gcs.root
        scene = make_scene(self.dir / "source", scl_values=np.tile(np.array([[4, 9]], dtype="uint8"), (60, 30)))
        files = SceneFiles(folder=self.dir / "source", calibration=scene.calibration,
                           paths={band: (path, 1) for band, path in scene.files.items()})
        for product, stamp in PRODUCTS:
            gcs.upload_scene(self.client, self.root, files, product_id=product, acquisition=stamp, geometry=None,
                             source="earth-search", workers=2, chunk_mib=1, attempts=2)
        patcher = patch("s2gcs.gcs.authenticate", return_value=self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cli(self, *flags):
        argv = [*flags, "--methods", "scl", "--no-show", "--no-install", "--out", str(self.dir / "out"),
                "--work-dir", str(self.dir / "work")]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            report = masks_batch.main(argv)
        return report, out.getvalue()

    def products(self, report):
        return [row["product"] for row in report["scenes"]]

    def test_tile(self):
        report, out = self.run_cli("--tile", "17nrg")
        self.assertEqual(self.products(report), [PRODUCTS[0][0], PRODUCTS[1][0]])
        self.assertIn("tesela 17NRG", report["selection"]["description"])
        self.assertIn("Selección:", out)

    def test_random_with_a_seed_is_repeatable(self):
        first, _ = self.run_cli("--random", "2", "--seed", "5")
        second, _ = self.run_cli("--random", "2", "--seed", "5")
        self.assertEqual(self.products(first), self.products(second))
        self.assertEqual(len(first["scenes"]), 2)
        self.assertEqual(first["selection"]["seed"], 5)
        self.assertIn("2 de 3 escenas completas", first["selection"]["description"])

    def test_random_inside_a_tile_and_dates(self):
        report, _ = self.run_cli("--tile", "17NRG", "--random", "1", "--seed", "1")
        self.assertEqual(len(report["scenes"]), 1)
        self.assertTrue(report["scenes"][0]["product"].startswith("S2B_"))
        report, _ = self.run_cli("--start-date", "2026-01-08", "--end-date", "2026-01-31")
        self.assertEqual(self.products(report), [PRODUCTS[1][0], PRODUCTS[2][0]])

    def test_limit_takes_the_first_scenes(self):
        report, _ = self.run_cli("--tile", "17NRG", "19NEC", "--limit", "1")
        self.assertEqual(self.products(report), [PRODUCTS[0][0]])

    def test_selection_is_added_to_explicit_scenes(self):
        report, _ = self.run_cli("--scenes", PRODUCTS[2][0], "--random", "1", "--seed", "2", "--tile", "17NRG")
        self.assertEqual(len(report["scenes"]), 2)
        self.assertIn(PRODUCTS[2][0], self.products(report))

    def test_report_mentions_the_selection(self):
        report, _ = self.run_cli("--tile", "19NEC")
        self.assertIn("Selección: 1 de 1", Path(report["files"]["markdown"]).read_text())

    def test_no_match_or_bad_tile_exit_with_an_error(self):
        for flags in (("--tile", "18NUG"), ("--tile", "not-a-tile"), ()):
            with self.subTest(flags=flags):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                    self.run_cli(*flags)
                self.assertEqual(stop.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
