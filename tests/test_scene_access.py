import json
import unittest
from unittest.mock import MagicMock

import numpy as np

import support  # noqa: F401
from s2gcs.scene_access import BAND_FILES, SceneArchive, reflectance

SCENE = dict(tile="18NWF", day="2025-02-06", source="earth-search", level="L2A", product="S2B_P")


class SceneAccessTests(unittest.TestCase):
    def test_paths(self):
        archive = SceneArchive(MagicMock(), "gs://bucket/base/path")
        folder = "base/path/18NWF/2025-02-06/earth-search/L2A/S2B_P"
        self.assertEqual(archive.folder(SCENE), folder)
        self.assertEqual(archive.path(SCENE), f"/vsigs/bucket/{folder}")
        self.assertEqual(archive.manifest_url(SCENE), f"gs://bucket/{folder}/manifest.json")

    def test_calibration_is_read_once_per_scene(self):
        client = MagicMock()
        blob = client.bucket.return_value.blob.return_value
        blob.download_as_bytes.return_value = json.dumps({"calibration": {"B02": dict(scale=1e-4, offset=-0.1)}}).encode()
        archive = SceneArchive(client, "gs://bucket/base")
        self.assertEqual(archive.calibration(SCENE)["B02"]["offset"], -0.1)
        archive.calibration(SCENE)
        self.assertEqual(blob.download_as_bytes.call_count, 1)

    def test_reflectance_is_x100_and_never_negative(self):
        calibration = dict(scale=0.0001, offset=-0.1)
        values = reflectance(np.array([900, 1000, 2000]), calibration)
        np.testing.assert_allclose(values, [0.0, 0.0, 10.0], atol=1e-4)
        self.assertAlmostEqual(float(reflectance(np.array([2000]), calibration, shift=-4)[0]), 6.0, places=4)

    def test_download_gets_the_seven_files_and_says_which_one_is_missing(self):
        import tempfile
        client = support.FakeClient()
        archive = SceneArchive(client, "gs://bucket/base")
        folder = archive.folder(SCENE)
        for band in [*BAND_FILES.values(), "SCL"]:
            client.bucket("bucket").blob(f"{folder}/{band}.tif").upload_from_string(band.encode())
        with tempfile.TemporaryDirectory() as tmp:
            path = archive.download(SCENE, f"{tmp}/escena")
            self.assertEqual(sorted(p.name for p in path.iterdir()),
                             sorted(f"{band}.tif" for band in [*BAND_FILES.values(), "SCL"]))
            self.assertEqual((path / "B08.tif").read_bytes(), b"B08")
            del client.bucket("bucket").objects[f"{folder}/B12.tif"]
            with self.assertRaises(FileNotFoundError) as caught:
                archive.download(SCENE, f"{tmp}/otra")
            self.assertIn("B12.tif", str(caught.exception))

    def test_bands_are_the_minnbr_ones(self):
        self.assertEqual(BAND_FILES["nir"], "B08")
        self.assertEqual(list(BAND_FILES), ["blue", "green", "red", "nir", "swir1", "swir2"])


if __name__ == "__main__":
    unittest.main()
