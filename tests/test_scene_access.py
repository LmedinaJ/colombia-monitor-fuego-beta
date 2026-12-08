import json
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

import support  # noqa: F401
from s2gcs.fire_rf import scene_matrix
from s2gcs.scene_access import BAND_FILES, SceneArchive, corrected_calibration, has_boa_offset, quantize, reflectance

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


class QuantizeTests(unittest.TestCase):
    def test_truncates_like_the_m1_byte(self):
        values = np.array([0.0, 0.4, 0.99, 1.0, 12.0, 12.7, 300.0, -3.0])
        self.assertEqual(quantize(values).tolist(), [0, 0, 0, 1, 12, 12, 255, 0])

    def test_survives_float_error_just_below_an_integer(self):
        dn = np.array([1200, 4700, 100, 99], dtype="uint16")
        value = reflectance(dn, dict(scale=1e-4, offset=0.0))
        self.assertEqual(quantize(value).tolist(), [12, 47, 1, 0])

    def test_water_pixel_gets_the_same_nbr_as_in_the_mosaic(self):
        """SWIR2 de 0,6 %: el byte de M1 lo deja en 0 y el NBR en 1; sin truncar daría otro valor."""
        bands = dict(blue=2.0, green=3.0, red=2.0, nir=9.6, swir1=1.5, swir2=0.6)
        raw = {k: np.array([v], dtype="float32") for k, v in bands.items()}
        cut = {k: quantize(v) for k, v in raw.items()}
        names = ["swir2", "nbr"]
        self.assertAlmostEqual(float(scene_matrix(names, **cut)[0, 1]), 1.0, places=5)
        self.assertLess(float(scene_matrix(names, **raw)[0, 1]), 0.95)


try:
    import rasterio
    from rasterio.transform import from_origin
    HAVE_RASTERIO = True
except ImportError:
    HAVE_RASTERIO = False


def write_b04(folder, low, high, size=200):
    """Un B04 de prueba con valores de DN entre low y high."""
    rng = np.random.default_rng(0)
    data = rng.integers(low, high, (size, size)).astype("uint16")
    with rasterio.open(f"{folder}/B04.tif", "w", driver="GTiff", height=size, width=size, count=1, dtype="uint16",
                       crs="EPSG:4326", transform=from_origin(-75, 2, 0.001, 0.001)) as dst:
        dst.write(data, 1)


@unittest.skipUnless(HAVE_RASTERIO, "rasterio no está instalado")
class OffsetTests(unittest.TestCase):
    MANIFEST = {"B04": dict(scale=1e-4, offset=-0.1), "B08": dict(scale=1e-4, offset=-0.1)}

    def check(self, low, high, manifest):
        with tempfile.TemporaryDirectory() as tmp:
            write_b04(tmp, low, high)
            return has_boa_offset(f"{tmp}/B04.tif"), corrected_calibration(tmp, manifest)

    def test_a_file_without_the_offset_gets_offset_zero_even_if_the_manifest_says_minus_point_one(self):
        state, fixed = self.check(150, 900, self.MANIFEST)          # vegetación y agua: unos cientos de DN
        self.assertFalse(state)
        self.assertEqual(fixed["B04"]["offset"], 0.0)
        self.assertEqual(fixed["B08"]["scale"], 1e-4)

    def test_a_file_with_the_offset_keeps_it_and_one_that_says_zero_gets_it(self):
        state, fixed = self.check(1000, 3000, self.MANIFEST)         # los píxeles oscuros no bajan de ~1000
        self.assertTrue(state)
        self.assertEqual(fixed["B04"]["offset"], -0.1)
        _, fixed = self.check(1000, 3000, {"B04": dict(scale=1e-4, offset=0.0)})
        self.assertEqual(fixed["B04"]["offset"], -0.1)

    def test_when_it_cannot_tell_the_manifest_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_b04(tmp, 150, 900, size=20)                         # muy pocos píxeles
            self.assertIsNone(has_boa_offset(f"{tmp}/B04.tif"))
            self.assertEqual(corrected_calibration(tmp, self.MANIFEST), self.MANIFEST)
        self.assertEqual(corrected_calibration("/no/existe", self.MANIFEST), self.MANIFEST)


if __name__ == "__main__":
    unittest.main()