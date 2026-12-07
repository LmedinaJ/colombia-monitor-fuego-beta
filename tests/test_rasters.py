import importlib.util
import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401
from s2gcs import gcs, rasters

HAS_RASTERIO = importlib.util.find_spec("rasterio") is not None


def write_tif(path, count=1, nodata=None, crs="EPSG:32618"):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=8, height=6, count=count, dtype="float32",
                       crs=crs, transform=from_origin(500000, 600000, 10, 10), nodata=nodata) as dst:
        dst.write(np.ones((count, 6, 8), dtype="float32"))


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class RasterTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_valid_cog(self):
        write_tif(self.dir / "a.tif")
        rasters.check_raster(self.dir / "a.tif")

    def test_rejects_several_bands_or_no_crs(self):
        write_tif(self.dir / "multi.tif", count=2)
        write_tif(self.dir / "nocrs.tif", crs=None)
        for name in ("multi.tif", "nocrs.tif"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    rasters.check_raster(self.dir / name)

    def test_rejects_a_text_file(self):
        (self.dir / "bad.tif").write_text("not a raster")
        with self.assertRaises(Exception):
            rasters.check_raster(self.dir / "bad.tif")

    def test_description_is_json_ready(self):
        import json
        import math
        write_tif(self.dir / "a.tif", nodata=math.nan)
        info = rasters.describe_raster(self.dir / "a.tif")
        self.assertEqual(info["shape"], [6, 8])
        self.assertEqual(info["count"], 1)
        self.assertEqual(info["nodata"], ["NaN"])
        self.assertEqual(info["crs"], "EPSG:32618")
        json.dumps(info, allow_nan=False)

    def test_upload_with_real_rasters(self):
        client = support.FakeClient()
        folder = self.dir / "scene"
        folder.mkdir()
        files = support.make_scene_files(folder)
        for band in support.BANDS:
            write_tif(folder / f"{band}.tif")
        gcs.upload_scene(client, support.GCS_ROOT, files, product_id=support.PRODUCT,
                         acquisition=support.ACQUISITION, geometry=None, source="earth-search",
                         workers=3, chunk_mib=1, attempts=2)
        found = gcs.stored_scene(client, support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")
        self.assertEqual(found["status"], "already_in_gcs")


if __name__ == "__main__":
    unittest.main()
