import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401

try:
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    HAVE = True
except ImportError:
    HAVE = False

CALIBRATION = {band: dict(scale=0.0001, offset=0.0) for band in ("B02", "B03", "B04", "B08", "B11", "B12")}


@unittest.skipUnless(HAVE, "requiere rasterio y pandas")
class PairCheckTests(unittest.TestCase):
    def make_scene(self, folder):
        # malla en grados para que lon/lat se mapeen directo a píxeles
        transform = from_origin(-75, 2, 0.001, 0.001)
        for band in ("SCL", "B02", "B03", "B04", "B08", "B11", "B12"):
            data = np.full((100, 100), 4 if band == "SCL" else 3000, dtype="uint16")
            with rasterio.open(Path(folder) / f"{band}.tif", "w", driver="GTiff", height=100, width=100, count=1,
                               dtype="uint16", crs="EPSG:4326", transform=transform) as dst:
                dst.write(data, 1)

    def test_doy_to_day(self):
        from s2gcs.pair_check import doy_to_day
        self.assertEqual(doy_to_day(2025, 1), "2025-01-01")
        self.assertEqual(doy_to_day(2025, 44), "2025-02-13")

    def test_sample_scene_gives_reflectance_x100(self):
        from s2gcs.pair_check import sample_scene
        points = pd.DataFrame(dict(lon=[-74.95, -74.92], lat=[1.95, 1.93]))
        with tempfile.TemporaryDirectory() as tmp:
            self.make_scene(tmp)
            out = sample_scene(points, dict(product="P"), lambda s: tmp, lambda s: CALIBRATION)
        self.assertEqual(out["scl"].tolist(), [4, 4])
        self.assertAlmostEqual(float(out["nir"][0]), 30.0, places=4)

    def test_summary_shows_the_offset(self):
        from s2gcs.pair_check import pair_summary
        from s2gcs.scene_access import BAND_FILES as BANDS
        gee = np.linspace(2, 40, 200)
        data = {"scl": np.full(200, 4)}
        for name in BANDS:
            data[f"{name}_gee"] = gee
            data[f"{name}_scene"] = np.maximum(gee - 4, 0)
        summary = pair_summary(pd.DataFrame(data))
        self.assertTrue((summary["diff_median"] < -3).all())
        self.assertTrue((summary["scene_zero_pct"] > 0).all())


if __name__ == "__main__":
    unittest.main()
