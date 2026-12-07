import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import support  # noqa: F401

try:
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "requiere rasterio, geopandas y shapely")
class RangeCheckTests(unittest.TestCase):
    def make_scene(self, folder):
        from s2gcs.scene_access import BAND_FILES
        transform = from_origin(500000, 100000, 20, 20)
        files = {}
        for number, band in enumerate(["SCL", *BAND_FILES.values()]):
            path = folder / f"{band}.tif"
            data = np.full((50, 50), 4 if band == "SCL" else 1000 * (number + 1), dtype="uint16")
            if band == "SCL":
                data[:, 25:] = 9
            with rasterio.open(path, "w", driver="GTiff", height=50, width=50, count=1, dtype="uint16",
                               crs="EPSG:32618", transform=transform) as dst:
                dst.write(data, 1)
            files[band] = dict(file=str(path), channel=1)
        calibration = {band: dict(scale=0.0001, offset=0.0) for band in BAND_FILES.values()}
        record = dict(product_id="P", acquisition="2026-01-05T15:00:00Z", calibration=calibration, bands=files)
        (folder / "scene_inputs.json").write_text(json.dumps(record))
        return folder / "scene_inputs.json"

    def polygons(self):
        from pyproj import Transformer
        to_ll = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)

        def ll(x0, y0, x1, y1):
            (a, b), (c, d) = to_ll.transform(x0, y0), to_ll.transform(x1, y1)
            return box(a, b, c, d)

        clear = ll(500100, 99800, 500300, 99600)     # en la mitad despejada
        cloud = ll(500600, 99800, 500800, 99600)     # en la mitad nubosa
        return gpd.GeoDataFrame({"fire": [1, 0]}, geometry=[clear, cloud], crs=4326)

    def test_scene_pixels_keeps_clear_pixels_in_reflectance_x100(self):
        from s2gcs import range_check
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = self.make_scene(folder)
            with patch.object(range_check, "fetch_scene", return_value=path):
                frame = range_check.scene_pixels(None, "gs://b/m.json", self.polygons(), folder, min_clear=0.3)
        self.assertTrue((frame["fire"] == 1).all())
        self.assertAlmostEqual(frame["blue"].iloc[0], 20.0, places=4)   # 2000 * 0.0001 * 100
        self.assertAlmostEqual(frame["swir2"].iloc[0], 70.0, places=4)

    def test_month_comes_from_the_period_of_the_table(self):
        from unittest.mock import MagicMock
        from s2gcs import range_check
        geo = json.dumps({"type": "Polygon", "coordinates": [[[-75, 1], [-75, 1.1], [-74.9, 1.1], [-75, 1]]]})
        csv = f'fire,period,.geo\n1,2025_02,"{geo.replace(chr(34), chr(34) * 2)}"\n'
        client = MagicMock()
        client.bucket.return_value.blob.return_value.download_as_bytes.return_value = csv.encode()
        polygons = range_check.load_polygons(client, "gs://bucket/path/table.csv")
        self.assertEqual(polygons.attrs["month"], "2025-02")
        with self.assertRaises(ValueError):
            range_check.scene_values(client, "gs://bucket/base", polygons, "work", month="2026-01")

    def test_cloudy_scene_is_dropped(self):
        from s2gcs import range_check
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = self.make_scene(folder)
            with patch.object(range_check, "fetch_scene", return_value=path):
                frame = range_check.scene_pixels(None, "gs://b/m.json", self.polygons(), folder, min_clear=0.9)
        self.assertIsNone(frame)


if __name__ == "__main__":
    unittest.main()
