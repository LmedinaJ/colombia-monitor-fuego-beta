import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401

try:
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box as make_box
    HAVE = True
except ImportError:
    HAVE = False

CALIBRATION = {band: dict(scale=0.0001, offset=0.0) for band in ("B02", "B03", "B04", "B08", "B12")}


@unittest.skipUnless(HAVE, "requiere rasterio, geopandas y shapely")
class CropTests(unittest.TestCase):
    def make_scene(self, folder, cloud_left=False):
        transform = from_origin(500000, 100000, 10, 10)
        for band in ("SCL", "B02", "B03", "B04", "B08", "B12"):
            data = np.full((200, 200), 4 if band == "SCL" else 2000, dtype="uint16")
            if band == "SCL" and cloud_left:
                data[:, :100] = 9
            with rasterio.open(Path(folder) / f"{band}.tif", "w", driver="GTiff", height=200, width=200, count=1,
                               dtype="uint16", crs="EPSG:32618", transform=transform) as dst:
                dst.write(data, 1)

    def polygon(self):
        from pyproj import Transformer
        to_ll = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
        (x0, y0), (x1, y1) = to_ll.transform(500300, 99700), to_ll.transform(500340, 99660)
        return make_box(x0, y1, x1, y0)

    def test_crop_box_is_bigger_than_the_polygon(self):
        from s2gcs.crops import crop_box
        left, bottom, right, top = crop_box((0, 0, 40, 40), context=4, min_side_m=100)
        self.assertEqual((right - left, top - bottom), (160, 160))
        self.assertEqual(crop_box((0, 0, 10, 10), context=4, min_side_m=400)[2] - crop_box((0, 0, 10, 10))[0], 400)

    def test_loads_the_crop_of_the_clear_scene(self):
        from s2gcs import crops
        with tempfile.TemporaryDirectory() as tmp:
            clear, cloudy = Path(tmp) / "clear", Path(tmp) / "cloudy"
            clear.mkdir()
            cloudy.mkdir()
            self.make_scene(clear)
            self.make_scene(cloudy, cloud_left=True)
            folders = {"A": clear, "B": cloudy}
            candidates = [dict(product="B", day="2025-02-01"), dict(product="A", day="2025-02-06")]
            base_of = lambda scene: str(folders[scene["product"]])
            scored = crops.score_scenes(candidates, self.polygon(), base_of, context=4, min_side_m=400)
            _, scene, box, crop_clear, polygon_clear, local = max(scored, key=lambda entry: entry[0])
            self.assertEqual(scene["product"], "A")
            self.assertEqual(polygon_clear, 1.0)
            bands, outline = crops.load_crop(scene, box, local, base_of, lambda s: CALIBRATION)
        self.assertEqual(bands["nir"].shape, (40, 40))
        self.assertAlmostEqual(float(bands["nir"][0, 0]), 20.0, places=4)
        self.assertEqual(len(outline), 1)

    def test_score_scenes_returns_every_covering_scene(self):
        from s2gcs import crops
        with tempfile.TemporaryDirectory() as tmp:
            clear, cloudy = Path(tmp) / "clear", Path(tmp) / "cloudy"
            clear.mkdir()
            cloudy.mkdir()
            self.make_scene(clear)
            self.make_scene(cloudy, cloud_left=True)
            folders = {"A": clear, "B": cloudy}
            candidates = [dict(product="B", day="2025-02-01"), dict(product="A", day="2025-02-06")]
            scored = crops.score_scenes(candidates, self.polygon(), lambda s: str(folders[s["product"]]),
                                        context=4, min_side_m=400)
        self.assertEqual(len(scored), 2)
        self.assertGreater(scored[1][0], scored[0][0])

    def test_plot_series_one_row_per_polygon(self):
        import matplotlib
        matplotlib.use("Agg")
        from s2gcs.crops import plot_series
        bands = {name: np.full((10, 10), 10.0) for name in ("blue", "green", "red", "nir", "swir2")}
        image = lambda day: dict(tile="T", day=day, clear_crop=1.0, clear_polygon=0.9, bands=bands,
                                 outline=[np.array([[2, 2], [6, 2], [6, 6], [2, 2]])])
        series = [dict(polygon=n, fire=n % 2, candidates=3, seen=2,
                       images=[image("2025-02-01"), image("2025-02-06")] if n else []) for n in range(7)]
        # los polígonos de fuego 1, 3, 5 tienen dos escenas cada uno: una línea cada uno, dos líneas por página
        self.assertEqual(len(plot_series(series, fire=1, per_row=4, lines=2)), 2)
        # cinco escenas en una línea de dos se reparten en tres líneas
        wide = [dict(polygon=1, fire=1, candidates=5, seen=5, images=[image(f"2025-02-0{d}") for d in range(1, 6)])]
        self.assertEqual(len(plot_series(wide, per_row=2, lines=2)), 2)


if __name__ == "__main__":
    unittest.main()
