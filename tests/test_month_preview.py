import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401

try:
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box
    HAVE = True
except ImportError:
    HAVE = False

CALIBRATION = {name: dict(scale=0.0001, offset=0.0) for name in ("swir2", "nir", "red")}


@unittest.skipUnless(HAVE, "requiere rasterio y shapely")
class MonthPreviewTests(unittest.TestCase):
    def write(self, path, value):
        # 4 x 4 grados de 0,01, EPSG:4326, así que la reproyección de la malla es la identidad
        data = np.full((40, 40), value, dtype="uint16")
        with rasterio.open(path, "w", driver="GTiff", height=40, width=40, count=1, dtype="uint16",
                           crs="EPSG:4326", transform=from_origin(-75, 2, 0.01, 0.01)) as dst:
            dst.write(data, 1)

    def test_read_on_grid_places_the_values(self):
        from s2gcs.month_preview import preview_grid, read_on_grid
        geometry = box(-75, 1.6, -74.6, 2)
        grid = preview_grid(geometry, pixel_m=1113.2)      # 0.01 degrees
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.tif"
            self.write(path, 1234)
            out = read_on_grid(path, grid, pixel_m=0.01)   # el archivo está en grados, sin diezmado
        self.assertEqual(out.shape, (grid[2], grid[1]))
        self.assertTrue((out == 1234).all())

    def test_fold_keeps_the_lowest_nbr_clear_pixel(self):
        from s2gcs.month_preview import fold_scene, new_state
        grid = (None, 2, 1)
        state = new_state(grid)
        # píxel 0: escena A quemada (nir bajo, swir2 alto), escena B verde; píxel 1: escena A nubosa
        a = dict(SCL=np.array([[4, 9]]), swir2=np.array([[3000, 3000]]), nir=np.array([[1500, 4000]]),
                 red=np.array([[500, 500]]))
        b = dict(SCL=np.array([[4, 4]]), swir2=np.array([[1000, 1000]]), nir=np.array([[4000, 4000]]),
                 red=np.array([[500, 500]]))
        fold_scene(state, a, CALIBRATION, 10)
        fold_scene(state, b, CALIBRATION, 20)
        self.assertEqual(state["doy"].tolist(), [[10, 20]])
        self.assertEqual(state["count"].tolist(), [[2, 1]])
        self.assertAlmostEqual(float(state["nir"][0, 0]), 15.0, places=3)


if __name__ == "__main__":
    unittest.main()
