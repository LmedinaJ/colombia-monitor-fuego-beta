import tempfile
import unittest
from pathlib import Path

import numpy as np

import support  # noqa: F401

try:
    import rasterio
    from rasterio.transform import Affine, from_origin
    HAVE = True
except ImportError:
    HAVE = False

from s2gcs.month_windows import (BANDS, MEDIANS, WINDOW_FEATURES, MonthWindows, _median, months_status,
                                 previous_months, previous_year_months)

# la malla de los mosaicos mensuales: EPSG:4326, 0,001 grados, de lon -75 / lat 2 hacia el sur y el este
GRID = from_origin(-75, 2, 0.001, 0.001) if HAVE else None
SIZE = 40


def write_month(folder, month, red, nir, swir1, swir2, doy):
    """Un mosaico mensual de prueba: cada banda es un valor constante (reflectancia %) y dayOfYear el dado."""
    paths = {}
    for band, value in zip(BANDS, (doy, red, nir, swir1, swir2)):
        path = Path(folder) / f"image_colombia_fire_sentinel2_minnbr_{band}_{month.replace('-', '_')}_cog.tif"
        data = np.full((SIZE, SIZE), value, dtype="uint8") if np.isscalar(value) else np.asarray(value, dtype="uint8")
        with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE, count=1, dtype="uint8", crs="EPSG:4326",
                           transform=GRID) as dst:
            dst.write(data, 1)
        paths[band] = str(path)
    return paths


def index_values(red, nir, swir1, swir2):
    r, n, s1, s2 = red / 100, nir / 100, swir1 / 100, swir2 / 100
    return (n - r) / (n + r), (n - s2) / (n + s2), 10 * s2 - 9.8 * s1 + 2


@unittest.skipUnless(HAVE, "rasterio no está instalado")
class MonthWindowsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.files = {}

    def tearDown(self):
        self.tmp.cleanup()

    def locate(self, month, band):
        return self.files.get(month, {}).get(band)

    def make(self, values):
        """values: {mes: (red, nir, swir1, swir2, doy)}; los meses que no estén no existen."""
        for month, spec in values.items():
            self.files[month] = write_month(self.dir, month, *spec)

    def strip(self, windows, rows=4, width=4):
        return windows.strip("t", Affine(0.001, 0, -74.99, 0, -0.001, 1.99), rows, width, "EPSG:4326")

    def test_previous_months_cross_the_year(self):
        self.assertEqual(previous_months("2026-12")[0], "2025-12")
        self.assertEqual(previous_months("2026-12")[-1], "2026-11")
        self.assertEqual(previous_months("2025-02")[:2], ["2024-02", "2024-03"])
        self.assertEqual(len(previous_months("2025-02")), 12)

    def test_the_previous_calendar_year_is_january_to_december_whatever_the_month(self):
        for month in ("2026-01", "2026-07", "2026-12"):
            self.assertEqual(previous_year_months(month), [f"2025-{n:02d}" for n in range(1, 13)])

    def test_min_nbr_and_median_ndvi_of_the_previous_year(self):
        spec = {f"2024-{n:02d}": (5, 20 + 3 * n, 15, 10 + n, 100) for n in range(1, 13)}      # año calendario anterior a 2025
        spec.update({m: (5, 20, 15, 10, 100) for m in previous_months("2025-06")})
        self.make(spec)
        values = self.strip(MonthWindows(self.locate, "2025-06"))
        year = [spec[f"2024-{n:02d}"] for n in range(1, 13)]           # los meses de 2024 que también son de los 12 anteriores valen lo último
        nbr = [index_values(*spec_[:4])[1] for spec_ in year]
        ndvi = [index_values(*spec_[:4])[0] for spec_ in year]
        self.assertAlmostEqual(float(values["NBR_min_anterior"][0, 0]), min(nbr), places=5)
        self.assertAlmostEqual(float(values["NDVI_mediana_anterior"][0, 0]), float(np.median(ndvi)), places=5)
        only = MonthWindows(self.locate, "2025-06", features=("NBR_12m_pre",))
        self.assertEqual(set(self.strip(only)), {"NBR_12m_pre"})                              # no lee lo que no se pide

    def test_a_cache_without_the_year_variables_is_recomputed(self):
        spec = {m: (5, 20, 15, 10, 100) for m in previous_months("2025-06") + previous_year_months("2025-06")}
        self.make(spec)
        cache = self.dir / "cache"
        self.strip(MonthWindows(self.locate, "2025-06", cache_dir=cache, features=("NBR_12m_pre",)))
        full = MonthWindows(self.locate, "2025-06", cache_dir=cache)
        self.assertIn("NBR_min_anterior", self.strip(full))

    def test_median_of_12_and_of_the_last_3_months(self):
        months = previous_months("2025-06")
        # NIR crece mes a mes: la mediana de 12 es la de los dos del medio y la de 3 es la del mes del medio de los tres últimos
        self.make({m: (5, 20 + 2 * k, 15, 10, 100) for k, m in enumerate(months)})
        values = self.strip(MonthWindows(self.locate, "2025-06"))
        nir12 = np.median([(20 + 2 * k) for k in range(12)])
        nir3 = np.median([(20 + 2 * k) for k in range(9, 12)])
        ndvi12 = np.median([index_values(5, 20 + 2 * k, 15, 10)[0] for k in range(12)])
        nbr3 = np.median([index_values(5, 20 + 2 * k, 15, 10)[1] for k in range(9, 12)])
        self.assertAlmostEqual(float(values["NDVI_12m_pre"][0, 0]), ndvi12, places=5)
        self.assertAlmostEqual(float(values["NBR_3m_pre"][0, 0]), nbr3, places=5)
        self.assertEqual(set(values), set(WINDOW_FEATURES))
        self.assertGreater(nir12, 0)
        self.assertGreater(nir3, nir12)

    def test_months_without_data_are_ignored_and_all_missing_is_nan(self):
        months = previous_months("2025-06")
        spec = {m: (5, 20, 15, 10, 100) for m in months}
        spec[months[3]] = (5, 90, 15, 10, 0)        # dayOfYear 0: ese mes no tiene dato en el píxel, no cuenta
        self.make(spec)
        values = self.strip(MonthWindows(self.locate, "2025-06"))
        self.assertAlmostEqual(float(values["NBR_12m_pre"][0, 0]), index_values(5, 20, 15, 10)[1], places=5)
        for month in months:
            self.make({month: (5, 20, 15, 10, 0)})
        values = self.strip(MonthWindows(self.locate, "2025-06"))
        self.assertTrue(np.isnan(values["NDVI_12m_pre"]).all())

    def test_a_missing_month_is_reported_and_counts_as_no_data(self):
        months = previous_months("2025-06")
        self.make({m: (5, 20, 15, 10, 100) for m in months[:-1]})          # falta el mes más reciente
        windows = MonthWindows(self.locate, "2025-06", features=("NDVI_12m_pre", "NBR_3m_pre"))
        values = self.strip(windows)
        self.assertEqual(windows.missing, {months[-1]})
        self.assertFalse(np.isnan(values["NDVI_12m_pre"]).any())            # con los otros 11 hay mediana
        self.assertAlmostEqual(float(values["NBR_3m_pre"][0, 0]), float(index_values(5, 20, 15, 10)[1]), places=5)
        status = months_status(self.locate, "2025-06")
        self.assertEqual(status[-1]["estado"], "falta")
        self.assertEqual(status[0]["estado"], "completo")

    def test_pixels_follow_the_grid_and_outside_the_mosaic_is_nan(self):
        months = previous_months("2025-06")
        nir = np.full((SIZE, SIZE), 20, dtype="uint8")
        nir[0, 0] = 50                       # el píxel de la esquina noroeste
        self.make({m: (5, nir, 15, 10, 100) for m in months})
        windows = MonthWindows(self.locate, "2025-06")
        values = windows.strip("g", Affine(0.001, 0, -75.0, 0, -0.001, 2.0), 2, 2, "EPSG:4326")
        self.assertAlmostEqual(float(values["NDVI_12m_pre"][0, 0]), index_values(5, 50, 15, 10)[0], places=5)
        self.assertAlmostEqual(float(values["NDVI_12m_pre"][1, 1]), index_values(5, 20, 15, 10)[0], places=5)
        outside = windows.strip("o", Affine(0.001, 0, -80.0, 0, -0.001, 2.0), 2, 2, "EPSG:4326")
        self.assertTrue(np.isnan(outside["NDVI_12m_pre"]).all())

    def test_each_file_is_opened_once_per_strip_whatever_the_number_of_chunks(self):
        months = previous_months("2025-06")
        self.make({m: (5, 20, 15, 10, 100) for m in months})
        windows = MonthWindows(self.locate, "2025-06", chunk_rows=1, features=("NBR_12m_pre", "NBR_3m_pre"))
        values = self.strip(windows, rows=4)
        self.assertEqual(windows.opens, 12 * len(BANDS))          # 4 bloques de filas, pero un solo open por archivo
        self.assertGreater(windows.reads, windows.opens)
        self.assertFalse(np.isnan(values["NBR_12m_pre"]).any())
        self.assertGreater(windows.seconds, 0)

    def test_the_cache_avoids_reading_the_files_again(self):
        months = previous_months("2025-06")
        self.make({m: (5, 20, 15, 10, 100) for m in months})
        windows = MonthWindows(self.locate, "2025-06", cache_dir=self.dir / "cache")
        first = self.strip(windows)
        reads = windows.reads
        self.assertGreater(reads, 0)
        again = self.strip(windows)
        self.assertEqual(windows.reads, reads)
        for name in WINDOW_FEATURES:
            self.assertTrue(np.array_equal(first[name], again[name], equal_nan=True))


class MedianTests(unittest.TestCase):
    def test_even_count_conventions_and_missing_months(self):
        stack = np.full((4, 3), np.nan, dtype="float32")
        stack[:, 0] = [1, 2, 3, 4]                  # cuatro meses con dato
        stack[:3, 1] = [10, 20, 30]                 # tres meses con dato
        self.assertEqual(MEDIANS, ("estandar", "inferior", "superior"))
        self.assertEqual(_median(stack, "estandar")[0], 2.5)
        self.assertEqual(_median(stack, "inferior")[0], 2)
        self.assertEqual(_median(stack, "superior")[0], 3)
        for convention in MEDIANS:                  # con una cantidad impar las tres formas dan la del medio
            self.assertEqual(float(_median(stack, convention)[1]), 20.0)
            self.assertTrue(np.isnan(_median(stack, convention)[2]))
        with self.assertRaises(ValueError):
            _median(stack, "otra")


if __name__ == "__main__":
    unittest.main()
