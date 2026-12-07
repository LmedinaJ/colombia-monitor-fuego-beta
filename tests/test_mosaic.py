import contextlib
import dataclasses
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support
import mosaic as mosaic_cli
from s2gcs import gcs
from s2gcs.config import ConfigError, MosaicConfig, load_settings, validate
from s2gcs.download import SceneFiles
from s2gcs.mosaic.bands import DEFAULT_BANDS, out_bands
from test_masks import HAS_RASTERIO, make_scene

CONFIG = support.ROOT / "config" / "config.toml"
NODATA = -32768
NIR = DEFAULT_BANDS.index("nir")


def source(folder, acquisition, nir, swir2, scl=None, product="S2X_TEST_T18NYG"):
    """Una escena sintética donde cada banda de 10 m vale 1500 y NIR/SWIR2 tienen el DN dado."""
    from s2gcs.mosaic.compose import SceneSource
    values = {"B08": nir, "B12": swir2}
    scene = make_scene(folder, value_of=lambda band, number: values.get(band, 1500), scl_values=scl)
    return SceneSource(scene.files, scene.calibration, product, acquisition)


def pixel_at(window, x, y):
    """Fila y columna dentro de la ventana de un punto UTM 18N."""
    from rasterio.warp import transform
    from s2gcs.mosaic.grid import ORIGIN_LAT, ORIGIN_LON, PIXEL
    (lon,), (lat,) = transform("EPSG:32618", "EPSG:4326", [x], [y])
    return int((ORIGIN_LAT - lat) / PIXEL) - window.row, int((lon - ORIGIN_LON) / PIXEL) - window.col


class GridTests(unittest.TestCase):
    def test_tile_number(self):
        from s2gcs.mosaic.grid import tile_number
        self.assertEqual(tile_number("17NRG"), "17141807")
        self.assertEqual(tile_number("19NEC"), "19140503")
        with self.assertRaises(ValueError):
            tile_number("17IRG")

    @unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
    def test_window_covers_the_bounds_and_stays_on_the_grid(self):
        from s2gcs.mosaic.grid import PIXEL, window_for_bounds
        bounds = (-75.0123, 5.0456, -74.9, 5.1)
        window = window_for_bounds(bounds)
        west, south, east, north = window.bounds
        self.assertLessEqual(west, bounds[0])
        self.assertLessEqual(south, bounds[1])
        self.assertGreaterEqual(east, bounds[2])
        self.assertGreaterEqual(north, bounds[3])
        self.assertLess(bounds[0] - west, PIXEL * 1.001)
        self.assertLess(north - bounds[3], PIXEL * 1.001)
        self.assertAlmostEqual((window.transform.c + 82.0) / PIXEL, round((window.transform.c + 82.0) / PIXEL), 6)

    @unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
    def test_sub_windows_share_the_grid(self):
        from s2gcs.mosaic.grid import GridWindow
        parent = GridWindow(1000, 2000, 300, 400)
        child = parent.sub(100, 50, 20, 30)
        self.assertEqual((child.row, child.col), (1100, 2050))
        self.assertAlmostEqual(child.transform.c, parent.transform.c + 50 * parent.transform.a, 12)
        self.assertAlmostEqual(child.transform.f, parent.transform.f + 100 * parent.transform.e, 12)

    def test_blocks_cover_once(self):
        from s2gcs.mosaic.grid import GridWindow, blocks
        window = GridWindow(10, 20, 1300, 2100)
        seen = np.zeros((1300, 2100), dtype=int)
        for block in blocks(window, 1024):
            seen[block.row - 10:block.row - 10 + block.height, block.col - 20:block.col - 20 + block.width] += 1
        self.assertTrue((seen == 1).all())


def id_scene(folder, *, side=600, crs="EPSG:32619", origin=(699960, 600000), unique=True):
    """Una escena cuyas bandas guardan la posición de cada píxel, para poder leer de vuelta qué píxel de origen tomó un warp.
    unique: la banda de 10 m guarda fila * lado + col + 1 (lado x lado píxeles), la de 20 m el id de su propio píxel
    en una malla de la mitad de tamaño. No unique: la banda de 10 m repite el id de su padre de 20 m en 2 x 2 píxeles."""
    import rasterio
    from rasterio.transform import from_origin
    from s2gcs.mosaic.compose import SceneSource
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    half = side // 2
    parents = (np.arange(half * half, dtype="uint32") + 1).reshape(half, half)
    if unique:
        rows, cols = np.mgrid[0:side, 0:side]
        fine = (rows * side + cols + 1).astype("uint32")
    else:
        fine = np.repeat(np.repeat(parents, 2, axis=0), 2, axis=1)
    layers = {"B02": (fine, 10), "B05": (parents, 20), "SCL": (np.full((half, half), 4, dtype="uint8"), 20)}
    files = {}
    for name, (data, res) in layers.items():
        path = folder / f"{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1,
                           dtype=data.dtype, crs=crs, nodata=0, tiled=True, blockxsize=256, blockysize=256,
                           compress="deflate", transform=from_origin(origin[0], origin[1], res, res)) as dst:
            dst.write(data, 1)
        files[name] = str(path)
    return SceneSource(files, {}, "S2X_T19NEC", "2026-01-04T15:00:00Z")


class BandsTests(unittest.TestCase):
    def test_presets_order_and_repeats(self):
        from s2gcs.mosaic.bands import BAND_FILES, resolve_bands
        self.assertEqual(resolve_bands(["all"]), tuple(BAND_FILES))
        self.assertEqual(resolve_bands("all"), tuple(BAND_FILES))
        self.assertEqual(resolve_bands(["swir2", "red", "red", "blue"]), ("blue", "red", "swir2"))
        self.assertEqual(resolve_bands(["core", "rededge1"]),
                         ("blue", "green", "red", "rededge1", "nir", "swir1", "swir2"))
        self.assertEqual(resolve_bands(["red", "dayOfYear"]), ("red",))

    def test_unknown_and_60_m_bands_are_refused(self):
        from s2gcs.mosaic.bands import resolve_bands
        for names in (["coastal"], ["B02"], ["nir09"], [], ["red", "bogus"]):
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    resolve_bands(names)

    def test_files_to_fetch_and_to_write(self):
        from s2gcs.mosaic.bands import fetch_bands
        self.assertEqual(fetch_bands(("red",)), ("B04", "B08", "B12", "SCL"))   # NIR y SWIR2 alimentan el puntaje
        self.assertEqual(fetch_bands(DEFAULT_BANDS),
                         ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL"))
        self.assertNotIn("B01", fetch_bands(DEFAULT_BANDS))
        self.assertNotIn("B09", fetch_bands(DEFAULT_BANDS))
        self.assertEqual(out_bands(("red",)), ("red", "dayOfYear"))

    def test_every_band_has_a_native_resolution(self):
        from s2gcs.mosaic.bands import BAND_FILES, NATIVE_RESOLUTION
        self.assertEqual(set(NATIVE_RESOLUTION), set(BAND_FILES))
        self.assertEqual({band for band, res in NATIVE_RESOLUTION.items() if res == 10},
                         {"blue", "green", "red", "nir"})


class TimingTests(unittest.TestCase):
    def test_format_orders_steps_by_time_and_shows_shares(self):
        from s2gcs.mosaic.timing import format_timings
        text = format_timings(dict(seconds={"write": 10.0, "warp_20m": 60.0, "warp_10m": 30.0},
                                   counts={"scene_windows": 12, "scenes_skipped": 3}), 50)
        self.assertLess(text.index("warp_20m"), text.index("warp_10m"))
        self.assertLess(text.index("warp_10m"), text.index("write"))
        self.assertIn("warp_20m 60 s (60%)", text)
        self.assertIn("suma de hilos 100 s, reloj 50 s", text)

    def test_timings_accumulate_across_threads_and_reset(self):
        from concurrent.futures import ThreadPoolExecutor
        from s2gcs.mosaic.timing import Timings
        timings = Timings()
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: (timings.count("n"), timings.add("step", 0.5)), range(8)))
        self.assertEqual(timings.snapshot(), dict(seconds={"step": 4.0}, counts={"n": 8}))
        timings.reset()
        self.assertEqual(timings.snapshot(), dict(seconds={}, counts={}))


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        mosaic = validate(load_settings(CONFIG)).mosaic
        self.assertEqual((mosaic.method, mosaic.mask_classes, mosaic.window), ("minnbr", [8, 9], 1024))
        self.assertEqual(mosaic.bands, list(DEFAULT_BANDS))
        self.assertEqual(mosaic.warp, "gdal")
        self.assertNotIn("SINGLE_MOSAICS", mosaic.output_root)

    def test_invalid_values(self):
        settings = load_settings(CONFIG)
        for change in (dict(method="max"), dict(mask_classes=[0]), dict(mask_classes=[12]), dict(window=1000),
                       dict(workers=65), dict(compression="jpeg"), dict(country="Colombia"),
                       dict(output_root="bucket/path"), dict(download_workers=17), dict(bands=["B01"]),
                       dict(bands=[]), dict(bands="all"), dict(bands=["red", "coastal"]), dict(warp="fast")):
            with self.subTest(change=change):
                with self.assertRaises(ConfigError):
                    validate(dataclasses.replace(settings, mosaic=dataclasses.replace(settings.mosaic, **change)))


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class ComposeTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_nbr_score(self):
        from s2gcs.mosaic.compose import nbr_score
        nir = np.array([[0.75, 0.25, 0.0]], dtype="float32")
        swir2 = np.array([[0.25, 0.75, 0.0]], dtype="float32")
        score, usable = nbr_score(nir, swir2)
        self.assertEqual(score[0].tolist()[:2], [500, 1500])
        self.assertEqual(usable[0].tolist(), [True, True, False])

    def test_minnbr_keeps_the_most_burned_observation(self):
        from s2gcs.mosaic.compose import compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        healthy = source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000)
        burned = source(self.dir / "b", "2026-01-10T15:00:00Z", nir=1000, swir2=3000)
        window = tile_window([healthy, burned])
        out = compose_minnbr([healthy, burned], window, [8, 9])
        self.assertEqual(out.dtype, np.int16)
        row, col = pixel_at(window, 500600, 599400)
        self.assertEqual(out[:, row, col].tolist(), [1500, 1500, 1500, 1500, 1500, 1500, 1000, 1500, 1500, 3000, 10])
        # el orden de las escenas no importa
        again = compose_minnbr([burned, healthy], window, [8, 9])
        self.assertTrue((again == out).all())

    def test_band_selection_writes_only_the_chosen_bands(self):
        from s2gcs.mosaic.compose import compose_median, compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        healthy = source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000)
        burned = source(self.dir / "b", "2026-01-10T15:00:00Z", nir=1000, swir2=3000)
        window = tile_window([healthy, burned])
        chosen = ("red", "swir1")
        full = compose_minnbr([healthy, burned], window, [8, 9])
        for composer in (compose_minnbr, compose_median):
            out = composer([healthy, burned], window, [8, 9], chosen)
            self.assertEqual(out.shape[0], 3)
            reference = full if composer is compose_minnbr else composer([healthy, burned], window, [8, 9])
            for index, band in enumerate(chosen):
                self.assertTrue((out[index] == reference[DEFAULT_BANDS.index(band)]).all())
            self.assertTrue((out[-1] == reference[-1]).all())
        # NIR y SWIR2 no se escriben pero igual eligen la escena quemada
        row, col = pixel_at(window, 500600, 599400)
        self.assertEqual(compose_minnbr([healthy, burned], window, [8, 9], chosen)[:, row, col].tolist(),
                         [1500, 1500, 10])

    def test_20_m_bands_are_taken_to_10_m_without_shifting_with_either_backend(self):
        """El mismo contenido de terreno guardado a 10 m y a 20 m debe caer idéntico en la malla de 10 m: un desplazamiento
        de medio píxel, un desenfoque o un valor inventado se verían como una diferencia."""
        from s2gcs.mosaic.tile import tile_window
        scene = id_scene(self.dir / "ids", side=400, unique=False)
        window = tile_window([scene])
        for backend, allowed in (("gdal", 1e-3), ("index", 1e-5)):
            with self.subTest(backend=backend):
                fine, coarse = (scene._warp(name, window, backend, {}) for name in ("B02", "B05"))
                inside = (fine != 0) | (coarse != 0)
                self.assertGreater(int(inside.sum()), 100_000)
                self.assertLessEqual(int(((fine != coarse) & inside).sum()) / int(inside.sum()), allowed)

    def test_index_backend_takes_the_exact_source_pixel(self):
        """warp_index debe tomar el píxel de origen que contiene el centro de cada píxel de salida. El vecino más cercano de GDAL
        usa una transformación aproximada cuyo error tiene un solo signo, así que puede tomar el vecino de ese píxel en una
        pequeña proporción de píxeles, nunca a más de un píxel de distancia."""
        from rasterio.transform import Affine
        from rasterio.warp import transform
        from s2gcs.mosaic.tile import tile_window
        side = 600
        scene = id_scene(self.dir / "ids", side=side)
        window = tile_window([scene])
        got = scene.warp_index("B02", window, {})
        cell = window.transform
        rng = np.random.default_rng(3)
        rows, cols = rng.integers(0, window.height, 4000), rng.integers(0, window.width, 4000)
        lon, lat = cell.c + (cols + 0.5) * cell.a, cell.f + (rows + 0.5) * cell.e
        x, y = transform("EPSG:4326", "EPSG:32619", lon.tolist(), lat.tolist())       # el propio de GDAL, independiente de pyproj
        src_col, src_row = ~Affine(10, 0, 699960, 0, -10, 600000) * (np.array(x), np.array(y))
        inside = (src_row >= 0) & (src_row < side) & (src_col >= 0) & (src_col < side)
        expected = np.floor(src_row[inside]).astype(int) * side + np.floor(src_col[inside]).astype(int) + 1
        self.assertGreater(int(inside.sum()), 1000)
        self.assertGreaterEqual(float((got[rows[inside], cols[inside]] == expected).mean()), 0.9995)
        self.assertTrue((got[rows[~inside], cols[~inside]] == 0).all())
        # y GDAL difiere de él en a lo sumo un píxel de origen, en una pequeña proporción de los píxeles
        gdal = scene.warp("B02", window)
        both = (gdal != 0) & (got != 0)
        gdal_row, gdal_col = (gdal[both].astype(np.int64) - 1) // side, (gdal[both].astype(np.int64) - 1) % side
        row, col = (got[both].astype(np.int64) - 1) // side, (got[both].astype(np.int64) - 1) % side
        self.assertLessEqual(int(np.abs(gdal_row - row).max()), 1)
        self.assertLessEqual(int(np.abs(gdal_col - col).max()), 1)
        self.assertLess(float(((gdal_row != row) | (gdal_col != col)).mean()), 0.04)

    def test_the_lattice_interpolation_matches_the_exact_projection(self):
        """La proyección se evalúa cada 32 píxeles y se interpola: las coordenadas de origen deben quedar a pocos
        milímetros de evaluar cada píxel, también para tamaños que no son múltiplo del paso de la retícula."""
        from s2gcs.mosaic.grid import GridWindow
        from s2gcs.mosaic.warp import source_coordinates
        grid = (700000.0, 600000.0)
        for crs, window in (("EPSG:32619", GridWindow(5000, 6000, 1024, 1024)),
                            ("EPSG:32618", GridWindow(4000, 7000, 100, 37)),
                            ("EPSG:32619", GridWindow(5000, 6000, 1, 40)),
                            ("EPSG:32619", GridWindow(5000, 6000, 33, 1))):
            with self.subTest(crs=crs, size=(window.height, window.width)):
                affine = (10.0, 0.0, grid[0] - 50000, 0.0, -10.0, grid[1] + 50000)
                fast = source_coordinates(window, crs, affine)
                exact = source_coordinates(window, crs, affine, step=1)
                self.assertEqual(fast[0].shape, (window.height, window.width))
                for approx, truth in zip(fast, exact):
                    self.assertLess(float(np.abs(approx - truth).max()), 0.002)     # píxeles de origen de 10 m = 2 cm

    def test_index_backend_works_without_pyproj(self):
        from s2gcs.mosaic.tile import tile_window
        scene = id_scene(self.dir / "ids", side=400)
        window = tile_window([scene])
        with_pyproj = scene.warp_index("B02", window, {})
        with patch.dict(sys.modules, {"pyproj": None}):
            without = scene.warp_index("B02", window, {})
        self.assertLess(float((with_pyproj != without).mean()), 1e-4)

    def test_the_mapping_is_computed_once_per_source_grid_and_window(self):
        from s2gcs.mosaic import compose
        from s2gcs.mosaic.compose import compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        scenes = [source(self.dir / name, f"2026-01-{day}T15:00:00Z", nir=nir, swir2=1000)
                  for name, day, nir in (("a", "04", 4000), ("b", "10", 3000), ("c", "20", 2000))]
        window = tile_window(scenes)
        calls = []
        real = compose.source_mapping
        with patch.object(compose, "source_mapping", side_effect=lambda *a: calls.append(a) or real(*a)):
            compose_minnbr(scenes, window, [8, 9], warp="index")
        # tres escenas, once archivos cada una, pero solo la malla de 10 m y la de 20 m del tile
        self.assertEqual(len(calls), 2)

    def test_a_scene_window_with_nothing_usable_reads_no_band(self):
        from s2gcs.mosaic.compose import SceneSource, compose_median, compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        cloud = np.full((60, 60), 9, dtype="uint8")
        scenes = [source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000, product="S2X_CLEAR"),
                  source(self.dir / "b", "2026-01-10T15:00:00Z", nir=1000, swir2=3000, scl=cloud, product="S2X_CLOUDY")]
        window = tile_window(scenes)
        for composer in (compose_minnbr, compose_median):
            for backend, method in (("gdal", "warp"), ("index", "warp_index")):
                with self.subTest(composer=composer.__name__, backend=backend):
                    seen = []
                    real = getattr(SceneSource, method)

                    def spy(self_, band, *args, real=real, seen=seen):
                        seen.append((self_.product_id, band))
                        return real(self_, band, *args)

                    with patch.object(SceneSource, method, spy):
                        out = composer(scenes, window, [8, 9], warp=backend)
                    cloudy = [band for product, band in seen if product == scenes[1].product_id]
                    self.assertEqual(cloudy, ["SCL"])             # solo se leyó la máscara de la escena nubosa
                    self.assertEqual(len({band for product, band in seen if product == scenes[0].product_id}), 11)
                    self.assertEqual(int(out[-1][pixel_at(window, 500600, 599400)]), 4)   # gana la escena despejada

    def test_calibration_offset_and_clipping_are_applied_to_the_written_pixels(self):
        from s2gcs.mosaic.compose import compose_median, compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        scene = source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000)
        scene.calibration = {band: {"scale": 0.0001, "offset": -0.15} for band in scene.calibration}
        window = tile_window([scene])
        for composer in (compose_minnbr, compose_median):
            with self.subTest(composer=composer.__name__):
                out = composer([scene], window, [8, 9])
                row, col = pixel_at(window, 500600, 599400)
                blue, nir = DEFAULT_BANDS.index("blue"), DEFAULT_BANDS.index("nir")
                self.assertEqual(int(out[blue][row, col]), 0)                  # 1500 - 1500 = 0 (y nunca menos)
                self.assertEqual(int(out[nir][row, col]), 2500)                # 4000 - 1500

    def test_the_mask_classes_decide_what_is_left_out(self):
        from s2gcs.mosaic.compose import compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        scl = np.full((60, 60), 4, dtype="uint8")
        scl[:30] = 9      # la mitad norte es nube en la escena quemada
        scl[40:, :] = 10  # cirro en el sur
        healthy = source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000)
        burned = source(self.dir / "b", "2026-01-10T15:00:00Z", nir=1000, swir2=3000, scl=scl)
        window = tile_window([healthy, burned])
        north, south, middle = (pixel_at(window, 500600, 599800), pixel_at(window, 500600, 598900),
                                pixel_at(window, 500600, 599300))
        out = compose_minnbr([healthy, burned], window, [8, 9])
        self.assertEqual(out[-1][north], 4)      # nube: vuelve a la escena sana
        self.assertEqual(out[NIR][north], 4000)
        self.assertEqual(out[-1][middle], 10)
        self.assertEqual(out[-1][south], 10)     # el cirro queda con las clases por defecto
        out = compose_minnbr([healthy, burned], window, [8, 9, 10])
        self.assertEqual(out[-1][south], 4)
        out = compose_minnbr([healthy, burned], window, [])
        self.assertEqual(out[-1][north], 10)

    def test_nodata_outside_the_scenes_and_in_the_source(self):
        from s2gcs.mosaic.compose import compose_minnbr
        from s2gcs.mosaic.tile import tile_window
        scene = make_scene(self.dir / "a", nodata_box=(0, 60, 0, 60))
        from s2gcs.mosaic.compose import SceneSource
        item = SceneSource(scene.files, scene.calibration, "S2X_T18NYG", "2026-01-04T15:00:00Z")
        window = tile_window([item])
        out = compose_minnbr([item], window, [8, 9])
        self.assertTrue((out[:, 0, 0] == NODATA).all())      # esquina de la caja delimitadora
        self.assertTrue((out[:, *pixel_at(window, 500200, 599800)] == NODATA).all())  # cero en el origen
        self.assertEqual(out[-1][pixel_at(window, 500900, 599100)], 4)

    def test_median(self):
        from s2gcs.mosaic.compose import compose_median
        from s2gcs.mosaic.tile import tile_window
        scenes = [source(self.dir / name, f"2026-01-{day}T15:00:00Z", nir=nir, swir2=500)
                  for name, day, nir in (("a", "04", 1000), ("b", "10", 2000), ("c", "20", 5000))]
        window = tile_window(scenes)
        out = compose_median(scenes, window, [8, 9])
        centre = pixel_at(window, 500600, 599400)
        self.assertEqual((int(out[NIR][centre]), int(out[-1][centre])), (2000, 10))
        self.assertEqual(int(out[0][centre]), 1500)

    def test_a_scene_outside_the_window_is_not_read(self):
        from s2gcs.mosaic.compose import SceneSource, compose_minnbr
        from s2gcs.mosaic.grid import GridWindow
        scene = source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000)
        far = GridWindow(0, 0, 64, 64)
        with patch.object(SceneSource, "warp", side_effect=AssertionError("read")):
            out = compose_minnbr([scene], far, [8, 9])
        self.assertTrue((out == NODATA).all())


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class TileFilesTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.scenes = [source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000),
                       source(self.dir / "b", "2026-01-10T15:00:00Z", nir=1000, swir2=3000)]

    def compose(self, **overrides):
        from s2gcs.mosaic.tile import compose_tile
        options = dict(tile="18NYG", month="2026-01", method="minnbr", mask_classes=[8, 9], window=512,
                       workers=2, log=lambda *a: None)
        options.update(overrides)
        return compose_tile(self.scenes, self.dir / "chunks", **options)

    def test_files_names_and_metadata(self):
        import rasterio
        info = self.compose()
        self.assertEqual(sorted(info["files"]), sorted(out_bands(DEFAULT_BANDS)))
        for band, path in info["files"].items():
            name = Path(path).name
            expected = f"image_colombia_fire_sentinel2_minnbr_{band}_2026_01"
            # el patrón que usa la etapa M2 para encontrar los fragmentos de una banda
            self.assertTrue(re.fullmatch(re.escape(expected) + r"(?:[_-]+(?:\d+(?:[-_]\d+)*)?)?\.tif", name), name)
            with rasterio.open(path) as src:
                self.assertEqual((src.crs.to_string(), src.dtypes[0], src.nodata, src.profile["compress"]),
                                 ("EPSG:4326", "int16", NODATA, "deflate"))
                self.assertTrue(src.profile["tiled"])
                self.assertEqual((src.scales, src.offsets), ((1.0 if band == "dayOfYear" else 0.0001,), (0.0,)))
                self.assertEqual(src.tags()["mask_classes"], "[8, 9]")
        self.assertEqual(list((self.dir / "chunks").glob("*.partial")), [])
        self.assertGreater(info["valid_pct"], 30)

    def test_the_index_warp_writes_the_same_files(self):
        import rasterio
        gdal_info = self.compose()
        index_info = self.compose(warp="index")
        self.assertEqual((gdal_info["warp"], index_info["warp"]), ("gdal", "index"))
        self.assertEqual(sorted(gdal_info["files"]), sorted(index_info["files"]))
        for band in gdal_info["files"]:
            with rasterio.open(gdal_info["files"][band]) as a, rasterio.open(index_info["files"][band]) as b:
                self.assertEqual(b.tags()["warp"], "index")
                self.assertLess(float((a.read(1) != b.read(1)).mean()), 0.01)
        for step in ("map", "read", "gather"):
            self.assertIn(step, index_info["timings"]["seconds"])
        self.assertNotIn("warp_20m", index_info["timings"]["seconds"])

    def test_the_tile_reports_where_the_time_went(self):
        info = self.compose()
        seconds, counts = info["timings"]["seconds"], info["timings"]["counts"]
        for step in ("open", "warp_scl", "warp_10m", "warp_20m", "convert", "score", "select", "write"):
            self.assertIn(step, seconds)
            self.assertGreaterEqual(seconds[step], 0)
        self.assertEqual(counts["scene_windows"], info["windows"] * len(self.scenes) - counts.get("scenes_skipped", 0))
        median = self.compose(method="median")
        self.assertIn("select", median["timings"]["seconds"])

    def test_crop_and_alignment(self):
        import rasterio
        full = self.compose()
        from s2gcs.mosaic.tile import compose_tile
        crop = compose_tile(self.scenes, self.dir / "crop", tile="18NYG", month="2026-01", method="minnbr",
                            mask_classes=[8, 9], window=512, workers=1, crop=(20, 30, 50), log=lambda *a: None)
        with rasterio.open(full["files"]["nir"]) as a, rasterio.open(crop["files"]["nir"]) as b:
            self.assertEqual((b.height, b.width), (50, 50))
            self.assertTrue((a.read(1)[20:70, 30:80] == b.read(1)).all())
            self.assertAlmostEqual(b.transform.c, a.transform.c + 30 * a.transform.a, 10)

    def test_median_method_and_other_compression(self):
        import rasterio
        info = self.compose(method="median", compression="lzw")
        self.assertIn("_median_", Path(info["files"]["red"]).name)
        with rasterio.open(info["files"]["red"]) as src:
            self.assertEqual(src.profile["compress"], "lzw")

    def test_workers_default_to_the_cpu_count(self):
        seen = []
        real = __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor

        class Spy(real):
            def __init__(self, max_workers=None, **kwargs):
                seen.append(max_workers)
                super().__init__(max_workers=max_workers, **kwargs)

        with patch("s2gcs.mosaic.tile.ThreadPoolExecutor", Spy), patch("s2gcs.mosaic.tile.os.cpu_count", return_value=3):
            self.compose(workers=0)
        self.assertEqual(seen, [3])

    def test_a_failure_leaves_no_files(self):
        from s2gcs.mosaic import compose
        with patch.dict(compose.COMPOSERS, {"minnbr": lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))}):
            with self.assertRaises(RuntimeError):
                self.compose()
        self.assertEqual(list((self.dir / "chunks").glob("*")), [])


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class CompareTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.scenes = [source(self.dir / "a", "2026-01-04T15:00:00Z", nir=4000, swir2=1000, product="S2X_A"),
                       source(self.dir / "b", "2026-01-10T15:00:00Z", nir=1000, swir2=3000, product="S2X_B")]

    def test_both_backends_are_timed_and_compared(self):
        from s2gcs.mosaic.benchmark import compare_backends, format_comparison
        result = compare_backends(self.scenes, mask_classes=[8, 9], window=512, workers=2, log=lambda *a: None)
        self.assertEqual(set(result["different_pct"]), set(out_bands(DEFAULT_BANDS)))
        self.assertTrue(all(value < 1 for value in result["different_pct"].values()))
        self.assertGreater(result["speedup"], 0)
        self.assertIn("warp_20m", result["gdal"]["timings"]["seconds"])
        self.assertIn("gather", result["index"]["timings"]["seconds"])
        text = format_comparison(result)
        for expected in ("comparación de warp", "gdal", "index", "píxeles distintos", "velocidad de index"):
            self.assertIn(expected, text)

    def test_windows_are_compared_in_groups_so_a_whole_tile_fits_in_memory(self):
        from s2gcs.mosaic.benchmark import compare_backends
        whole = compare_backends(self.scenes, mask_classes=[8, 9], window=64, workers=2, group=1, log=lambda *a: None)
        batched = compare_backends(self.scenes, mask_classes=[8, 9], window=64, workers=2, group=4, log=lambda *a: None)
        self.assertGreater(whole["windows"], 2)
        self.assertEqual((whole["windows"], whole["pixels"]), (batched["windows"], batched["pixels"]))
        self.assertEqual(whole["different_pct"], batched["different_pct"])
        # las lecturas de ventanas de escena suman lo mismo sea cual sea el tamaño del grupo
        self.assertEqual(whole["gdal"]["timings"]["counts"]["scene_windows"],
                         whole["windows"] * len(self.scenes))


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class PublishTests(unittest.TestCase):
    PRODUCT_B = "S2B_MSIL2A_20260110T153629_N0511_R068_T17NRG_20260110T205850.SAFE"

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.client = support.FakeClient()
        settings = validate(load_settings(CONFIG))
        self.settings = dataclasses.replace(
            settings, gcs=dataclasses.replace(settings.gcs, root=support.GCS_ROOT, upload_workers=2, chunk_mib=1,
                                              attempts=2),
            mosaic=dataclasses.replace(settings.mosaic, output_root="gs://bucket/out/MONTHLY",
                                       work_dir=str(self.dir / "work"), window=512, workers=2))
        # dos escenas de un tile, la segunda quemada y con nube en su norte
        for product, stamp, nir, swir2, scl in (
                (support.PRODUCT, "2026-01-05T15:41:35Z", 4000, 1000, None),
                (self.PRODUCT_B, "2026-01-10T15:41:35Z", 1000, 3000, np.vstack([np.full((30, 60), 9), np.full((30, 60), 4)]).astype("uint8"))):
            folder = self.dir / product[:20]
            values = {"B08": nir, "B12": swir2}
            scene = make_scene(folder, value_of=lambda band, number, v=values: v.get(band, 1500), scl_values=scl)
            files = SceneFiles(folder=folder, calibration=scene.calibration,
                               paths={band: (path, 1) for band, path in scene.files.items()})
            gcs.upload_scene(self.client, support.GCS_ROOT, files, product_id=product, acquisition=stamp,
                             geometry=None, source="earth-search", workers=2, chunk_mib=1, attempts=2)

    def run_month(self, **kwargs):
        from s2gcs.mosaic.batch import run_month
        return run_month(self.client, self.settings, "2026-01", log=lambda *a: None, **kwargs)

    def chunk_objects(self):
        objects = self.client.bucket("bucket").objects
        return sorted(name for name in objects if name.startswith("out/MONTHLY/MINNBR/2026_01/_month_tiles/"))

    def test_month_end_to_end_and_resume(self):
        report = self.run_month()
        row = report["tiles"][0]
        self.assertEqual((row["tile"], row["scenes"], row["status"]), ("17NRG", 2, "ok"))
        names = self.chunk_objects()
        self.assertEqual(len(names), 12)
        self.assertTrue(names[0].endswith("manifest_17NRG.json") or any(n.endswith("manifest_17NRG.json") for n in names))
        manifest = json.loads(self.client.bucket("bucket").objects[
            "out/MONTHLY/MINNBR/2026_01/_month_tiles/manifest_17NRG.json"].content)
        self.assertEqual((manifest["status"], manifest["method"], manifest["mask_classes"], manifest["tile"]),
                         ("complete", "minnbr", [8, 9], "17NRG"))
        self.assertEqual(sorted(scene["product_id"] for scene in manifest["scenes"]),
                         sorted([support.PRODUCT, self.PRODUCT_B]))
        self.assertEqual(manifest["grid"]["crs"], "EPSG:4326")
        self.assertEqual(manifest["value_scale"]["bands"], 0.0001)
        self.assertEqual(sorted(manifest["bands"]), sorted(out_bands(DEFAULT_BANDS)))
        self.assertEqual(manifest["band_order"], list(out_bands(DEFAULT_BANDS)))
        self.assertEqual(manifest["native_resolution_m"]["red"], 10)
        self.assertEqual(manifest["native_resolution_m"]["swir1"], 20)
        self.assertFalse((self.dir / "work" / "tiles" / "17NRG").exists())
        self.assertIn("17NRG", Path(report["markdown"]).read_text())
        self.assertTrue(any(name.startswith("out/_logs/") or "/_logs/" in name
                            for name in self.client.bucket("bucket").objects))
        before = dict(self.client.bucket("bucket").objects)
        again = self.run_month()
        self.assertEqual(again["tiles"][0]["status"], "already_in_gcs")
        self.assertEqual({k: v.generation for k, v in before.items() if "_month_tiles" in k},
                         {k: v.generation for k, v in self.client.bucket("bucket").objects.items() if "_month_tiles" in k})

    def test_a_run_that_died_before_the_manifest_is_completed(self):
        self.run_month()
        objects = self.client.bucket("bucket").objects
        prefix = "out/MONTHLY/MINNBR/2026_01/_month_tiles/"
        del objects[prefix + "manifest_17NRG.json"]
        blue = next(name for name in objects if "_blue_" in name)
        green = next(name for name in objects if "_green_" in name)
        objects[blue].metadata = {"sha256": "0" * 64}        # un archivo distinto con el mismo nombre
        kept = objects[green].generation
        row = self.run_month()["tiles"][0]
        self.assertEqual(row["status"], "ok")
        self.assertNotEqual(objects[blue].metadata["sha256"], "0" * 64)
        self.assertEqual(objects[green].generation, kept)    # el archivo idéntico no se subió de nuevo
        self.assertIn(prefix + "manifest_17NRG.json", objects)
        self.assertEqual(self.run_month()["tiles"][0]["status"], "already_in_gcs")

    def test_tile_archive_does_not_read_or_replace_m1_m2_siblings(self):
        from s2gcs.mosaic.catalog import composite_months
        from s2gcs.mosaic.fetch import published_tiles
        bucket = self.client.bucket("bucket")
        filename = "image_colombia_fire_sentinel2_minnbr_red_2026_01_17141807.tif"
        for folder in ("CHUNKS", "COG"):
            for name in (filename, "manifest_17NRG.json"):
                bucket.blob(f"out/MONTHLY/MINNBR/2026_01/{folder}/{name}").upload_from_string(b"other pipeline")
        siblings = {name: (blob.generation, blob.content) for name, blob in bucket.objects.items()
                    if "/CHUNKS/" in name or "/COG/" in name}
        self.assertEqual(composite_months(self.client, self.settings.mosaic.output_root, "minnbr"), {})
        self.assertEqual(published_tiles(self.client, self.settings.mosaic.output_root, "minnbr", "2026-01"), {})
        report = self.run_month()
        self.assertEqual(report["tiles"][0]["status"], "ok")
        self.assertTrue(report["destination"].endswith("/MINNBR/2026_01/_month_tiles"))
        self.assertEqual(len(self.chunk_objects()), 12)
        self.assertEqual({name: (bucket.objects[name].generation, bucket.objects[name].content) for name in siblings},
                         siblings)
        self.assertEqual(composite_months(self.client, self.settings.mosaic.output_root, "minnbr"),
                         {"2026-01": {"17NRG"}})
        self.assertEqual(set(published_tiles(self.client, self.settings.mosaic.output_root, "minnbr", "2026-01")),
                         {"17NRG"})

    def test_downloads_only_the_bands_it_needs(self):
        self.run_month(keep=True)
        folder = self.dir / "work" / "tiles" / "17NRG" / "scenes" / support.PRODUCT.removesuffix(".SAFE")
        self.assertEqual(sorted(path.stem for path in folder.glob("*.tif")),
                         ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12", "B8A", "SCL"])

    def test_core_preset_keeps_the_previous_seven_files(self):
        self.settings = dataclasses.replace(self.settings, mosaic=dataclasses.replace(self.settings.mosaic,
                                                                                      bands=["core"]))
        self.run_month(keep=True)
        folder = self.dir / "work" / "tiles" / "17NRG" / "scenes" / support.PRODUCT.removesuffix(".SAFE")
        self.assertEqual(sorted(path.stem for path in folder.glob("*.tif")),
                         ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"])
        self.assertEqual(len(self.chunk_objects()), 8)

    def test_a_band_subset_downloads_and_writes_only_what_it_needs(self):
        self.settings = dataclasses.replace(self.settings, mosaic=dataclasses.replace(self.settings.mosaic,
                                                                                      bands=["red", "swir1"]))
        report = self.run_month(keep=True)
        self.assertEqual((report["bands"], report["tiles"][0]["status"]), (["red", "swir1"], "ok"))
        folder = self.dir / "work" / "tiles" / "17NRG" / "scenes" / support.PRODUCT.removesuffix(".SAFE")
        # NIR y SWIR2 se descargan solo para el puntaje
        self.assertEqual(sorted(path.stem for path in folder.glob("*.tif")), ["B04", "B08", "B11", "B12", "SCL"])
        self.assertEqual(len(self.chunk_objects()), 4)
        manifest = json.loads(self.client.bucket("bucket").objects[
            "out/MONTHLY/MINNBR/2026_01/_month_tiles/manifest_17NRG.json"].content)
        self.assertEqual(manifest["band_order"], ["red", "swir1", "dayOfYear"])
        self.assertEqual(manifest["native_resolution_m"], {"red": 10, "swir1": 20})

    def test_the_index_warp_runs_end_to_end_and_the_manifest_records_it(self):
        self.settings = dataclasses.replace(self.settings, mosaic=dataclasses.replace(self.settings.mosaic,
                                                                                      warp="index"))
        report = self.run_month()
        self.assertEqual((report["warp"], report["tiles"][0]["status"]), ("index", "ok"))
        manifest = json.loads(self.client.bucket("bucket").objects[
            "out/MONTHLY/MINNBR/2026_01/_month_tiles/manifest_17NRG.json"].content)
        self.assertEqual(manifest["warp_backend"], "index")
        self.assertEqual(len(self.chunk_objects()), 12)
        # el método de warp no hace que un tile publicado sea un compuesto distinto
        self.settings = dataclasses.replace(self.settings, mosaic=dataclasses.replace(self.settings.mosaic,
                                                                                      warp="gdal"))
        self.assertEqual(self.run_month()["tiles"][0]["status"], "already_in_gcs")

    def test_compare_mode_times_both_warps_and_uploads_nothing(self):
        for options in (dict(crop=(10, 10, 60)), dict()):
            with self.subTest(options=options):
                row = self.run_month(compare=True, **options)["tiles"][0]
                self.assertEqual(row["status"], "compared_not_uploaded")
                self.assertGreater(row["comparison"]["speedup"], 0)
                self.assertEqual(self.chunk_objects(), [])
        self.run_month()                                        # publicado ahora
        row = self.run_month(compare=True)["tiles"][0]          # una comparación no se ve afectada
        self.assertEqual(row["status"], "compared_not_uploaded")
        self.assertFalse((self.dir / "work" / "tiles" / "17NRG").exists())

    def test_a_different_band_set_is_not_overwritten(self):
        self.run_month()
        self.settings = dataclasses.replace(self.settings, mosaic=dataclasses.replace(self.settings.mosaic,
                                                                                      bands=["core"]))
        row = self.run_month()["tiles"][0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("distinto", row["error"])
        self.assertEqual(len(self.chunk_objects()), 12)

    def test_changed_parameters_are_not_overwritten(self):
        self.run_month()
        self.settings = dataclasses.replace(self.settings, mosaic=dataclasses.replace(
            self.settings.mosaic, mask_classes=[8, 9, 10]))
        row = self.run_month()["tiles"][0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("distinto", row["error"])
        self.assertEqual(len(self.chunk_objects()), 12)

    def test_damaged_chunk_is_detected(self):
        from s2gcs.mosaic.publish import chunk_location, open_folder, tile_state
        self.run_month()
        uploader = open_folder(self.client, "gs://bucket/out/MONTHLY", "minnbr", "2026-01", workers=1, chunk_mib=1,
                               attempts=1)
        args = dict(method="minnbr", mask_classes=[8, 9], products=[support.PRODUCT, self.PRODUCT_B])
        self.assertEqual(tile_state(uploader.inventory, uploader.prefix, "17NRG", **args), "done")
        self.assertEqual(tile_state(uploader.inventory, uploader.prefix, "18NYG", **args), "missing")
        blue = next(name for name in uploader.inventory if "_blue_" in name)
        uploader.inventory[blue].size += 1
        self.assertEqual(tile_state(uploader.inventory, uploader.prefix, "17NRG", **args), "different")
        self.assertEqual(chunk_location("gs://b/x/MONTHLY", "minnbr", "2026-01"), ("b", "x/MONTHLY/MINNBR/2026_01/_month_tiles"))

    def test_tiles_filter_and_failures_do_not_stop_the_month(self):
        report = self.run_month(tiles=["19NEC"])
        self.assertEqual(report["tiles"], [])
        with patch("s2gcs.mosaic.batch.fetch_scene", side_effect=FileNotFoundError("gone")):
            row = self.run_month()["tiles"][0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("FileNotFoundError", row["error"])
        self.assertEqual(self.chunk_objects(), [])

    def test_crop_runs_even_when_the_tile_is_published_and_changes_nothing(self):
        self.run_month()
        def tiles():
            return {name: blob.generation for name, blob in self.client.bucket("bucket").objects.items()
                    if "_month_tiles" in name}
        before = tiles()
        row = self.run_month(crop=(10, 10, 40))["tiles"][0]
        self.assertEqual(row["status"], "ok_not_uploaded")
        self.assertIn("timings", row)
        self.assertEqual(before, tiles())

    def test_crop_does_not_upload(self):
        row = self.run_month(crop=(10, 10, 40))["tiles"][0]
        self.assertEqual(row["status"], "ok_not_uploaded")
        self.assertEqual(self.chunk_objects(), [])


class MonthTests(unittest.TestCase):
    def test_colab_entry_points_refresh_cached_tile_paths(self):
        code = '''import contextlib,io,runpy,sys
from s2gcs.mosaic import publish,fetch,batch,prepare,catalog
old=lambda *args:("bucket","old/CHUNKS")
publish.chunk_location=old
fetch.chunk_location=old
catalog.chunk_location=old
catalog.MANIFEST=None
entry=sys.argv[1]
sys.argv=[entry,"--help"]
with contextlib.redirect_stdout(io.StringIO()):
    try:
        runpy.run_path(entry,run_name="__main__")
    except SystemExit as exc:
        assert exc.code==0
for module in (publish,fetch,catalog):
    assert module.chunk_location("gs://bucket/MONTHLY","minnbr","2026-01")[1].endswith("/2026_01/_month_tiles")
assert catalog.MANIFEST.search("/MINNBR/2026_01/_month_tiles/manifest_17NRG.json")
assert not catalog.MANIFEST.search("/MINNBR/2026_01/CHUNKS/manifest_17NRG.json")
'''
        for entry in ("mosaic.py", "region_mosaic.py", "panel.py"):
            with self.subTest(entry=entry):
                result = subprocess.run([sys.executable, "-c", code, "scripts/" + entry], cwd=support.ROOT,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_month_range(self):
        from s2gcs.months import month_range
        self.assertEqual(month_range("2026-01"), ("2026-01-01", "2026-02-01"))
        self.assertEqual(month_range("2026-12"), ("2026-12-01", "2027-01-01"))
        with self.assertRaises(ValueError):
            month_range("2026-13")


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class CliTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        scene = make_scene(self.dir / "scene")
        record = self.dir / "scene" / "scene_inputs.json"
        record.write_text(json.dumps(dict(product_id="S2X_MSIL2A_20260104_T18NYG", acquisition="2026-01-04T15:00:00Z",
                                          calibration=scene.calibration,
                                          bands={b: dict(file=str(p), channel=1) for b, p in scene.files.items()})))

    def run_cli(self, *flags):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            mosaic_cli.main([*flags, "--no-install"])
        return out.getvalue()

    def test_local_scenes(self):
        out = self.run_cli("--month", "2026-01", "--local-scenes", str(self.dir / "scene"),
                           "--out-dir", str(self.dir / "out"), "--mask-classes", "8", "9", "10")
        self.assertIn("18NYG", out)
        self.assertEqual(len(list((self.dir / "out").glob("*.tif"))), 11)
        import rasterio
        with rasterio.open(next((self.dir / "out").glob("*_red_*.tif"))) as src:
            self.assertEqual(json.loads(src.tags()["mask_classes"]), [8, 9, 10])

    def test_bands_flag(self):
        out = self.run_cli("--month", "2026-01", "--local-scenes", str(self.dir / "scene"),
                           "--out-dir", str(self.dir / "core"), "--bands", "core")
        self.assertEqual(len(list((self.dir / "core").glob("*.tif"))), 7)
        self.run_cli("--month", "2026-01", "--local-scenes", str(self.dir / "scene"),
                     "--out-dir", str(self.dir / "two"), "--bands", "red", "swir1")
        self.assertEqual(sorted(path.name.split("_")[-4] for path in (self.dir / "two").glob("*.tif")),
                         ["dayOfYear", "red", "swir1"])

    def test_warp_flag_and_compare_mode(self):
        out = self.run_cli("--month", "2026-01", "--local-scenes", str(self.dir / "scene"),
                           "--out-dir", str(self.dir / "idx"), "--warp", "index")
        self.assertEqual(len(list((self.dir / "idx").glob("*.tif"))), 11)
        import rasterio
        with rasterio.open(next((self.dir / "idx").glob("*_red_*.tif"))) as src:
            self.assertEqual(src.tags()["warp"], "index")
        for flags in (["--crop", "0", "0", "100"], []):
            out = self.run_cli("--month", "2026-01", "--local-scenes", str(self.dir / "scene"),
                               "--out-dir", str(self.dir / "cmp"), *flags, "--compare-warp")
            self.assertIn("comparación de warp", out)
        self.assertFalse(list((self.dir / "cmp").glob("*.tif")))

    def test_bad_arguments(self):
        for flags in (["--month", "2026-01", "--warp", "fast"],
                      ["--month", "2026-01", "--bands", "coastal"], ["--month", "2026-13"], ["--month", "2026-01", "--method", "max"],
                      ["--month", "2026-01", "--mask-classes", "0"],
                      ["--month", "2026-01", "--local-scenes", str(self.dir / "scene")]):
            with self.subTest(flags=flags):
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        mosaic_cli.main([*flags, "--no-install"])


if __name__ == "__main__":
    unittest.main()
