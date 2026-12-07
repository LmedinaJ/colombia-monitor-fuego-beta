"""Archivos de chunk de un compuesto de tile: un GeoTIFF Int16 por banda, con escala y desplazamiento en las etiquetas."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .bands import DAY_BAND
from .compose import NODATA, REFLECTANCE_SCALE
from .grid import CRS, GridWindow

BLOCK = 512


def chunk_name(country: str, method: str, band: str, month: str, tile_number: str) -> str:
    """Nombre que reconoce la etapa M2: image_<país>_fire_sentinel2_<método>_<banda>_<AAAA_MM>_<dígitos>.tif"""
    return f"image_{country}_fire_sentinel2_{method}_{band}_{month.replace('-', '_')}_{tile_number}.tif"


class TileFiles:
    """Abre los archivos de banda de un tile (uno por nombre, dayOfYear al final), escribe ventanas en ellos y luego los mueve a su lugar."""

    def __init__(self, folder, names: dict, window: GridWindow, compression: str, tags: dict):
        import rasterio
        self.window = window
        self.order = list(names)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.final = {band: self.folder / name for band, name in names.items()}
        self.partial = {band: path.with_name(path.name + ".partial") for band, path in self.final.items()}
        options = dict(driver="GTiff", dtype="int16", count=1, crs=CRS, transform=window.transform,
                       width=window.width, height=window.height, nodata=NODATA, tiled=True,
                       blockxsize=BLOCK, blockysize=BLOCK, compress=compression, BIGTIFF="IF_SAFER",
                       NUM_THREADS="ALL_CPUS")
        if compression in ("deflate", "lzw", "zstd"):
            options["predictor"] = 2
        self.files = {}
        for band, path in self.partial.items():
            dst = rasterio.open(path, "w", **options)
            dst.scales = (1.0 if band == DAY_BAND else REFLECTANCE_SCALE,)
            dst.offsets = (0.0,)
            dst.set_band_description(1, band)
            dst.update_tags(band=band, **tags)
            self.files[band] = dst

    def write(self, window: GridWindow, array: np.ndarray):
        from rasterio.windows import Window
        target = Window(window.col - self.window.col, window.row - self.window.row, window.width, window.height)
        for index, band in enumerate(self.order):
            self.files[band].write(array[index], 1, window=target)

    def close(self, ok: bool) -> dict:
        for dst in self.files.values():
            dst.close()
        for band, path in self.partial.items():
            if ok:
                path.replace(self.final[band])
            else:
                path.unlink(missing_ok=True)
        return self.final
