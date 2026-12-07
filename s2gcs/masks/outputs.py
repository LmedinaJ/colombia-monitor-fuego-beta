"""Archivos GeoTIFF de máscara."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .inputs import SceneBands, Window10

NO_DATA = 255


def clear_from_classes(classes: np.ndarray) -> np.ndarray:
    """1 donde la clase es despejada, 0 para nube o sombra, 255 sin datos."""
    return np.where(classes == NO_DATA, NO_DATA, classes == 0).astype("uint8")


class MaskFile:
    """GeoTIFF uint8 en la malla de 10 m, escrito bloque por bloque."""

    def __init__(self, path, scene: SceneBands, window: Window10, tags: dict):
        import rasterio
        self.path = Path(path)
        self.partial = self.path.with_suffix(".partial.tif")
        self.window = window
        self.counts = np.zeros(256, dtype="int64")
        self.dst = rasterio.open(
            self.partial, "w", driver="GTiff", width=window.width, height=window.height, count=1,
            dtype="uint8", crs=scene.crs, transform=scene.window_transform(window), nodata=NO_DATA,
            tiled=True, blockxsize=512, blockysize=512, compress="deflate")
        self.dst.update_tags(**{key: str(value) for key, value in tags.items()})

    def write(self, core: Window10, array: np.ndarray):
        from rasterio.windows import Window
        self.dst.write(array, 1, window=Window(core.col - self.window.col, core.row - self.window.row,
                                               core.width, core.height))
        self.counts += np.bincount(array.ravel(), minlength=256)

    def close(self, ok: bool = True):
        self.dst.close()
        if ok:
            self.partial.replace(self.path)
        else:
            self.partial.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace):
        self.close(ok=kind is None)
        return False


def read_mask(path) -> np.ndarray:
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1)
