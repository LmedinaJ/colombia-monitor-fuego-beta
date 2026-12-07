"""Acceso a las bandas para los métodos de máscara, siempre en la malla de 10 m de la escena."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRID = 10


@dataclass(frozen=True)
class Window10:
    """Ventana de píxeles en la malla de 10 m."""
    row: int
    col: int
    height: int
    width: int

    def rasterio(self):
        from rasterio.windows import Window
        return Window(self.col, self.row, self.width, self.height)


def iter_blocks(window: Window10, block: int, halo: int):
    """Produce (núcleo, expandido): teselas núcleo de la ventana y cada una ampliada por halo, recortada a la ventana."""
    for row in range(window.row, window.row + window.height, block):
        for col in range(window.col, window.col + window.width, block):
            height = min(block, window.row + window.height - row)
            width = min(block, window.col + window.width - col)
            top, left = max(window.row, row - halo), max(window.col, col - halo)
            bottom = min(window.row + window.height, row + height + halo)
            right = min(window.col + window.width, col + width + halo)
            yield Window10(row, col, height, width), Window10(top, left, bottom - top, right - left)


class SceneBands:
    """Archivos de banda de una escena y su calibración."""

    def __init__(self, files: dict, calibration: dict, product_id: str = ""):
        self.files = {band: Path(path) for band, path in files.items()}
        self.calibration = calibration
        self.product_id = product_id
        import rasterio
        with rasterio.open(self.files["B02"]) as src:
            self.height, self.width = src.height, src.width
            self.transform, self.crs = src.transform, src.crs

    @classmethod
    def from_record(cls, path):
        """Lee el scene_inputs.json escrito por el paso de descarga."""
        record = json.loads(Path(path).read_text())
        return cls({band: info["file"] for band, info in record["bands"].items()},
                   record["calibration"], record.get("product_id", ""))

    @property
    def full(self) -> Window10:
        return Window10(0, 0, self.height, self.width)

    def crop(self, row: int, col: int, size: int) -> Window10:
        return Window10(row, col, min(size, self.height - row), min(size, self.width - col))

    def window_transform(self, window: Window10):
        from rasterio.transform import Affine
        return self.transform * Affine.translation(window.col, window.row)

    def read_dn(self, band: str, window: Window10, resampling: str = "nearest") -> np.ndarray:
        """Valores crudos de una banda para una ventana de 10 m, remuestreados cuando la banda es más gruesa."""
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import Window
        with rasterio.open(self.files[band]) as src:
            factor = int(round(src.res[0] / GRID))
            if factor > 1 and any(value % factor for value in (window.row, window.col, window.height, window.width)):
                raise ValueError(f"La ventana debe ser múltiplo de {factor} para {band}.")
            source = Window(window.col / factor, window.row / factor, window.width / factor, window.height / factor)
            return src.read(1, window=source, out_shape=(window.height, window.width),
                            resampling=Resampling[resampling])

    def reflectance(self, bands, window: Window10, resampling: str = "nearest"):
        """Reflectancia (n, h, w) como float32 y una máscara de píxeles con datos en todas las bandas."""
        stack = np.empty((len(bands), window.height, window.width), dtype="float32")
        valid = np.ones((window.height, window.width), dtype=bool)
        for index, band in enumerate(bands):
            dn = self.read_dn(band, window, resampling)
            valid &= dn != 0
            scale, offset = float(self.calibration[band]["scale"]), float(self.calibration[band]["offset"])
            stack[index] = np.maximum(dn * scale + offset, 0)
        return stack, valid
