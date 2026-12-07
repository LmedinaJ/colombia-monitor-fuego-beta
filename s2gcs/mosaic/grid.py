"""Malla nacional en EPSG:4326 a unos 10 m, la que usa GEE para una exportación de 10 m."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

CRS = "EPSG:4326"
PIXEL = 10 / 111319.49079327357
ORIGIN_LON, ORIGIN_LAT = -82.0, 14.0


@dataclass(frozen=True)
class GridWindow:
    """Ventana de píxeles en la malla nacional."""
    row: int
    col: int
    height: int
    width: int

    @property
    def transform(self):
        from rasterio.transform import Affine
        return Affine(PIXEL, 0, ORIGIN_LON + self.col * PIXEL, 0, -PIXEL, ORIGIN_LAT - self.row * PIXEL)

    @property
    def bounds(self) -> tuple:
        """west, south, east, north"""
        return (ORIGIN_LON + self.col * PIXEL, ORIGIN_LAT - (self.row + self.height) * PIXEL,
                ORIGIN_LON + (self.col + self.width) * PIXEL, ORIGIN_LAT - self.row * PIXEL)

    def sub(self, row: int, col: int, height: int, width: int) -> "GridWindow":
        """Ventana dada relativa a esta."""
        return GridWindow(self.row + row, self.col + col, height, width)

    def intersects(self, bounds) -> bool:
        west, south, east, north = self.bounds
        return bounds[0] < east and bounds[2] > west and bounds[1] < north and bounds[3] > south


def window_for_bounds(bounds) -> GridWindow:
    """La ventana de malla más pequeña que cubre (oeste, sur, este, norte)."""
    west, south, east, north = bounds
    col0 = math.floor((west - ORIGIN_LON) / PIXEL + 1e-9)
    col1 = math.ceil((east - ORIGIN_LON) / PIXEL - 1e-9)
    row0 = math.floor((ORIGIN_LAT - north) / PIXEL + 1e-9)
    row1 = math.ceil((ORIGIN_LAT - south) / PIXEL - 1e-9)
    return GridWindow(row0, col0, row1 - row0, col1 - col0)


def raster_bounds(src) -> tuple:
    """Límites de un ráster abierto en EPSG:4326."""
    from rasterio.warp import transform_bounds
    return transform_bounds(src.crs, CRS, *src.bounds, densify_pts=21)


def blocks(window: GridWindow, size: int):
    """Produce ventanas de a lo sumo size x size que cubren window."""
    for row in range(0, window.height, size):
        for col in range(0, window.width, size):
            yield window.sub(row, col, min(size, window.height - row), min(size, window.width - col))


def tile_number(tile: str) -> str:
    """Id numérico de un tile MGRS para los nombres de chunk: 17NRG -> 17141807. La etapa M2 quiere dígitos."""
    match = re.fullmatch(r"(\d{2})([C-HJ-NP-X])([A-HJ-NP-Z])([A-HJ-NP-Z])", tile)
    if not match:
        raise ValueError(f"Tesela MGRS no válida: {tile}")
    zone, *letters = match.groups()
    return zone + "".join(f"{ord(letter) - 64:02d}" for letter in letters)
