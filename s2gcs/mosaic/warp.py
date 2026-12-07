"""Warp por vecino más cercano mediante índices: dónde caen los píxeles de una ventana de malla en un archivo de escena.

Todas las escenas de un tile MGRS comparten la misma malla UTM, y cada banda de una escena está en una de dos mallas (10 m o
20 m), así que el mapeo de una ventana de malla a píxeles de origen se calcula una vez por ventana y malla y se reutiliza para cada
banda y escena. Una banda es entonces una pequeña lectura por ventana y una búsqueda en arreglo en lugar de un warp de GDAL.
"""
from __future__ import annotations

import numpy as np

from .grid import CRS


class Mapping:
    """Píxeles de una ventana que caen dentro de un ráster de origen, y dónde están en una lectura de este."""
    __slots__ = ("flat", "idx", "row0", "col0", "height", "width")

    def __init__(self, flat, idx, row0=0, col0=0, height=0, width=0):
        self.flat = flat        # posiciones en la ventana aplanada que están dentro del origen
        self.idx = idx          # sus posiciones en la lectura aplanada del origen
        self.row0, self.col0, self.height, self.width = row0, col0, height, width   # la lectura del origen


def transform_points(crs: str, lon: np.ndarray, lat: np.ndarray):
    """Longitud y latitud EPSG:4326 al CRS de una escena."""
    try:
        from pyproj import Transformer
    except ImportError:
        from rasterio.warp import transform
        x, y = transform(CRS, crs, lon.tolist(), lat.tolist())
        return np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    x, y = Transformer.from_crs(CRS, crs, always_xy=True).transform(lon, lat)
    return np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")


LATTICE = 32     # píxeles entre los puntos que se transforman exactamente; el resto se interpola


def _nodes(size: int, step: int) -> np.ndarray:
    nodes = np.arange(0, size, step)
    return nodes if nodes[-1] == size - 1 else np.append(nodes, size - 1)


def _weights(nodes: np.ndarray, size: int):
    """Para cada píxel a lo largo de un eje: el nodo de la retícula a cada lado y el peso del derecho."""
    pixels = np.arange(size)
    if len(nodes) < 2:                                   # un píxel a lo largo de este eje: nada que interpolar
        zero = np.zeros(size, dtype=np.int64)
        return zero, zero, np.zeros(size)
    left = np.clip(np.searchsorted(nodes, pixels, side="right") - 1, 0, len(nodes) - 2)
    return left, left + 1, (pixels - nodes[left]) / (nodes[left + 1] - nodes[left])


def _expand(values: np.ndarray, rows: np.ndarray, cols: np.ndarray, height: int, width: int) -> np.ndarray:
    """Interpolación bilineal de valores dados en la retícula filas x columnas a cada píxel de una malla alto x ancho,
    primero a lo largo de las columnas (pequeñas) y luego de las filas."""
    col_left, col_right, col_t = _weights(cols, width)
    row_left, row_right, row_t = _weights(rows, height)
    across = values[:, col_left] * (1 - col_t) + values[:, col_right] * col_t
    return across[row_left] * (1 - row_t)[:, None] + across[row_right] * row_t[:, None]


def source_coordinates(window, crs: str, transform, step: int = LATTICE):
    """Columna y fila, como flotantes, en un ráster de origen del centro de cada píxel de una ventana (alto x ancho cada una).
    La proyección se evalúa exactamente cada step píxeles y se interpola entre ellos: la proyección es tan cercana
    a lineal en unos cientos de metros que el error es de milímetros. step=1 evalúa cada píxel."""
    from rasterio.transform import Affine
    cell = window.transform
    height, width = window.height, window.width
    rows, cols = _nodes(height, step), _nodes(width, step)
    lon = cell.c + (cols + 0.5) * cell.a
    lat = cell.f + (rows + 0.5) * cell.e
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    x, y = transform_points(crs, grid_lon.ravel(), grid_lat.ravel())
    x, y = x.reshape(grid_lon.shape), y.reshape(grid_lon.shape)
    inverse = ~Affine(*transform)
    col = inverse.a * x + inverse.b * y + inverse.c
    row = inverse.d * x + inverse.e * y + inverse.f
    return _expand(col, rows, cols, height, width), _expand(row, rows, cols, height, width)


def source_mapping(window, crs: str, transform, width: int, height: int, step: int = LATTICE) -> Mapping:
    """Píxel de origen del centro de cada píxel de la ventana, como lo elige el vecino más cercano de GDAL: el píxel de origen que
    contiene el centro. transform son los seis números de la transformación afín del origen; width y height, su tamaño."""
    col, row = source_coordinates(window, crs, transform, step)
    col, row = np.floor(col).ravel(), np.floor(row).ravel()
    flat = np.flatnonzero((row >= 0) & (row < height) & (col >= 0) & (col < width))
    if not flat.size:
        return Mapping(flat, flat)
    rows, cols = row[flat].astype(np.int64), col[flat].astype(np.int64)
    row0, col0 = int(rows.min()), int(cols.min())
    block_height, block_width = int(rows.max()) - row0 + 1, int(cols.max()) - col0 + 1
    return Mapping(flat, (rows - row0) * block_width + (cols - col0), row0, col0, block_height, block_width)
