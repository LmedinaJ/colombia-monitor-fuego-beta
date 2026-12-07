"""Compuesto por píxel de las escenas de un tile en la malla nacional.

minnbr sigue el qualityMosaic('nbr') de GEE de la etapa M1: el puntaje es
((NIR - SWIR2) / (NIR + SWIR2) * -1 + 1) * 1000 como int16 y gana el píxel con el mayor puntaje, así que se
conserva la observación más quemada. Solo hay una ventana en memoria, sin importar cuántas escenas haya.

Tamaño de píxel: cada banda se reproyecta una sola vez, directamente desde la malla de su propia escena, a la malla
nacional de 10 m con vecino más cercano. Las bandas de 20 m (y SCL) salen como bloques de 2 x 2 del valor original,
alineados con los píxeles de 10 m de la misma escena, así que las bandas de una observación siguen co-registradas y no
se inventa ni se mezcla ningún valor con los píxeles enmascarados vecinos.

Dos formas de hacer el warp, mismo resultado: "gdal" llama a rasterio.warp.reproject para cada banda de cada escena, "index" calcula
una vez por ventana qué píxel de origen toma cada píxel de salida (ver warp.py) y luego solo lee e indexa. Una escena
cuyo SCL no deja ningún píxel utilizable en una ventana no se lee más, y las bandas se convierten a reflectancia solo
para los píxeles que se escriben.
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from .bands import BAND_FILES, DEFAULT_BANDS, FILE_RESOLUTION, read_bands
from .grid import CRS, GridWindow, raster_bounds
from .timing import TIMINGS
from .warp import source_mapping

NODATA = -32768
REFLECTANCE_SCALE = 0.0001


class SceneSource:
    """Una escena archivada: sus archivos de banda, calibración y día del año."""

    def __init__(self, files: dict, calibration: dict, product_id: str, acquisition: str):
        self.files = {band: Path(path) for band, path in files.items()}
        self.calibration = calibration
        self.product_id = product_id
        self.acquisition = acquisition
        self.day_of_year = datetime.fromisoformat(acquisition.replace("Z", "+00:00")).timetuple().tm_yday
        self._geometry = {}
        import rasterio
        # SCL siempre se descarga y cubre el mismo tile que las bandas de 10 m
        with rasterio.open(self.files["SCL"]) as src:
            self.bounds = raster_bounds(src)

    @classmethod
    def from_record(cls, path):
        record = json.loads(Path(path).read_text())
        return cls({band: info["file"] for band, info in record["bands"].items()}, record["calibration"],
                   record.get("product_id", ""), record["acquisition"])

    def warp(self, band: str, window: GridWindow) -> np.ndarray:
        """Archivo de banda de la escena (B02, SCL...) en la ventana de la malla, vecino más cercano, 0 donde no hay datos."""
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
        with TIMINGS.measure("open"):
            src = rasterio.open(self.files[band])
        try:
            out = np.zeros((window.height, window.width), dtype=src.dtypes[0])
            step = "warp_scl" if band == "SCL" else f"warp_{FILE_RESOLUTION[band]}m"
            with TIMINGS.measure(step):
                reproject(rasterio.band(src, 1), out, dst_transform=window.transform, dst_crs=CRS,
                          src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
        finally:
            src.close()
        return out

    def geometry(self, band: str) -> tuple:
        """CRS, transformación afín (seis números), ancho, alto y dtype de un archivo de escena."""
        found = self._geometry.get(band)
        if found is None:
            import rasterio
            with TIMINGS.measure("open"):
                with rasterio.open(self.files[band]) as src:
                    found = (src.crs.to_string(), tuple(src.transform)[:6], src.width, src.height, src.dtypes[0])
            self._geometry[band] = found
        return found

    def warp_index(self, band: str, window: GridWindow, maps: dict) -> np.ndarray:
        """Igual que warp, con los píxeles de origen buscados en mapas (una entrada por malla de origen, compartida por las
        escenas y bandas de una ventana) en lugar de un warp de GDAL por banda."""
        import rasterio
        from rasterio.windows import Window
        crs, transform, width, height, dtype = self.geometry(band)
        key = (crs, transform, width, height)
        mapping = maps.get(key)
        if mapping is None:
            with TIMINGS.measure("map"):
                mapping = maps[key] = source_mapping(window, crs, transform, width, height)
        out = np.zeros(window.height * window.width, dtype=dtype)
        if mapping.flat.size:
            with TIMINGS.measure("open"):
                src = rasterio.open(self.files[band])
            try:
                with TIMINGS.measure("read"):
                    data = src.read(1, window=Window(mapping.col0, mapping.row0, mapping.width, mapping.height))
            finally:
                src.close()
            with TIMINGS.measure("gather"):
                if mapping.flat.size == out.size:           # la ventana completa está dentro: una sola búsqueda
                    out = data.ravel().take(mapping.idx)
                else:
                    out[mapping.flat] = data.ravel()[mapping.idx]
        return out.reshape(window.height, window.width)

    def _warp(self, band: str, window: GridWindow, warp: str, maps: dict) -> np.ndarray:
        return self.warp_index(band, window, maps) if warp == "index" else self.warp(band, window)

    def read(self, window: GridWindow, mask_classes, bands=DEFAULT_BANDS, *, warp: str = "gdal", maps=None):
        """Valores crudos de las bandas (n, h, w) uint16 y la máscara de píxeles utilizables, o None cuando la
        ventana no tiene ningún píxel utilizable (SCL todo sin datos, nube o sombra): entonces no se leen las bandas."""
        maps = {} if maps is None else maps
        scl = self._warp("SCL", window, warp, maps)
        with TIMINGS.measure("convert"):
            valid = (scl != 0) & ~np.isin(scl, list(mask_classes))
        if not valid.any():
            return None
        stack = np.zeros((len(bands), window.height, window.width), dtype="uint16")
        for index, name in enumerate(bands):
            dn = self._warp(BAND_FILES[name], window, warp, maps)
            with TIMINGS.measure("convert"):
                valid &= dn != 0
            stack[index] = dn
        return stack, valid

    def reflectance(self, dn: np.ndarray, bands) -> np.ndarray:
        """Reflectancia float32 de los valores crudos dn, una fila por banda (cualquier forma final)."""
        out = np.empty(dn.shape, dtype="float32")
        for index, name in enumerate(bands):
            calibration = self.calibration[BAND_FILES[name]]
            out[index] = np.maximum(dn[index] * float(calibration["scale"]) + float(calibration["offset"]), 0)
        return out


def nbr_score(nir: np.ndarray, swir2: np.ndarray):
    """Puntaje de calidad int16 y la máscara donde se puede calcular."""
    total = nir + swir2
    usable = total > 0
    nbr = np.divide(nir - swir2, total, out=np.zeros_like(total), where=usable)
    return ((nbr * -1 + 1) * 1000).astype("int16"), usable


def to_dn(reflectance: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(reflectance / REFLECTANCE_SCALE), 0, 32767).astype("int16")


def compose_minnbr(scenes, window: GridWindow, mask_classes, bands=DEFAULT_BANDS, warp: str = "gdal") -> np.ndarray:
    """(len(bands) + 1, h, w) int16: las bandas como reflectancia x 10000 y dayOfYear al final. NODATA donde ninguna escena
    tuvo un píxel. NIR y SWIR2 se leen para el puntaje aunque no estén en bands."""
    bands = tuple(bands)
    names = read_bands(bands)
    nir, swir2 = names.index("nir"), names.index("swir2")
    wanted = len(bands)
    best = np.full((window.height, window.width), -1, dtype="int32")
    out = np.full((wanted + 1, window.height, window.width), NODATA, dtype="int16")
    maps = {}
    for scene in scenes:
        if not window.intersects(scene.bounds):
            TIMINGS.count("scenes_skipped")
            continue
        TIMINGS.count("scene_windows")
        read = scene.read(window, mask_classes, names, warp=warp, maps=maps)
        if read is None:
            TIMINGS.count("scene_windows_unusable")
            continue
        dn, valid = read
        with TIMINGS.measure("convert"):
            nir_reflectance = scene.reflectance(dn[nir:nir + 1], (names[nir],))[0]
            swir2_reflectance = scene.reflectance(dn[swir2:swir2 + 1], (names[swir2],))[0]
        with TIMINGS.measure("score"):
            score, usable = nbr_score(nir_reflectance, swir2_reflectance)
            take = valid & usable & (score > best)
        if not take.any():
            continue
        with TIMINGS.measure("select"):
            where = np.flatnonzero(take)
            best.reshape(-1)[where] = score.reshape(-1)[where]
            written = to_dn(scene.reflectance(dn.reshape(len(names), -1)[:wanted, where], bands))
            flat_out = out.reshape(wanted + 1, -1)
            flat_out[:wanted, where] = written
            flat_out[wanted, where] = scene.day_of_year
    return out


def compose_median(scenes, window: GridWindow, mask_classes, bands=DEFAULT_BANDS, warp: str = "gdal") -> np.ndarray:
    """Mediana por píxel de las observaciones válidas, incluido el día del año."""
    bands = tuple(bands)
    names = read_bands(bands)
    nir, swir2 = names.index("nir"), names.index("swir2")
    stack = []
    maps = {}
    for scene in scenes:
        if not window.intersects(scene.bounds):
            TIMINGS.count("scenes_skipped")
            continue
        TIMINGS.count("scene_windows")
        read = scene.read(window, mask_classes, names, warp=warp, maps=maps)
        if read is None:
            TIMINGS.count("scene_windows_unusable")
            continue
        dn, valid = read
        with TIMINGS.measure("convert"):
            reflectance = scene.reflectance(dn, names)
        with TIMINGS.measure("score"):
            _, usable = nbr_score(reflectance[nir], reflectance[swir2])
            valid &= usable
            layers = np.where(valid, reflectance[:len(bands)], np.nan)
            doy = np.where(valid, np.float32(scene.day_of_year), np.nan)[None]
            stack.append(np.concatenate([layers, doy]).astype("float32"))
    out = np.full((len(bands) + 1, window.height, window.width), NODATA, dtype="int16")
    if not stack:
        return out
    with TIMINGS.measure("select"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.stack(stack), axis=0)
        found = ~np.isnan(median[0])
        for index in range(len(bands)):
            out[index][found] = to_dn(median[index][found])
        out[-1][found] = np.rint(median[-1][found]).astype("int16")
    return out


COMPOSERS = {"minnbr": compose_minnbr, "median": compose_median}
