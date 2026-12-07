"""Bandas que puede llevar un compuesto mensual: nombre de salida, archivo de banda de la escena y tamaño de píxel nativo.

Las bandas de 60 m (B01, B09) no se ofrecen. Cada banda se escribe en la malla nacional de 10 m; las de 20 m se
llevan a 10 m con vecino más cercano, lo que conserva los valores originales y el co-registro con las bandas de 10 m.
"""
from __future__ import annotations

# nombre de salida -> archivo de banda de la escena, en orden de longitud de onda
BAND_FILES = {
    "blue": "B02", "green": "B03", "red": "B04",
    "rededge1": "B05", "rededge2": "B06", "rededge3": "B07",
    "nir": "B08", "nir08": "B8A", "swir1": "B11", "swir2": "B12",
}
NATIVE_RESOLUTION = {"blue": 10, "green": 10, "red": 10, "nir": 10,
                     "rededge1": 20, "rededge2": 20, "rededge3": 20, "nir08": 20, "swir1": 20, "swir2": 20}
PRESETS = {
    "all": tuple(BAND_FILES),
    "core": ("blue", "green", "red", "nir", "swir1", "swir2"),
}
DEFAULT_BANDS = PRESETS["all"]
FILE_RESOLUTION = {BAND_FILES[band]: NATIVE_RESOLUTION[band] for band in BAND_FILES}
DAY_BAND = "dayOfYear"           # siempre se escribe: día del año de la escena de la que salió cada píxel
SCORE_BANDS = ("nir", "swir2")   # el NBR que elige el píxel, se lee aunque no se escriba
REGION_BANDS = ("red", "nir", "swir1", "swir2")
EXTRA_BANDS = tuple(band for band in BAND_FILES if band not in REGION_BANDS)


def resolve_bands(names) -> tuple:
    """Nombres de banda y/o presets (all, core) como tupla sin repetidos, en orden de longitud de onda."""
    if isinstance(names, str):
        names = [names]
    chosen = set()
    for name in names:
        if name in PRESETS:
            chosen |= set(PRESETS[name])
        elif name in BAND_FILES:
            chosen.add(name)
        elif name == DAY_BAND:
            continue
        else:
            raise ValueError(f"banda desconocida: {name!r}; use {', '.join(BAND_FILES)} o los grupos "
                             f"{', '.join(PRESETS)}")
    if not chosen:
        raise ValueError("hace falta al menos una banda")
    return tuple(band for band in BAND_FILES if band in chosen)


def read_bands(bands) -> tuple:
    """Bandas a leer por escena: las que se escriben más las que necesita el puntaje del píxel."""
    return tuple(bands) + tuple(band for band in SCORE_BANDS if band not in bands)


def fetch_bands(bands) -> tuple:
    """Archivos de escena a descargar: las bandas que se leen y SCL."""
    return tuple(BAND_FILES[band] for band in read_bands(bands)) + ("SCL",)


def out_bands(bands) -> tuple:
    """Archivos escritos por tile."""
    return tuple(bands) + (DAY_BAND,)
