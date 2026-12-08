"""NDVI_12m_pre, NBR_12m_pre, MIRBI_12m_pre, MIRBI_3m_pre y NBR_3m_pre leídos de los mosaicos mensuales de GCS.

En el entrenamiento (gee/02_samples_fromMosaic.js, v3) son la mediana de los índices de los 12 mosaicos mensuales anteriores
al primer día del mes de la muestra, y la de los 3 últimos. Aquí se leen esos mismos mosaicos, ya exportados como COG
(MINNBR/<AAAA_MM>/COG/image_..._<banda>_<AAAA_MM>_cog.tif), sobre la malla de la escena que se clasifica. Las bandas están
en reflectancia % como byte, igual que cuando se calcularon en GEE; el píxel sin dato tiene dayOfYear = 0.
"""
from __future__ import annotations

import contextlib
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WINDOW_FEATURES = ("NDVI_12m_pre", "NBR_12m_pre", "MIRBI_12m_pre", "MIRBI_3m_pre", "NBR_3m_pre")
BANDS = ("dayOfYear", "red", "nir", "swir1", "swir2")        # lo que hace falta de cada mes
_BAND_FILE = re.compile(r"_(?:minnbr|median)_(.+)_\d{4}_\d{2}_cog\.tif$", re.IGNORECASE)


def previous_months(month: str, count: int = 12) -> list[str]:
    """Los count meses anteriores a month (AAAA-MM), del más antiguo al más reciente."""
    year, number = int(month[:4]), int(month[5:7])
    out = []
    for back in range(count, 0, -1):
        index = year * 12 + number - 1 - back
        out.append(f"{index // 12}-{index % 12 + 1:02d}")
    return out


def gcs_locator(client, root: str, method: str = "MINNBR"):
    """Función (mes, banda) -> ruta GDAL del COG mensual en GCS, o None si ese mes o esa banda no está. root es la carpeta
    MONTHLY (la que tiene MINNBR/ dentro). Lista cada mes una sola vez."""
    from .config import split_gcs_root
    bucket, base = split_gcs_root(root)
    cache: dict = {}

    def locate(month: str, band: str):
        if month not in cache:
            prefix = "/".join(filter(None, (base, method.upper(), month.replace("-", "_"), "COG"))) + "/"
            found = {}
            for blob in client.list_blobs(bucket, prefix=prefix):
                match = _BAND_FILE.search(blob.name)
                if match:
                    found[match.group(1).lower()] = f"/vsigs/{bucket}/{blob.name}"
            cache[month] = found
        return cache[month].get(band.lower())

    return locate


def months_status(locate, month: str) -> list[dict]:
    """Por cada uno de los 12 meses anteriores: qué bandas de las que hacen falta están."""
    rows = []
    for item in previous_months(month):
        have = [band for band in BANDS if locate(item, band)]
        rows.append(dict(mes=item, estado="completo" if len(have) == len(BANDS) else "falta" if not have else "parcial",
                         faltan=[band for band in BANDS if band not in have]))
    return rows


def _index_values(bands: dict):
    """NDVI, NBR y MIRBI de un mes a partir de las bandas en reflectancia % (byte). NaN donde el mes no tiene dato."""
    red, nir, swir1, swir2 = (bands[name] / 100 for name in ("red", "nir", "swir1", "swir2"))
    valid = bands["dayOfYear"] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = dict(NDVI=(nir - red) / (nir + red), NBR=(nir - swir2) / (nir + swir2),
                   MIRBI=10 * swir2 - 9.8 * swir1 + 2)
    return {name: np.where(valid & np.isfinite(values), values, np.nan).astype("float32") for name, values in out.items()}


MEDIANS = ("estandar", "inferior", "superior")


def _median(stack, convention: str = "estandar"):
    """Mediana por píxel ignorando los meses sin dato; NaN si ninguno tiene. Siempre es una mediana. Con una cantidad par de meses
    hay dos valores en el medio: "estandar" toma el punto medio entre los dos (la mediana de siempre), "inferior" el menor de los
    dos y "superior" el mayor. Cuál usa GEE se ve con verificar_ventanas_colab.py."""
    if convention not in MEDIANS:
        raise ValueError(f"La mediana debe ser una de {MEDIANS}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if convention == "estandar":
            return np.nanmedian(stack, axis=0).astype("float32")
    count = np.sum(~np.isnan(stack), axis=0)
    ordered = np.sort(stack, axis=0)
    index = np.maximum((count - 1) // 2 if convention == "inferior" else count // 2, 0)
    picked = np.take_along_axis(ordered, index[None], axis=0)[0]
    return np.where(count == 0, np.nan, picked).astype("float32")


class MonthWindows:
    """Las cinco variables de ventana de un mes, leídas de los mosaicos mensuales anteriores. Se calculan por franjas de la
    malla de la escena y se guardan en cache_dir, así las escenas del mismo tile y mes no vuelven a leer los 60 archivos.

    locate: función (mes, banda) -> ruta del COG (ver gcs_locator). env: función que devuelve el contexto de rasterio con las
    credenciales (SceneArchive.read_env); cada hilo de lectura abre el suyo. median: forma de la mediana (ver _median); la
    cache no la distingue, así que cambia cache_dir si la cambias."""

    def __init__(self, locate, month: str, *, cache_dir=None, env=None, workers: int = 6, chunk_rows: int = 128,
                 median: str = "estandar"):
        self.locate, self.month, self.median = locate, month, median
        self.cache_dir = Path(cache_dir) / month if cache_dir else None
        self.env = env or contextlib.nullcontext
        self.workers, self.chunk_rows = workers, chunk_rows
        self.months = previous_months(month)
        self.missing: set = set()          # meses a los que les falta alguna banda: cuentan como sin dato
        self.reads = 0                     # lecturas de COG hechas (para ver que la cache funciona)

    # --- lectura de un archivo en las coordenadas de la franja ---
    def _gather(self, path, lon, lat):
        import rasterio
        from rasterio.windows import Window
        with self.env():
            with rasterio.open(path) as src:
                T = src.transform
                cols = np.floor((lon - T.c) / T.a).astype("int64")
                rows = np.floor((lat - T.f) / T.e).astype("int64")
                ok = (cols >= 0) & (cols < src.width) & (rows >= 0) & (rows < src.height)
                out = np.full(lon.shape, np.nan, dtype="float32")
                if ok.any():
                    c0, c1, r0, r1 = cols[ok].min(), cols[ok].max() + 1, rows[ok].min(), rows[ok].max() + 1
                    data = src.read(1, window=Window(int(c0), int(r0), int(c1 - c0), int(r1 - r0))).astype("float32")
                    out[ok] = data[rows[ok] - r0, cols[ok] - c0]
                    if src.nodata is not None:
                        out[out == src.nodata] = np.nan
        self.reads += 1
        return out

    def _month_bands(self, month, lon, lat):
        paths = {band: self.locate(month, band) for band in BANDS}
        if not all(paths.values()):
            self.missing.add(month)
            return None
        with ThreadPoolExecutor(min(self.workers, len(BANDS))) as pool:
            arrays = list(pool.map(lambda band: self._gather(paths[band], lon, lat), BANDS))
        bands = dict(zip(BANDS, arrays))
        # un píxel sin dato en cualquier banda deja el mes sin dato en ese píxel
        bands["dayOfYear"] = np.where(np.isnan(np.stack(arrays)).any(axis=0), 0, bands["dayOfYear"])
        return bands

    def _chunk(self, transform, rows, width, crs, row0):
        from pyproj import Transformer
        xs = transform.c + (np.arange(width) + 0.5) * transform.a
        ys = transform.f + (np.arange(row0, row0 + rows) + 0.5) * transform.e
        x, y = np.meshgrid(xs, ys)
        if crs is not None and str(crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
            lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x.ravel(), y.ravel())
            lon, lat = np.asarray(lon).reshape(x.shape), np.asarray(lat).reshape(y.shape)
        else:
            lon, lat = x, y
        series = {"NDVI": [], "NBR": [], "MIRBI": []}
        for month in self.months:
            bands = self._month_bands(month, lon, lat)
            if bands is None:
                for name in series:
                    series[name].append(np.full(lon.shape, np.nan, dtype="float32"))
                continue
            for name, values in _index_values(bands).items():
                series[name].append(values)
        stacks = {name: np.stack(values) for name, values in series.items()}
        med = self.median
        return dict(
            NDVI_12m_pre=_median(stacks["NDVI"], med), NBR_12m_pre=_median(stacks["NBR"], med),
            MIRBI_12m_pre=_median(stacks["MIRBI"], med), MIRBI_3m_pre=_median(stacks["MIRBI"][-3:], med),
            NBR_3m_pre=_median(stacks["NBR"][-3:], med))

    def strip(self, key: str, transform, rows: int, width: int, crs=None) -> dict:
        """Las cinco variables sobre una franja de rows x width píxeles cuyo origen es transform (el de la franja, en el CRS
        de la escena). key identifica la franja en la cache."""
        file = self.cache_dir / f"{key}.npz" if self.cache_dir else None
        if file is not None and file.is_file():
            with np.load(file) as saved:
                return {name: saved[name] for name in WINDOW_FEATURES}
        parts = [self._chunk(transform, min(self.chunk_rows, rows - start), width, crs, start)
                 for start in range(0, rows, self.chunk_rows)]
        out = {name: np.concatenate([part[name] for part in parts], axis=0) for name in WINDOW_FEATURES}
        if file is not None:
            file.parent.mkdir(parents=True, exist_ok=True)
            temporary = file.with_suffix(".tmp.npz")
            np.savez(temporary, **out)
            temporary.replace(file)
        return out
