"""Una región recortada de los compuestos de tile, con el formato del canvas de entrenamiento del otro pipeline.

Bandas (float32, reflectancia 0-1, NaN donde no hay nada): red nir swir1 swir2 NDVI NBR nbr month time
scene_index, y luego cualquier banda espectral extra pedida (blue green rededge1 rededge2 rededge3 nir08). nbr es int16(-1000 * (NBR + 1)) como flotante y
time son los días desde 1970-01-01. El archivo y su .json son lo que el canvas toma como MOSAIC_PATH.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .bands import BAND_FILES, DAY_BAND, EXTRA_BANDS, REGION_BANDS
from .compose import NODATA, REFLECTANCE_SCALE, nbr_score

COMPOSITE_BANDS = ("red", "nir", "swir1", "swir2", "NDVI", "NBR", "nbr", "month", "time", "scene_index")
ASSET_NAMES = {"red": "red", "nir": "nir", "swir1": "swir16", "swir2": "swir22", "blue": "blue", "green": "green",
               "rededge1": "rededge1", "rededge2": "rededge2", "rededge3": "rededge3", "nir08": "nir08"}
EPOCH = date(1970, 1, 1)


def observation_names(extras=()) -> tuple:
    """Filas de una observación: las bandas que necesita el archivo de la región, las extras y dayOfYear al final."""
    return (*REGION_BANDS, *extras, DAY_BAND)


def chunk_files(folder) -> dict:
    """{número de tile: {banda: ruta}} para los archivos de chunk en una carpeta. Solo los tiles con las bandas que necesita la región."""
    found = {}
    for path in sorted(Path(folder).glob("image_*_fire_sentinel2_*.tif")):
        stem = path.stem
        number = stem.rsplit("_", 1)[1]
        for band in (*BAND_FILES, DAY_BAND):
            if f"_{band}_" in stem:
                found.setdefault(number, {})[band] = path
                break
    needed = set(observation_names())
    return {number: bands for number, bands in found.items() if needed <= set(bands)}


def _warp_chunk(path, transform, crs, shape) -> np.ndarray:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    out = np.full(shape, NODATA, dtype="int16")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), out, dst_transform=transform, dst_crs=crs, src_nodata=NODATA,
                  dst_nodata=NODATA, resampling=Resampling.nearest)
    return out


def best_observation(chunks: dict, bounds_of: dict, transform, crs, shape, window_bounds, extras=()) -> np.ndarray:
    """(n, h, w) int16 DN y día del año, filas como observation_names(extras): por píxel el compuesto de tile
    con el menor NBR."""
    names = observation_names(extras)
    nir, swir2 = names.index("nir"), names.index("swir2")
    best = np.full(shape, -1, dtype="int32")
    out = np.full((len(names),) + tuple(shape), NODATA, dtype="int16")
    for number, bands in chunks.items():
        west, south, east, north = bounds_of[number]
        if not (west < window_bounds[2] and east > window_bounds[0] and south < window_bounds[3] and north > window_bounds[1]):
            continue
        layers = np.stack([_warp_chunk(bands[name], transform, crs, shape) for name in names])
        valid = (layers != NODATA).all(axis=0)
        score, usable = nbr_score(layers[nir].astype("float32") * REFLECTANCE_SCALE,
                                  layers[swir2].astype("float32") * REFLECTANCE_SCALE)
        take = valid & usable & (score > best)
        if take.any():
            best[take] = score[take]
            out[:, take] = layers[:, take]
    return out


def to_composite(observation: np.ndarray, year: int, extras=()) -> np.ndarray:
    """Bandas float32 en el orden de COMPOSITE_BANDS más las extras, NaN donde el píxel no tiene datos.
    Las filas de observation siguen observation_names(extras)."""
    names = observation_names(extras)
    doy = observation[names.index(DAY_BAND)]
    valid = doy != NODATA
    reflectance = {name: np.where(valid, observation[i].astype("float32") * REFLECTANCE_SCALE, np.nan).astype("float32")
                   for i, name in enumerate(names) if name != DAY_BAND}
    with np.errstate(invalid="ignore", divide="ignore"):
        nbr = (reflectance["nir"] - reflectance["swir2"]) / (reflectance["nir"] + reflectance["swir2"])
        ndvi = (reflectance["nir"] - reflectance["red"]) / (reflectance["nir"] + reflectance["red"])
    quality = np.trunc(-1000 * (nbr + 1)).astype("float32")
    first = date(year, 1, 1) - EPOCH
    days = np.where(valid, doy.astype("float32") + (first.days - 1), np.nan).astype("float32")
    month = np.full(doy.shape, np.nan, dtype="float32")
    for value in np.unique(doy[valid]):
        month[doy == value] = (date(year, 1, 1) + timedelta(days=int(value) - 1)).month
    layers = [reflectance["red"], reflectance["nir"], reflectance["swir1"], reflectance["swir2"], ndvi.astype("float32"),
              nbr.astype("float32"), quality, month, days, np.full(doy.shape, np.nan, dtype="float32")]
    layers += [reflectance[name] for name in extras]
    return np.stack(layers)


def build_region_composite(chunks: dict, region_utm, crs, *, out_dir, month: str, region_id, source: str = "earth-search",
                           resolution_m: float = 20, extras=(), block: int = 512, workers: int = 2,
                           parameters: dict | None = None, tiles=None, log=print) -> dict:
    """Escribe fire_quality_mosaic.tif y .json en out_dir a partir de archivos de chunk {número: {banda: ruta}}.
    region_utm es la geometría de la región en crs, un CRS proyectado en metros."""
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.shutil import copy as copy_raster
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window

    started = time.perf_counter()
    if not chunks:
        raise ValueError("No hay chunks del mosaico para esta región y mes.")
    unknown = set(extras) - set(EXTRA_BANDS)
    if unknown:
        raise ValueError(f"Bandas extra no disponibles en el mosaico: {sorted(unknown)}")
    absent = {number: sorted(set(observation_names(extras)) - set(files)) for number, files in chunks.items()
              if set(observation_names(extras)) - set(files)}
    if absent:
        raise ValueError(f"Las teselas {sorted(absent)} no traen las bandas pedidas ({sorted(set().union(*absent.values()))}); "
                         "recomponga esas teselas con esas bandas (mosaic.bands).")
    crs = rasterio.crs.CRS.from_user_input(crs)
    if not crs.is_projected:
        raise ValueError("El mosaico de la región necesita un CRS proyectado en metros.")
    year = int(month[:4])
    first = date.fromisoformat(month + "-01")
    end = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
    west, south, east, north = region_utm.bounds
    west, south = np.floor(west / resolution_m) * resolution_m, np.floor(south / resolution_m) * resolution_m
    east, north = np.ceil(east / resolution_m) * resolution_m, np.ceil(north / resolution_m) * resolution_m
    width, height = int(round((east - west) / resolution_m)), int(round((north - south) / resolution_m))
    transform = from_origin(west, north, resolution_m, resolution_m)
    bands = (*COMPOSITE_BANDS, *extras)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    estimated = width * height * len(bands) * 4
    free = shutil.disk_usage(out_dir).free
    if estimated * 2.5 > free:
        raise ValueError(f"Con {resolution_m:g} m hacen falta unos {estimated * 2.5 / 1e9:.1f} GB y hay {free / 1e9:.1f} GB "
                         "libres; use una resolución mayor o más disco.")
    log(f"Cuadrícula {width} × {height} px a {resolution_m:g} m, {len(bands)} bandas, ~{estimated / 1e9:.1f} GB sin comprimir")

    bounds_of = {}
    for number, files in chunks.items():
        with rasterio.open(files["red"]) as src:
            bounds_of[number] = transform_bounds(src.crs, crs, *src.bounds, densify_pts=21)
    work, final = out_dir / "fire_quality_mosaic.work.tif", out_dir / "fire_quality_mosaic.tif"
    partial, meta_path = out_dir / "fire_quality_mosaic.partial.tif", out_dir / "fire_quality_mosaic.json"
    windows = [Window(col, row, min(block, width - col), min(block, height - row))
               for row in range(0, height, block) for col in range(0, width, block)]

    def work_on(window):
        win_transform = rasterio.windows.transform(window, transform)
        shape = (int(window.height), int(window.width))
        window_bounds = rasterio.windows.bounds(window, transform)
        inside = ~geometry_mask([region_utm], out_shape=shape, transform=win_transform)
        if not inside.any():
            return window, None, 0
        observation = best_observation(chunks, bounds_of, win_transform, crs, shape, window_bounds, extras)
        observation[:, ~inside] = NODATA
        layers = to_composite(observation, year, extras)
        return window, layers, int((observation[-1] != NODATA).sum())

    valid_pixels = 0
    try:
        with rasterio.open(work, "w", driver="GTiff", width=width, height=height, count=len(bands), crs=crs,
                           transform=transform, dtype="float32", nodata=float("nan"), tiled=True, blockxsize=block,
                           blockysize=block, compress="deflate", predictor=3, BIGTIFF="IF_SAFER",
                           NUM_THREADS="ALL_CPUS") as dst:
            dst.descriptions = bands
            dst.update_tags(quality="int16(-1000 * (NBR + 1))", region_id=str(region_id))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                step = max(1, workers * 2)
                for index in range(0, len(windows), step):
                    for window, layers, count in pool.map(work_on, windows[index:index + step]):
                        if layers is not None:
                            dst.write(layers, window=window)
                            valid_pixels += count
                    log(f"Región: ventanas {min(index + step, len(windows))}/{len(windows)}")
        if not valid_pixels:
            raise ValueError("La región no tiene píxeles con dato en los chunks disponibles.")
        copy_raster(work, partial, driver="COG", COMPRESS="DEFLATE", PREDICTOR="FLOATING_POINT", BLOCKSIZE=512,
                    BIGTIFF="IF_SAFER", OVERVIEW_RESAMPLING="NEAREST", NUM_THREADS="ALL_CPUS")
        partial.replace(final)
    finally:
        work.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    metadata = {
        "status": "complete", "region_id": region_id, "start_date": first.isoformat(), "end_date": end.isoformat(),
        "crs": str(crs), "resolution_m": resolution_m, "shape": [height, width], "bands": list(bands),
        "spectral_bands": ["red", "nir", "swir1", "swir2", *extras], "NBR": "(nir - swir2) / (nir + swir2)",
        "NDVI": "(nir - red) / (nir + red)", "quality": "int16(-1000 * (NBR + 1))",
        "source": source, "origin": "s2gcs monthly tile composites", "composite_method": "minnbr",
        "selection": "Mínimo NBR por píxel; todas las bandas proceden de la misma observación.",
        "resampling": "nearest", "time_units": "Días desde 1970-01-01 (UTC)",
        "scene_index": "no disponible: el mosaico mensual no guarda el índice de escena",
        "workflow_parameters": {"download_bands": [ASSET_NAMES[name] for name in ("red", "nir", "swir1", "swir2", *extras)],
                                **(parameters or {})},
        "tiles": sorted(chunks) if tiles is None else list(tiles), "valid_pixels": valid_pixels,
        "grid_transform": list(transform)[:6], "path": str(final),
        "created_utc": datetime.now(timezone.utc).isoformat(), "seconds": round(time.perf_counter() - started, 1)}
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return dict(path=str(final), metadata=str(meta_path), valid_pixels=valid_pixels, shape=(height, width),
                seconds=metadata["seconds"])
