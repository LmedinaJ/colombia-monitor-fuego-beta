"""Compara los valores de banda de las escenas archivadas con los valores de la tabla de muestras. Solo lectura."""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import numpy as np

from .masks.archive import fetch_scene
from .region_scenes import month_scenes, overlapping_tiles, tile_footprints
from .scene_access import BAND_FILES, EXCLUDE_SCL, SceneArchive, reflectance

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
GEE = "GEE minnbr"           # tablas de muestras: compuesto minnbr de Sentinel-2 desde Earth Engine
SCENES = "run.py scenes"     # archivo en GCS: escenas L2A individuales de Earth Search


def load_polygons(client, gcs_path: str):
    """GeoDataFrame (EPSG:4326) con fire y el polígono de cada fila de un CSV de muestras en GCS."""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import shape
    bucket, name = gcs_path.removeprefix("gs://").split("/", 1)
    table = pd.read_csv(io.BytesIO(client.bucket(bucket).blob(name).download_as_bytes()))
    geometry = [shape(json.loads(text)) for text in table[".geo"]]
    polygons = gpd.GeoDataFrame(table[["fire"]], geometry=geometry, crs=4326)
    periods = table["period"].dropna().astype(str).unique() if "period" in table else []
    if len(periods) == 1:
        polygons.attrs["month"] = periods[0].replace("_", "-")
    return polygons


def polygon_points(raster_path, polygons):
    """Centros de píxel (x, y) de la malla del ráster dentro de los polígonos, en el CRS del ráster."""
    import rasterio
    from rasterio.mask import raster_geometry_mask
    from rasterio.transform import xy
    with rasterio.open(raster_path) as src:
        local = polygons.to_crs(src.crs)
        left, bottom, right, top = src.bounds
        local = local[local.intersects(_box(left, bottom, right, top))]
        if local.empty:
            return np.empty(0), np.empty(0), np.empty(0, dtype=int)
        outside, transform, _ = raster_geometry_mask(src, list(local.geometry), crop=True)
        rows, cols = np.where(~outside)
        xs, ys = xy(transform, rows, cols)
        xs, ys = np.asarray(xs), np.asarray(ys)
        fire = _fire_at(local, xs, ys)
    return xs, ys, fire


def _box(left, bottom, right, top):
    from shapely.geometry import box
    return box(left, bottom, right, top)


def _fire_at(polygons, xs, ys):
    """Valor de fuego del polígono que contiene cada punto (el primero cuando se traslapan)."""
    from shapely import points
    out = np.full(len(xs), -1, dtype=int)
    pts = points(xs, ys)
    for fire, geometry in zip(polygons["fire"], polygons.geometry):
        inside = geometry.contains(pts) & (out < 0)
        out[inside] = int(fire)
    return out


def _sample(path, xs, ys):
    import rasterio
    with rasterio.open(path) as src:
        return np.array([value[0] for value in src.sample(zip(xs, ys), indexes=1)])


def scene_pixels(client, manifest_url: str, polygons, folder, *, min_clear: float = 0.5):
    """DataFrame de los valores de banda (reflectancia x 100) en los píxeles de los polígonos de una escena, solo píxeles despejados.
    None cuando los polígonos están fuera de la escena o tiene menos de min_clear píxeles despejados allí."""
    import pandas as pd
    folder = Path(folder)
    record = json.loads(fetch_scene(client, manifest_url, folder, bands=["SCL"]).read_text())
    xs, ys, fire = polygon_points(record["bands"]["SCL"]["file"], polygons)
    if not len(xs):
        return None
    scl = _sample(record["bands"]["SCL"]["file"], xs, ys)
    clear = ~np.isin(scl, EXCLUDE_SCL)
    if clear.mean() < min_clear:
        return None
    record = json.loads(fetch_scene(client, manifest_url, folder, bands=list(BAND_FILES.values())).read_text())
    data = {"fire": fire[clear]}
    for column, band in BAND_FILES.items():
        dn = _sample(record["bands"][band]["file"], xs[clear], ys[clear])
        data[column] = reflectance(dn, record["calibration"][band])
    frame = pd.DataFrame(data)
    frame["acquisition"] = record["acquisition"]
    frame["product"] = record["product_id"]
    return frame


def scene_values(client, root: str, polygons, workdir, *, month: str | None = None, scenes_per_tile: int = 3,
                 min_clear: float = 0.5, log=print):
    """Valores de banda en los píxeles de los polígonos a partir de las escenas despejadas del mes, en los tiles que se traslapan con los polígonos.
    El mes es el periodo de la tabla de muestras; month solo lo verifica o lo reemplaza cuando la tabla no trae uno."""
    import pandas as pd
    workdir = Path(workdir)
    period = polygons.attrs.get("month")
    if month and period and month != period:
        raise ValueError(f"El mes {month} no coincide con el periodo de las muestras ({period}).")
    month = period or month
    if not month:
        raise ValueError("Las muestras no traen periodo; indique month.")
    log(f"Mes de las muestras: {month}")
    scenes = [scene for scene in month_scenes(client, root, month) if scene["complete"]]
    if not scenes:
        raise ValueError(f"No hay escenas completas en {month}.")
    footprints = tile_footprints(client, root, scenes)
    union = polygons.geometry.union_all() if hasattr(polygons.geometry, "union_all") else polygons.unary_union
    tiles = sorted(overlapping_tiles(footprints, union))
    log(f"Teselas que tocan los polígonos: {tiles or 'ninguna'}")
    archive = SceneArchive(client, root)
    frames = []
    for tile in tiles:
        mine = [scene for scene in scenes if scene["tile"] == tile]
        step = max(len(mine) // (scenes_per_tile * 3), 1)
        kept = 0
        for scene in mine[::step]:
            if kept >= scenes_per_tile:
                break
            folder = workdir / scene["product"]
            try:
                frame = scene_pixels(client, archive.manifest_url(scene), polygons, folder, min_clear=min_clear)
            finally:
                shutil.rmtree(folder, ignore_errors=True)
            log(f"{tile} {scene['day']}: " + (f"{len(frame)} pixeles" if frame is not None else "descartada"))
            if frame is not None:
                frame["tile"], frame["day"] = tile, scene["day"]
                frames.append(frame)
                kept += 1
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["fire", *BAND_FILES])


def compare_ranges(scenes, samples, bands=tuple(BAND_FILES)):
    """Percentiles de cada banda en ambas tablas, separados por fuego. Una fila por banda, clase y fuente."""
    import pandas as pd
    rows = []
    for source, table in ((SCENES, scenes), (GEE, samples)):
        for fire, label in ((None, "all"), (1, "fire"), (0, "no fire")):
            part = table if fire is None else table[table["fire"] == fire]
            for band in bands:
                values = part[band].dropna()
                rows.append(dict(band=band, class_=label, source=source, n=len(values),
                                 **{f"p{p}": round(float(np.percentile(values, p)), 2) if len(values) else np.nan
                                    for p in PERCENTILES}))
    return pd.DataFrame(rows).rename(columns={"class_": "class"}).sort_values(["band", "class", "source"])


def plot_ranges(scenes, samples, bands=tuple(BAND_FILES)):
    """Diagramas de caja por banda, escenas junto a muestras, fuego y no fuego por separado."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    colors = {SCENES: "#1f77b4", GEE: "#ff7f0e"}
    for ax, band in zip(axes.ravel(), bands):
        data, labels, tints = [], [], []
        for fire, label in ((0, "no fire"), (1, "fire")):
            for source, table in ((SCENES, scenes), (GEE, samples)):
                data.append(table.loc[table["fire"] == fire, band].dropna().values)
                labels.append(f"{label}\n{source.replace(' ', chr(10))}")
                tints.append(colors[source])
        box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, tint in zip(box["boxes"], tints):
            patch.set_facecolor(tint)
        ax.set_title(band)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(f"Reflectance x 100: {SCENES} (blue) vs {GEE} (orange)")
    fig.tight_layout()
    return fig
