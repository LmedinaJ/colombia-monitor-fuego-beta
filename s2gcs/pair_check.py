"""Mismo píxel, misma fecha: los valores de muestra minnbr de GEE frente a la escena archivada de la que salieron. Solo lectura."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .scene_access import BAND_FILES, EXCLUDE_SCL, SceneArchive, reflectance


def doy_to_day(year: int, doy) -> str:
    return (date(int(year), 1, 1) + timedelta(days=int(doy) - 1)).isoformat()


def sample_scene(points, scene, base_of, calibration_of):
    """points: DataFrame con lon, lat. Las bandas de la escena (reflectancia x 100) y SCL en esos puntos."""
    import rasterio
    from pyproj import Transformer
    base = base_of(scene)
    calibration = calibration_of(scene)
    out = {}
    with rasterio.open(f"{base}/SCL.tif") as src:
        xs, ys = Transformer.from_crs(4326, src.crs, always_xy=True).transform(points["lon"].values,
                                                                              points["lat"].values)
    coords = list(zip(xs, ys))
    with rasterio.open(f"{base}/SCL.tif") as src:
        out["scl"] = np.array([v[0] for v in src.sample(coords, indexes=1)])
    for name, band in BAND_FILES.items():
        with rasterio.open(f"{base}/{band}.tif") as src:
            dn = np.array([v[0] for v in src.sample(coords, indexes=1)])
        out[name] = reflectance(dn, calibration[band])
    return out


def pair_pixels(client, root: str, gee_df, scenes: list[dict], footprints: dict, *, year: int | None = None,
                max_points: int = 4000, seed: int = 0, log=print):
    """Una fila por píxel de muestra de GEE encontrado en una escena archivada de su dayOfYear: <banda>_gee y <banda>_scene."""
    import pandas as pd
    from shapely import contains_xy
    archive = SceneArchive(client, root)
    year = int(year or gee_df["year"].iloc[0])
    gee = gee_df.dropna(subset=["lon", "lat", "dayOfYear"]).copy()
    if len(gee) > max_points:
        gee = gee.sample(max_points, random_state=seed)
    gee["day"] = [doy_to_day(year, d) for d in gee["dayOfYear"]]

    frames = []
    with archive.read_env():
        for day, part in gee.groupby("day"):
            todo = part
            day_scenes = [s for s in scenes if s["day"] == day]
            if not day_scenes:
                log(f"{day}: {len(part)} pixeles, sin escena en el archivo")
                continue
            for scene in day_scenes:
                area = footprints.get(scene["tile"])
                if area is None or todo.empty:
                    continue
                here = todo[contains_xy(area, todo["lon"].values, todo["lat"].values)]
                if here.empty:
                    continue
                values = sample_scene(here, scene, archive.path, archive.calibration)
                frame = here[["lon", "lat", "fire", "day"]].copy()
                frame["tile"], frame["product"], frame["scl"] = scene["tile"], scene["product"], values["scl"]
                for name in BAND_FILES:
                    frame[f"{name}_gee"] = here[name].values
                    frame[f"{name}_scene"] = values[name]
                frames.append(frame)
                todo = todo.drop(here.index)
                log(f"{day} {scene['tile']}: {len(frame)} pixeles")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pair_summary(pairs, clear_only: bool = True):
    """Por banda: mediana y dispersión de escena menos GEE, correlación y proporción de ceros exactos en la escena."""
    import pandas as pd
    data = pairs[~np.isin(pairs["scl"], EXCLUDE_SCL)] if clear_only else pairs
    rows = []
    for name in BAND_FILES:
        gee, scene = data[f"{name}_gee"].values, data[f"{name}_scene"].values
        diff = scene - gee
        slope = np.polyfit(gee, scene, 1)[0] if len(gee) > 1 else np.nan
        rows.append(dict(band=name, n=len(data), gee_median=np.median(gee), scene_median=np.median(scene),
                         diff_median=np.median(diff), diff_p5=np.percentile(diff, 5),
                         diff_p95=np.percentile(diff, 95), slope=slope,
                         corr=np.corrcoef(gee, scene)[0, 1] if len(gee) > 1 else np.nan,
                         scene_zero_pct=float((scene == 0).mean() * 100)))
    return pd.DataFrame(rows).round(2)


def plot_pairs(pairs, clear_only: bool = True):
    """Escena contra GEE por banda, con la línea 1:1. Cerca de ella significa los mismos valores."""
    import matplotlib.pyplot as plt
    data = pairs[~np.isin(pairs["scl"], EXCLUDE_SCL)] if clear_only else pairs
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, name in zip(axes.ravel(), BAND_FILES):
        x, y = data[f"{name}_gee"], data[f"{name}_scene"]
        high = float(max(x.max(), y.max(), 1))
        ax.hexbin(x, y, gridsize=60, extent=(0, high, 0, high), bins="log", cmap="viridis", mincnt=1)
        ax.plot([0, high], [0, high], color="red", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("GEE minnbr")
        ax.set_ylabel("run.py scene")
    fig.suptitle(f"Same pixel, same date (reflectance x 100). Red line is 1:1. n = {len(data)}")
    fig.tight_layout()
    return fig
