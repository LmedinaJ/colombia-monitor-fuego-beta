"""Mosaico minnbr de baja resolución de una región y un mes a partir de las escenas archivadas. Solo lectura.

Lee solo las vistas generales de los COG de las escenas, así que es una mirada rápida y no un producto."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .scene_access import BAND_FILES, EXCLUDE_SCL, SceneArchive, reflectance

BANDS = {name: BAND_FILES[name] for name in ("swir2", "nir", "red")}
DEG_PER_M = 1 / 111320


def preview_grid(geometry, pixel_m: float = 500):
    """(transformación, ancho, alto) de una malla EPSG:4326 sobre los límites de la geometría."""
    from rasterio.transform import from_origin
    left, bottom, right, top = geometry.bounds
    step = pixel_m * DEG_PER_M
    width, height = int(np.ceil((right - left) / step - 1e-9)), int(np.ceil((top - bottom) / step - 1e-9))
    return from_origin(left, top, step, step), width, height


def read_on_grid(path, grid, pixel_m: float = 500, resampling=None):
    """Una banda leída a unos pixel_m desde las vistas generales del COG y colocada en la malla. Ceros donde no tiene datos."""
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    transform, width, height = grid
    with rasterio.open(path) as src:
        factor = max(int(round(pixel_m / abs(src.transform.a))), 1)
        shape = (max(src.height // factor, 1), max(src.width // factor, 1))
        data = src.read(1, out_shape=shape, resampling=Resampling.nearest)
        t = src.transform
        source_transform = Affine(t.a * src.width / shape[1], t.b, t.c, t.d, t.e * src.height / shape[0], t.f)
        out = np.zeros((height, width), dtype=data.dtype)
        reproject(data, out, src_transform=source_transform, src_crs=src.crs, dst_transform=transform,
                  dst_crs="EPSG:4326", resampling=resampling or Resampling.nearest)
    return out


def fold_scene(state: dict, arrays: dict, calibration: dict, doy: int) -> None:
    """Agrega una escena al mosaico en state: se conserva el píxel despejado con el menor NBR."""
    clear = ~np.isin(arrays["SCL"], EXCLUDE_SCL)
    swir2 = reflectance(arrays["swir2"], calibration["swir2"])
    nir = reflectance(arrays["nir"], calibration["nir"])
    red = reflectance(arrays["red"], calibration["red"])
    total = nir + swir2
    with np.errstate(divide="ignore", invalid="ignore"):
        score = (1 - (nir - swir2) / total) * 1000
    usable = clear & (total > 0)
    state["count"] += usable
    take = usable & (score > state["score"])
    state["score"][take] = score[take]
    state["doy"][take] = doy
    for name, values in (("swir2", swir2), ("nir", nir), ("red", red)):
        state[name][take] = values[take]


def new_state(grid) -> dict:
    _, width, height = grid
    state = {name: np.full((height, width), np.nan, dtype="float32") for name in ("swir2", "nir", "red")}
    state["score"] = np.full((height, width), -np.inf, dtype="float32")
    state["count"] = np.zeros((height, width), dtype="int16")
    state["doy"] = np.zeros((height, width), dtype="int16")
    return state


def month_preview(client, root: str, scenes: list[dict], geometry, *, pixel_m: float = 500, workers: int = 8,
                  log=print) -> dict:
    """Mosaico de las escenas en una malla gruesa sobre la región. scenes son las filas de region_scenes."""
    from datetime import date
    archive = SceneArchive(client, root)
    grid = preview_grid(geometry, pixel_m)

    def read_scene(scene):
        base = archive.path(scene)
        calibration = {name: archive.calibration(scene)[band] for name, band in BANDS.items()}
        with archive.read_env():
            arrays = {name: read_on_grid(f"{base}/{band}.tif", grid, pixel_m) for name, band in BANDS.items()}
            arrays["SCL"] = read_on_grid(f"{base}/SCL.tif", grid, pixel_m)
        return scene, arrays, calibration

    state = new_state(grid)
    with ThreadPoolExecutor(workers) as pool:
        for number, (scene, arrays, calibration) in enumerate(pool.map(read_scene, scenes), 1):
            fold_scene(state, arrays, calibration, date.fromisoformat(scene["day"]).timetuple().tm_yday)
            if number % 20 == 0 or number == len(scenes):
                log(f"{number}/{len(scenes)} escenas")
    state["grid"] = grid
    state["inside"] = _inside(geometry, grid)
    return state


def _inside(geometry, grid):
    from rasterio.features import geometry_mask
    transform, width, height = grid
    return ~geometry_mask([geometry], out_shape=(height, width), transform=transform)


def coverage(state: dict) -> dict:
    """Proporción de los píxeles de la región con al menos 1, 3 y 5 observaciones despejadas."""
    count = state["count"][state["inside"]]
    return {f">={n}": round(float((count >= n).mean()) * 100, 1) for n in (1, 3, 5)}


def plot_preview(state: dict, geometry, title: str = ""):
    """Mosaico en falso color (swir2, nir, rojo), observaciones despejadas por píxel y día del año."""
    import matplotlib.pyplot as plt
    transform, width, height = state["grid"]
    extent = (transform.c, transform.c + transform.a * width, transform.f + transform.e * height, transform.f)
    inside = state["inside"]
    rgb = np.stack([state[name] for name in ("swir2", "nir", "red")], axis=-1)
    rgb = np.clip((rgb - 3) / (51 - 3), 0, 1) ** (1 / 1.15)
    rgb = np.where(np.isnan(rgb), 0.0, rgb)
    alpha = (inside & (state["count"] > 0)).astype(float)
    count = np.where(inside, state["count"], np.nan)
    doy = np.where(inside & (state["count"] > 0), state["doy"], np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(np.dstack([rgb, alpha]), extent=extent)
    axes[0].set_title("minnbr (swir2, nir, red)")
    image = axes[1].imshow(count, extent=extent, cmap="viridis")
    axes[1].set_title("observaciones despejadas por píxel")
    fig.colorbar(image, ax=axes[1], shrink=0.7)
    image = axes[2].imshow(doy, extent=extent, cmap="turbo")
    axes[2].set_title("día del año")
    fig.colorbar(image, ax=axes[2], shrink=0.7)
    parts = geometry.geoms if hasattr(geometry, "geoms") else [geometry]
    for ax in axes:
        for part in parts:
            x, y = part.exterior.xy
            ax.plot(x, y, color="red", linewidth=0.8)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    stats = coverage(state)
    fig.suptitle(f"{title}  |  region pixels with clear obs: " + ", ".join(f"{k}: {v}%" for k, v in stats.items()))
    fig.tight_layout()
    return fig
