"""Recortes de las escenas diarias alrededor de los polígonos de muestra, para revisarlos. Solo lectura."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .scene_access import BAND_FILES, EXCLUDE_SCL, SceneArchive, reflectance

BANDS = {name: BAND_FILES[name] for name in ("blue", "green", "red", "nir", "swir2")}


def crop_box(bounds, context: float = 4.0, min_side_m: float = 400, max_side_m: float = 3000):
    """Caja cuadrada (izquierda, abajo, derecha, arriba) alrededor de bounds, en las mismas unidades, context veces el tamaño del polígono."""
    left, bottom, right, top = bounds
    side = min(max(context * max(right - left, top - bottom), min_side_m), max_side_m)
    x, y = (left + right) / 2, (bottom + top) / 2
    return x - side / 2, y - side / 2, x + side / 2, y + side / 2


def read_window(path, box, shape=None):
    """Valores de banda dentro de box (CRS del ráster) y la transformación del resultado. shape fija el tamaño de la salida."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    with rasterio.open(path) as src:
        window = from_bounds(*box, transform=src.transform)
        if shape is None:
            window = window.round_offsets().round_lengths()
            shape = (max(int(window.height), 1), max(int(window.width), 1))
        data = src.read(1, window=window, out_shape=shape, boundless=True, fill_value=0,
                        resampling=Resampling.nearest)
        transform = rasterio.transform.from_bounds(*box, shape[1], shape[0])
    return data, transform


def _polygon_in(crs, polygon, cache: dict):
    if crs not in cache:
        import geopandas as gpd
        cache[crs] = gpd.GeoSeries([polygon], crs=4326).to_crs(crs).iloc[0]
    return cache[crs]


_TILE_CRS: dict = {}


def _raster_crs(path, tile=None) -> str:
    """CRS de un ráster. Con un nombre de tile se lee una vez por tile."""
    import rasterio
    if tile in _TILE_CRS:
        return _TILE_CRS[tile]
    with rasterio.open(path) as src:
        crs = str(src.crs)
    if tile is not None:
        _TILE_CRS[tile] = crs
    return crs


def _clear_share(scl, transform, polygon):
    from rasterio.features import geometry_mask
    clear = ~np.isin(scl, EXCLUDE_SCL)
    inside = ~geometry_mask([polygon], out_shape=scl.shape, transform=transform)
    return float(clear.mean()), float(clear[inside].mean()) if inside.any() else float(clear.mean())


def score_scenes(candidates, polygon, base_of, *, context, min_side_m):
    """(puntaje, escena, caja, recorte_despejado, polígono_despejado, polígono en el CRS del ráster) de cada candidata que cubre el polígono."""
    scored = []
    for scene in candidates:
        base = base_of(scene)
        crs = _raster_crs(f"{base}/SCL.tif", scene.get("tile"))
        local = _polygon_in(crs, polygon, {})
        box = crop_box(local.bounds, context, min_side_m)
        scl, transform = read_window(f"{base}/SCL.tif", box)
        if not scl.any():
            continue
        crop_clear, polygon_clear = _clear_share(scl, transform, local)
        scored.append((0.7 * polygon_clear + 0.3 * crop_clear, scene, box, crop_clear, polygon_clear, local))
    return scored


def load_crop(scene, box, local, base_of, calibration_of):
    """Bandas del recorte en reflectancia x 100, más el contorno del polígono en coordenadas de píxel."""
    base = base_of(scene)
    calibration = calibration_of(scene)
    ref, transform = read_window(f"{base}/B04.tif", box)
    out = {}
    for name, band in BANDS.items():
        dn, _ = read_window(f"{base}/{band}.tif", box, shape=ref.shape)
        out[name] = reflectance(dn, calibration[band])
    parts = local.geoms if hasattr(local, "geoms") else [local]
    outline = [np.array([((x - transform.c) / transform.a, (y - transform.f) / transform.e)
                         for x, y in part.exterior.coords]) for part in parts]
    return out, outline


def polygon_series(client, root: str, polygons, scenes, footprints, *, context: float = 4.0, min_side_m: float = 400,
                   min_clear: float = 0.0, max_images: int | None = None, workers: int = 16,
                   log=print) -> list[dict]:
    """Cada escena que cubre cada polígono, en orden de fecha. min_clear descarta las escenas con menos píxeles despejados sobre el
    polígono y max_images conserva solo las más despejadas; por defecto no se descarta nada."""
    archive = SceneArchive(client, root)

    def one(item):
        number, row = item
        polygon = row.geometry
        candidates = [s for s in scenes if footprints.get(s["tile"]) is not None
                      and footprints[s["tile"]].intersects(polygon)]
        images = []
        with archive.read_env():
            scored = score_scenes(candidates, polygon, archive.path, context=context, min_side_m=min_side_m)
            kept = sorted((s for s in scored if s[4] >= min_clear), key=lambda s: -s[0])[:max_images or None]
            kept.sort(key=lambda s: (s[1]["day"], s[1]["tile"], s[1]["product"]))
            for _, scene, box, crop_clear, polygon_clear, local in kept:
                bands, outline = load_crop(scene, box, local, archive.path, archive.calibration)
                images.append(dict(tile=scene["tile"], day=scene["day"], clear_crop=crop_clear,
                                   clear_polygon=polygon_clear, bands=bands, outline=outline))
        return dict(polygon=number, fire=int(row["fire"]), candidates=len(candidates), seen=len(scored), images=images)

    series = []
    with ThreadPoolExecutor(workers) as pool:
        for number, entry in enumerate(pool.map(one, list(polygons.reset_index(drop=True).iterrows())), 1):
            series.append(entry)
            if number % 10 == 0 or number == len(polygons):
                log(f"{number}/{len(polygons)} poligonos")
    return series


def _stack(bands: dict, kind: str):
    if kind == "true":
        rgb = np.stack([bands["red"], bands["green"], bands["blue"]], axis=-1)
        low, high = 0, 15
    else:
        rgb = np.stack([bands["swir2"], bands["nir"], bands["red"]], axis=-1)
        low, high = 3, 51
    return np.clip((rgb - low) / (high - low), 0, 1) ** (1 / 1.15)


def plot_series(series: list[dict], *, fire: int | None = None, kind: str = "false", per_row: int = 6, lines: int = 4,
                out_dir=None, dpi: int = 120):
    """Las escenas de cada polígono lado a lado en orden de fecha, per_row por línea y tantas líneas como haga falta.
    El marco y el contorno son rojos para fuego y verde lima para no fuego. lines es cuántas líneas caben en una página."""
    import matplotlib.pyplot as plt
    from pathlib import Path
    chosen = [entry for entry in series if fire is None or entry["fire"] == fire]
    chosen.sort(key=lambda entry: (entry["fire"], entry["polygon"]))
    blocks = []
    for entry in chosen:
        images = entry["images"]
        if not images:
            blocks.append((entry, [], True))
        for start in range(0, len(images), per_row):
            blocks.append((entry, images[start:start + per_row], start == 0))
    figures = []
    for first in range(0, len(blocks), lines):
        page = blocks[first:first + lines]
        fig, axes = plt.subplots(len(page), per_row, figsize=(3.1 * per_row, 3.5 * len(page)), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for row, (entry, images, opening) in zip(axes, page):
            color = "red" if entry["fire"] else "lime"
            label = f"#{entry['polygon']} {'fire' if entry['fire'] else 'no fire'}"
            if not images:
                row[0].text(0, 0.5, f"{label}: no scene with data ({entry['seen']} of {entry['candidates']} cover it)",
                            fontsize=10, va="center")
                continue
            for ax, image in zip(row, images):
                ax.axis("on")
                ax.imshow(_stack(image["bands"], kind), interpolation="nearest")
                for ring in image["outline"]:
                    ax.plot(ring[:, 0] - 0.5, ring[:, 1] - 0.5, color=color, linewidth=1.0)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color(color)
                    spine.set_linewidth(1.5)
                ax.set_title(f"{image['day']} {image['tile']}\nclear {image['clear_polygon']:.0%}", fontsize=9)
            row[0].set_ylabel(label if opening else f"{label} (cont.)", fontsize=10)
        fig.tight_layout()
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            name = {None: "all", 0: "nofire", 1: "fire"}[fire]
            fig.savefig(Path(out_dir) / f"series_{kind}_{name}_{first // lines + 1:02d}.png", dpi=dpi)
        figures.append(fig)
    return figures
