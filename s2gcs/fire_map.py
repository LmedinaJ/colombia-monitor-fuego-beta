"""Mapa con el fuego clasificado de las escenas diarias."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np

from .rf_export import NAME

RED = (255, 40, 0, 210)
SATELLITE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def map_grid(geometry, max_side: int = 2500):
    """(transform, width, height, bounds) de una malla EPSG:4326 sobre la región. El lado largo tiene max_side píxeles."""
    from rasterio.transform import from_bounds
    west, south, east, north = geometry.bounds
    width_deg, height_deg = east - west, north - south
    if width_deg >= height_deg:
        width, height = max_side, max(int(round(max_side * height_deg / width_deg)), 1)
    else:
        width, height = max(int(round(max_side * width_deg / height_deg)), 1), max_side
    return from_bounds(west, south, east, north, width, height), width, height, (west, south, east, north)


def read_fire(path, grid):
    """El fuego de un resultado (banda fire == 1) sobre la malla del mapa y las hectáreas que cubre."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    transform, width, height, _ = grid
    with rasterio.open(path) as src:
        binary = (src.read(1) == 1).astype("uint8")
        hectares = float(binary.sum()) * abs(src.transform.a * src.transform.e) / 10_000
        out = np.zeros((height, width), dtype="uint8")
        # max conserva el fuego aunque la malla del mapa sea más gruesa que la del resultado
        reproject(binary, out, src_transform=src.transform, src_crs=src.crs, dst_transform=transform,
                  dst_crs="EPSG:4326", resampling=Resampling.max)
    return out.astype(bool), hectares


def fire_layers(files, geometry, max_side: int = 2500) -> dict:
    """Pone todos los resultados sobre una misma malla. Devuelve el fuego de cada escena, el de cualquier fecha
    y el día de la primera detección de cada píxel (0 donde no hubo)."""
    grid = map_grid(geometry, max_side)
    _, width, height, bounds = grid
    scenes = []
    for path in sorted(map(Path, files)):
        fields = NAME.match(path.name)
        if not fields:
            continue
        mask, hectares = read_fire(path, grid)
        scenes.append(dict(day=fields["day"], tile=fields["tile"], file=path.name, mask=mask, fire_ha=round(hectares, 1)))
    scenes.sort(key=lambda s: (s["day"], s["tile"]))
    anywhere = np.zeros((height, width), dtype=bool)
    first = np.zeros((height, width), dtype="int32")
    for scene in scenes:
        ordinal = date.fromisoformat(scene["day"]).toordinal()
        first[scene["mask"] & (first == 0)] = ordinal
        anywhere |= scene["mask"]
    return dict(grid=grid, bounds=bounds, scenes=scenes, anywhere=anywhere, first=first)


def stats_table(layers: dict):
    import pandas as pd
    return pd.DataFrame([dict(day=s["day"], tile=s["tile"], fire_ha=s["fire_ha"], file=s["file"])
                         for s in layers["scenes"]])


def _rgba(mask, color=RED):
    image = np.zeros(mask.shape + (4,), dtype="uint8")
    image[mask] = color
    return image


def first_date_image(first):
    """Colores por fecha de la primera detección. Devuelve la imagen RGBA y las fechas del primer y último día."""
    import matplotlib
    found = first > 0
    image = np.zeros(first.shape + (4,), dtype="uint8")
    if not found.any():
        return image, None, None
    low, high = int(first[found].min()), int(first[found].max())
    scale = (first[found] - low) / max(high - low, 1)
    colors = (matplotlib.colormaps["turbo"](scale) * 255).astype("uint8")
    colors[:, 3] = 220
    image[found] = colors
    return image, date.fromordinal(low).isoformat(), date.fromordinal(high).isoformat()


def fire_map(files, geometry, *, max_side: int = 2500):
    """(mapa de folium, tabla por escena). El mapa tiene las capas: fuego de cualquier fecha, fecha de la primera
    detección y el fuego de cada escena, que se prenden desde el control de capas."""
    import folium
    from shapely.geometry import mapping
    layers = fire_layers(files, geometry, max_side)
    west, south, east, north = layers["bounds"]
    bounds = [[south, west], [north, east]]

    fmap = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=8, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Mapa").add_to(fmap)
    folium.TileLayer(tiles=SATELLITE, attr="Esri", name="Satélite").add_to(fmap)
    folium.GeoJson(mapping(geometry), name="Región",
                   style_function=lambda _: dict(fill=False, color="cyan", weight=2)).add_to(fmap)

    def overlay(image, name, show):
        folium.raster_layers.ImageOverlay(image=image, bounds=bounds, name=name, opacity=1, show=show,
                                          mercator_project=True).add_to(fmap)

    overlay(_rgba(layers["anywhere"]), "Fuego en cualquier fecha", True)
    image, first_day, last_day = first_date_image(layers["first"])
    overlay(image, "Fecha de la primera detección", False)
    for scene in layers["scenes"]:
        overlay(_rgba(scene["mask"]), f"{scene['day']} {scene['tile']} ({scene['fire_ha']:,} ha)", False)
    folium.LayerControl(collapsed=False).add_to(fmap)
    if first_day:
        fmap.get_root().html.add_child(folium.Element(
            '<div style="position:fixed;bottom:25px;left:25px;z-index:9999;background:#fffc;padding:6px 10px;'
            'font-size:12px;border-radius:4px"><b>Primera detección</b><br>'
            '<div style="width:160px;height:10px;background:linear-gradient(to right,#30123b,#4686fb,#1ae4b6,'
            '#a4fc3c,#fabb26,#e4460a,#7a0403)"></div>'
            f'<span>{first_day}</span><span style="float:right">{last_day}</span></div>'))
    fmap.fit_bounds(bounds)
    return fmap, stats_table(layers)
