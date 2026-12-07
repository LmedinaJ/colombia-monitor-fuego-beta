"""Mapa de las regiones de monitoreo con la elegida y sus tiles."""
from __future__ import annotations


def plot_regions(regions, region_id, footprints=None, tiles=None, id_field: str = "region",
                 name_field: str = "region_nam", figsize=(9, 9)):
    """Todas las regiones en gris, la elegida en rojo y, si se dan, las huellas de esos tiles."""
    import matplotlib.pyplot as plt
    regions = regions.to_crs(4326)
    selected = regions[regions[id_field].astype(float) == float(region_id)]
    fig, ax = plt.subplots(figsize=figsize)
    regions.plot(ax=ax, facecolor="#eeeeee", edgecolor="#888888", linewidth=0.6)
    for _, row in regions.iterrows():
        point = row.geometry.representative_point()
        ax.annotate(f"{int(row[id_field]):02d}", (point.x, point.y), ha="center", fontsize=8, color="#555555")
    for tile in sorted(tiles or []):
        area = (footprints or {}).get(tile)
        if area is None:
            continue
        x, y = area.exterior.xy if area.geom_type == "Polygon" else area.convex_hull.exterior.xy
        ax.plot(x, y, color="#1f77b4", linewidth=0.8, linestyle="--")
        ax.annotate(tile, (area.centroid.x, area.centroid.y), ha="center", fontsize=7, color="#1f77b4")
    selected.plot(ax=ax, facecolor="#ff000033", edgecolor="#d62728", linewidth=2)
    name = selected.iloc[0][name_field] if len(selected) else region_id
    ax.set_title(f"Region {region_id}: {name}")
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_aspect("equal")
    return fig, ax
