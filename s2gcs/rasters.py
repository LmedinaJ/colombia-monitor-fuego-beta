"""Verificaciones y metadatos de ráster."""
from __future__ import annotations

import math


def check_raster(path) -> None:
    import rasterio
    with rasterio.open(path) as src:
        if src.count != 1 or src.crs is None or src.width < 1 or src.height < 1:
            raise ValueError("El COG recibido no es válido.")


def describe_raster(path) -> dict:
    import rasterio
    with rasterio.open(path) as src:
        return dict(
            crs=str(src.crs), transform=list(src.transform)[:6], shape=[src.height, src.width],
            count=src.count, dtypes=list(src.dtypes), descriptions=list(src.descriptions),
            nodata=["NaN" if value is not None and math.isnan(value) else value
                    for value in src.nodatavals])
