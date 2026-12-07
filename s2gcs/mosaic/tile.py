"""Compuesto de un tile y un mes en archivos de chunk locales."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from .bands import DEFAULT_BANDS, NATIVE_RESOLUTION, out_bands, resolve_bands
from .compose import COMPOSERS, NODATA
from .timing import TIMINGS
from .grid import PIXEL, GridWindow, blocks, window_for_bounds
from .outputs import TileFiles, chunk_name
from .grid import tile_number


def tile_window(scenes) -> GridWindow:
    """Ventana de malla que cubre todas las escenas del tile."""
    bounds = [scene.bounds for scene in scenes]
    return window_for_bounds((min(b[0] for b in bounds), min(b[1] for b in bounds),
                              max(b[2] for b in bounds), max(b[3] for b in bounds)))


def compose_tile(scenes, folder, *, tile: str, month: str, method: str, mask_classes, country: str = "colombia",
                 window: int = 1024, workers: int = 2, compression: str = "deflate", crop=None,
                 bands=DEFAULT_BANDS, warp: str = "gdal", log=print) -> dict:
    """Escribe los archivos de chunk de un tile, uno por banda y dayOfYear. crop = (fila, col, tamaño) en píxeles de la ventana del tile, para pruebas."""
    started = time.perf_counter()
    TIMINGS.reset()
    workers = workers or min(64, os.cpu_count() or 1)
    bands = resolve_bands(bands)
    full = tile_window(scenes)
    area = full
    if crop:
        row, col, size = crop
        area = full.sub(row, col, min(size, full.height - row), min(size, full.width - col))
    names = {band: chunk_name(country, method, band, month, tile_number(tile)) for band in out_bands(bands)}
    tags = dict(method=method, mask_classes=json.dumps(sorted(mask_classes)), tile=tile, month=month,
                bands=json.dumps(list(bands)), warp=warp, scenes=len(scenes), resampling="nearest", pixel_degrees=PIXEL,
                note="reflectancia = valor * 0.0001; dayOfYear no tiene escala; nodata -32768")
    compose = COMPOSERS[method]
    todo = list(blocks(area, window))
    files = TileFiles(folder, names, area, compression, tags)
    valid = 0
    ok = False
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            batch = max(1, workers * 2)
            for start in range(0, len(todo), batch):
                group = todo[start:start + batch]
                results = list(pool.map(lambda item: compose(scenes, item, mask_classes, bands, warp), group))
                for item, array in zip(group, results):
                    with TIMINGS.measure("write"):
                        files.write(item, array)
                    valid += int((array[0] != NODATA).sum())
                log(f"{tile}: ventanas {min(start + batch, len(todo))}/{len(todo)}")
        ok = True
    finally:
        final = files.close(ok)
    total = area.height * area.width
    return dict(files={band: str(path) for band, path in final.items()}, bands=list(bands), warp=warp,
                native_resolution_m={band: NATIVE_RESOLUTION[band] for band in bands},
                area=vars(area), tile_window=vars(full),
                valid_pixels=valid, total_pixels=total, valid_pct=round(valid / total * 100, 2),
                seconds=round(time.perf_counter() - started, 2), timings=TIMINGS.snapshot(), windows=len(todo),
                scenes=[dict(product_id=s.product_id, acquisition=s.acquisition) for s in scenes])
