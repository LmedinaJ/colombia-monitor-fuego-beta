"""Compone las mismas ventanas con ambos métodos de warp: mide el tiempo de cada uno y compara los píxeles que escriben."""
from __future__ import annotations

import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .bands import DEFAULT_BANDS, out_bands, resolve_bands
from .compose import COMPOSERS
from .grid import blocks
from .tile import tile_window
from .timing import TIMINGS, format_timings

BACKENDS = ("gdal", "index")


def compare_backends(scenes, *, mask_classes, bands=DEFAULT_BANDS, method: str = "minnbr", window: int = 1024,
                     workers: int = 2, crop=None, group: int | None = None, log=print) -> dict:
    """Corre cada ventana del tile (o del recorte) con cada método y compara lo que escriben.
    Las ventanas van en grupos: cada grupo se compone con un método, luego con el otro, se compara y se descarta, así que
    la memoria guarda un grupo a la vez por grande que sea el tile. La primera ventana se compone una vez con cada
    método antes de arrancar el reloj, para que las cachés de archivo estén calientes en ambos. No se escribe nada."""
    bands = resolve_bands(bands)
    compose = COMPOSERS[method]
    workers = workers or min(64, os.cpu_count() or 1)
    group = group or max(1, workers * 2)
    full = tile_window(scenes)
    area = full
    if crop:
        row, col, size = crop
        area = full.sub(row, col, min(size, full.height - row), min(size, full.width - col))
    todo = list(blocks(area, window))
    for name in BACKENDS:
        compose(scenes, todo[0], mask_classes, bands, name)
    names = out_bands(bands)
    seconds = dict.fromkeys(BACKENDS, 0.0)
    steps = {name: defaultdict(float) for name in BACKENDS}
    counts = {name: defaultdict(int) for name in BACKENDS}
    different = dict.fromkeys(names, 0)
    largest = dict.fromkeys(names, 0)
    pixels = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(todo), group):
            items = todo[start:start + group]
            arrays = {}
            for name in BACKENDS:
                TIMINGS.reset()
                began = time.perf_counter()
                arrays[name] = list(pool.map(lambda item: compose(scenes, item, mask_classes, bands, name), items))
                seconds[name] += time.perf_counter() - began
                snapshot = TIMINGS.snapshot()
                for step, value in snapshot["seconds"].items():
                    steps[name][step] += value
                for step, value in snapshot["counts"].items():
                    counts[name][step] += value
            for reference, other in zip(arrays["gdal"], arrays["index"]):
                pixels += reference[0].size
                for index, band in enumerate(names):
                    moved = reference[index] != other[index]
                    different[band] += int(moved.sum())
                    if moved.any():
                        gap = np.abs(reference[index].astype("int32") - other[index].astype("int32"))
                        largest[band] = max(largest[band], int(gap.max()))
            log(f"comparación: ventanas {min(start + group, len(todo))}/{len(todo)}")
    return dict(
        windows=len(todo), workers=workers, pixels=pixels, bands=list(names),
        **{name: dict(seconds=round(seconds[name], 2),
                      timings=dict(seconds={step: round(value, 2) for step, value in steps[name].items()},
                                   counts=dict(counts[name]))) for name in BACKENDS},
        speedup=round(seconds["gdal"] / max(seconds["index"], 1e-9), 2),
        different_pct={band: round(100 * count / pixels, 4) for band, count in different.items()},
        max_abs_diff=largest)


def format_comparison(result: dict) -> str:
    lines = [f"comparación de warp · {result['windows']} ventanas · {result['workers']} hilos · "
             f"{result['pixels'] / 1e6:.1f} M píxeles"]
    for name in BACKENDS:
        run = result[name]
        lines.append(f"  {name:<5} {run['seconds']:>7.1f} s · " + format_timings(run["timings"], run["seconds"]))
    lines.append(f"  velocidad de index frente a gdal: {result['speedup']:.2f}× (más de 1 = index es más rápido)")
    worst = max(result["different_pct"].values())
    lines.append(f"  píxeles distintos: máximo {worst:.4f}% por banda, diferencia mayor "
                 f"{max(result['max_abs_diff'].values())} DN")
    detail = ", ".join(f"{band} {pct:.4f}%" for band, pct in result["different_pct"].items())
    lines.append(f"  por banda: {detail}")
    return "\n".join(lines)
