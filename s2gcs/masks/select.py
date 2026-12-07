"""Elige escenas del archivo: al azar, o las de un tile."""
from __future__ import annotations

import random

from ..audit import scan, scene_issue
from ..config import split_gcs_root


def complete_scenes(client, root: str, *, tiles=None, start_day=None, end_day=None, source=None) -> list[dict]:
    """Escenas en GCS con todos sus archivos, de la más antigua a la más nueva."""
    scenes, _ = scan(client, root, start_day=start_day, end_day=end_day, tiles=tiles)
    bucket, base = split_gcs_root(root)
    found = []
    for (tile, day, scene_source, level, product), files in sorted(scenes.items(), key=lambda e: (e[0][1], e[0][0], e[0][4])):
        if level != "L2A" or (source and scene_source != source) or scene_issue(files):
            continue
        folder = "/".join(filter(None, (base, tile, day, scene_source, level, product)))
        found.append(dict(tile=tile, day=day, source=scene_source, product=product,
                          manifest=f"gs://{bucket}/{folder}/manifest.json"))
    return found


def choose(scenes: list[dict], *, random_count: int | None = None, limit: int | None = None, seed: int | None = None):
    """(escenas elegidas, semilla usada). random_count toma esa cantidad al azar, limit las primeras."""
    if random_count:
        if seed is None:
            seed = random.SystemRandom().randrange(1_000_000)
        picked = random.Random(seed).sample(scenes, min(random_count, len(scenes)))
        return sorted(picked, key=lambda scene: (scene["day"], scene["tile"], scene["product"])), seed
    return (scenes[:limit] if limit else list(scenes)), seed


def describe(*, tiles, random_count, limit, seed, start_day, end_day, available, picked) -> str:
    parts = [f"{picked} de {available} escenas completas"]
    if tiles:
        parts.append("tesela " + ", ".join(tiles))
    if random_count:
        parts.append(f"al azar (semilla {seed})")
    elif limit:
        parts.append(f"las primeras {limit}")
    if start_day or end_day:
        parts.append(f"fechas {start_day or '…'} a {end_day or '…'}")
    return " · ".join(parts)
