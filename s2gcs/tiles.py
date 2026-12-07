"""Utilidades de tiles MGRS."""
from __future__ import annotations

import re
from pathlib import Path

COLOMBIA_BOUNDS = (-82, -5, -66, 14)
DEFAULT_TILE_FILE = Path(__file__).resolve().parent.parent / "config" / "colombia_tiles.txt"

_MGRS = re.compile(r"\d{2}[C-HJ-NP-X][A-HJ-NP-Z]{2}")
_PRODUCT_TILE = re.compile(r"_T(\d{2}[A-Z]{3})(?:_|\.|$)")


def normalize_tiles(values) -> list[str]:
    tiles = list(dict.fromkeys(str(value).strip().upper().removeprefix("T") for value in values))
    if not tiles or not all(_MGRS.fullmatch(tile) for tile in tiles):
        raise ValueError("Teselas MGRS inválidas; use nombres como 19NDE, uno por línea.")
    return tiles


def read_tile_file(path) -> list[str]:
    return normalize_tiles(Path(path).read_text().split())


def resolve_tiles(search) -> list[str]:
    if search.tiles:
        return normalize_tiles(search.tiles)
    return read_tile_file(search.tiles_file or DEFAULT_TILE_FILE)


def tile_of(product_id: str) -> str | None:
    match = _PRODUCT_TILE.search(str(product_id))
    return match.group(1) if match else None
