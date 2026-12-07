"""Tamaño de píxel y área. Las escenas se clasifican a 20 m (malla de SCL) salvo que un modelo de 10 m pida la malla de B08."""
from __future__ import annotations

DEFAULT_PIXEL_M = 20


def hectares(pixels, pixel_m: float = DEFAULT_PIXEL_M) -> float:
    return float(pixels) * pixel_m ** 2 / 10_000
