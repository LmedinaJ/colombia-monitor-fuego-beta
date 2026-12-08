"""Compara las bandas de las muestras de GEE (byte x0,01 de M1) con las de la escena diaria de la que salieron."""
from __future__ import annotations

import datetime as dt

import numpy as np

BANDS = ("green", "red", "nir", "swir1", "swir2")
ROUNDINGS = {"truncar (quantize)": lambda v: np.clip(np.floor(v + 1e-3), 0, 255),
             "redondear": lambda v: np.clip(np.round(v), 0, 255)}
SHIFTS_M = [(dx, dy) for dy in (-10, 0, 10) for dx in (-10, 0, 10)]    # el píxel del punto y sus 8 vecinos de 10 m
CENTER = SHIFTS_M.index((0, 0))


def day_of_year(day: str) -> int:
    return dt.date.fromisoformat(day).timetuple().tm_yday


def candidate_scenes(scenes: list[dict], doy: int, tolerance: int = 1) -> list[dict]:
    """Escenas cuyo día del año está a lo sumo a tolerance días del dayOfYear del mosaico (algunas se guardan bajo el día
    anterior al de su nombre)."""
    return [s for s in scenes if abs(day_of_year(s["day"]) - int(doy)) <= tolerance]


def compare(expected, observed, rounding: str = "truncar (quantize)") -> dict:
    """expected: (n, 5) enteros del CSV. observed: (n, 9, 5) reflectancia x 100 sin truncar de la escena, en el píxel y sus
    vecinos (SHIFTS_M). Coinciden en el centro, o en alguno de los 9 píxeles, cuando las cinco bandas son iguales."""
    expected = np.asarray(expected, dtype="float64")
    cut = ROUNDINGS[rounding](np.asarray(observed, dtype="float64"))
    equal = cut == expected[:, None, :]
    center = equal[:, CENTER, :]
    return dict(
        points=int(len(expected)),
        center_all=float(center.all(axis=1).mean()) if len(expected) else float("nan"),
        neighborhood_all=float(equal.all(axis=2).any(axis=1).mean()) if len(expected) else float("nan"),
        per_band={band: float(center[:, i].mean()) for i, band in enumerate(BANDS)} if len(expected) else {},
        max_abs_diff=float(np.abs(cut[:, CENTER, :] - expected).max()) if len(expected) else float("nan"))
