"""Máscara a partir de la capa de clasificación de escena de Sentinel-2."""
from __future__ import annotations

import numpy as np

from .inputs import SceneBands, Window10

NO_DATA = 255
NAME = "scl"
CLASS_NAMES = {0: "sin datos", 1: "saturado", 2: "oscuro", 3: "sombra", 4: "vegetación", 5: "no vegetado",
               6: "agua", 7: "sin clasificar", 8: "nube media", 9: "nube alta", 10: "cirro", 11: "nieve"}


def clear_mask(scl: np.ndarray, exclude) -> np.ndarray:
    """1 retained, 0 excluded, 255 no data."""
    out = (~np.isin(scl, list(exclude))).astype("uint8")
    out[scl == 0] = NO_DATA
    return out


def run(scene: SceneBands, window: Window10, exclude) -> dict:
    return dict(clear=clear_mask(scene.read_dn("SCL", window, "nearest"), exclude))


def class_percentages(scl: np.ndarray) -> dict:
    """Proporción de la ventana en cada clase SCL, en porcentaje."""
    counts = np.bincount(scl.ravel(), minlength=len(CLASS_NAMES))[:len(CLASS_NAMES)]
    return {int(code): round(float(count) / scl.size * 100, 3) for code, count in enumerate(counts)}
