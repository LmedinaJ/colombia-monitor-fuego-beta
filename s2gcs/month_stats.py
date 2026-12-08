"""NBR2_min, AWEInsh_min y BAI_max con escenas diarias, igual que los exporta gee/01_export_monthly_mosaics.js.

En el mosaico mensual son el mínimo (NBR2, AWEInsh) o el máximo (BAI) del índice entre todas las escenas del mes, con la
reflectancia sin truncar y redondeados al paso del int16 exportado. Con escenas diarias se hace lo mismo con las escenas
que haya: con una sola, el valor es el de esa escena; con varias, el mínimo o el máximo entre ellas.
"""
from __future__ import annotations

import numpy as np

MONTH_FEATURES = ("NBR2_min", "AWEInsh_min", "BAI_max")
STAT_BANDS = ("green", "red", "nir", "swir1", "swir2")
_BAI_CAP = 32767       # int16 del mosaico, con factor 10: tope de 3276,7


def scene_indices(green, red, nir, swir1, swir2) -> dict:
    """NBR2, AWEInsh y BAI de una escena, con la clave de la variable mensual que alimentan. Las bandas vienen en
    reflectancia x 100. Donde un índice no se puede calcular da NaN."""
    g, r, n, s1, s2 = (np.asarray(v, dtype="float32") / 100 for v in (green, red, nir, swir1, swir2))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = {"NBR2_min": (s1 - s2) / (s1 + s2),
                  "AWEInsh_min": 4 * (g - s1) - (0.25 * n + 2.75 * s2),
                  "BAI_max": 1 / ((0.1 - r) ** 2 + (0.06 - n) ** 2)}
    return {name: np.where(np.isfinite(value), value, np.nan).astype("float32") for name, value in values.items()}


def combine(current: dict | None, new: dict, ok=None) -> dict:
    """Suma una escena a lo acumulado: mínimo para NBR2 y AWEInsh, máximo para BAI. ok marca los píxeles de la escena
    que cuentan (sin nube, con dato); en los demás se queda lo que había."""
    if ok is not None:
        new = {name: np.where(ok, value, np.nan).astype("float32") for name, value in new.items()}
    if current is None:
        return new
    return {name: (np.fmax if name == "BAI_max" else np.fmin)(current[name], new[name]) for name in new}


def _round_half_away(value):
    return np.sign(value) * np.floor(np.abs(value) + 0.5)


def rounded(name: str, values):
    """El valor con el redondeo del int16 exportado: NBR2 a 1e-4, AWEInsh a 1e-3 y BAI a 0,1 con tope en 3276,7."""
    values = np.asarray(values, dtype="float64")
    if name == "NBR2_min":
        out = _round_half_away(values * 10000) / 10000
    elif name == "AWEInsh_min":
        out = _round_half_away(values * 1000) / 1000
    elif name == "BAI_max":
        out = _round_half_away(np.minimum(values * 10, _BAI_CAP)) / 10
    else:
        raise ValueError(f"{name} no es una variable mensual de mínimo o máximo.")
    return out.astype("float32")
