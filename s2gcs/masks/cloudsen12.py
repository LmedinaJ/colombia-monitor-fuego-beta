"""Modelo CloudSEN12 L2A (paquete cloudsen12_models)."""
from __future__ import annotations

import numpy as np

from ..stac import SPECTRAL_BANDS
from .devices import resolve_device
from .inputs import SceneBands, Window10, iter_blocks
from .timing import track

NAME = "cloudsen12"
MODEL = "cloudsen12l2a"
NO_DATA = 255
CLASSES = ("clear", "thick cloud", "thin cloud", "cloud shadow")


def load_model(weights_dir: str, device: str = "auto"):
    """Modelo en el dispositivo. Su lista de bandas debe coincidir con el orden en que las lee el pipeline."""
    from cloudsen12_models import cloudsen12
    chosen = resolve_device(device)
    model = cloudsen12.load_model_by_name(MODEL, weights_folder=str(weights_dir), device=chosen)
    if list(model.bands) != list(SPECTRAL_BANDS):
        raise ValueError(f"El modelo espera las bandas {list(model.bands)}, no {list(SPECTRAL_BANDS)}.")
    return model, str(chosen)


def classify(model, scene: SceneBands, window: Window10, resampling: str) -> np.ndarray:
    """Clases 0 a 3 para la ventana, 255 donde una banda no tiene datos."""
    reflectance, valid = scene.reflectance(SPECTRAL_BANDS, window, resampling)
    classes = np.full(valid.shape, NO_DATA, dtype="uint8")
    if valid.any():
        predicted = np.asarray(model.predict(reflectance))
        if predicted.shape != valid.shape or predicted.max() > 3:
            raise ValueError("CloudSEN12 debe devolver clases 0 a 3 con la forma de la ventana.")
        classes[valid] = predicted[valid]
    return classes


def run(model, scene: SceneBands, window: Window10, *, block: int, halo: int, resampling: str, write, log=None):
    """Clasifica bloque por bloque. write(ventana_núcleo, clases) guarda cada núcleo."""
    total = sum(1 for _ in iter_blocks(window, block, halo))
    for index, (core, expanded) in enumerate(iter_blocks(window, block, halo), 1):
        classes = classify(model, scene, expanded, resampling)
        top, left = core.row - expanded.row, core.col - expanded.col
        write(core, classes[top:top + core.height, left:left + core.width])
        if log and (index == 1 or index % 10 == 0 or index == total):
            log(f"CloudSEN12: bloque {index}/{total}")


# Ventanas traslapadas con puntajes mezclados. El modelo agrupa sobre toda la ventana que recibe,
# así que los bloques vecinos discrepan en sus bordes. Promediar ventanas traslapadas elimina las costuras.

def probabilities(model, array: np.ndarray) -> np.ndarray:
    """Puntajes softmax (4, h, w) para una ventana de reflectancia (12, h, w)."""
    import torch
    from cloudsen12_models.utils_torch import find_padding
    pad_r, pad_c = find_padding(array.shape[-2], 32), find_padding(array.shape[-1], 32)
    padded = np.pad(array.astype("float32"), ((0, 0), pad_r, pad_c), "reflect")
    rows = slice(pad_r[0], None if pad_r[1] <= 0 else -pad_r[1])
    cols = slice(pad_c[0], None if pad_c[1] <= 0 else -pad_c[1])
    with torch.no_grad():
        logits = model.model(torch.tensor(padded, device=model.device)[None])[0]
        return torch.softmax(logits, dim=0)[:, rows, cols].cpu().numpy()


def window_starts(length: int, size: int, stride: int):
    """Orígenes de ventana que cubren length. La última ventana termina en el borde."""
    size = min(size, length)
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts, size


def blend_weights(height: int, width: int, ramp: int) -> np.ndarray:
    """Peso 1 en el interior, decreciente hacia el borde de la ventana."""
    edge_y = np.minimum(np.arange(height), np.arange(height)[::-1]) + 1
    edge_x = np.minimum(np.arange(width), np.arange(width)[::-1]) + 1
    return np.clip(np.minimum(edge_y[:, None], edge_x[None, :]) / ramp, 0.05, 1.0).astype("float32")


def run_blended(model_scores, scene: SceneBands, window: Window10, *, size: int, stride: int,
                resampling: str, write, log=None, timings=None):
    """Clasifica con ventanas traslapadas. model_scores(reflectance) da puntajes (4, h, w).
    Las filas terminadas van a write(ventana, clases), de arriba hacia abajo."""
    if size % 6 or stride % 6 or stride > size:
        raise ValueError("La ventana y el paso deben ser múltiplos de 6, con paso no mayor que la ventana.")
    row_starts, size_r = window_starts(window.height, size, stride)
    col_starts, size_c = window_starts(window.width, size, stride)
    weights = blend_weights(size_r, size_c, max(1, size - stride))
    total = len(row_starts) * len(col_starts)
    scores = np.zeros((4, size_r, window.width), dtype="float32")
    weight_sum = np.zeros((size_r, window.width), dtype="float32")
    valid = np.zeros((size_r, window.width), dtype=bool)
    done = 0
    for index, top in enumerate(row_starts):
        for left in col_starts:
            piece = Window10(window.row + top, window.col + left, size_r, size_c)
            with track(timings, "read"):
                reflectance, ok = scene.reflectance(SPECTRAL_BANDS, piece, resampling)
            if ok.any():
                with track(timings, "model"):
                    window_scores = model_scores(reflectance)
                with track(timings, "blend"):
                    scores[:, :, left:left + size_c] += window_scores * weights
                    weight_sum[:, left:left + size_c] += weights
            valid[:, left:left + size_c] |= ok
            done += 1
            if log and (done == 1 or done % 20 == 0 or done == total):
                log(f"CloudSEN12: ventana {done}/{total}")
        last = index == len(row_starts) - 1
        final_rows = size_r if last else row_starts[index + 1] - top
        with track(timings, "blend"):
            classes = np.argmax(scores[:, :final_rows], axis=0).astype("uint8")
            classes[~valid[:final_rows] | (weight_sum[:final_rows] == 0)] = NO_DATA
        write(Window10(window.row + top, window.col, final_rows, window.width), classes)
        if not last:
            keep = size_r - final_rows
            scores[:, :keep], weight_sum[:keep], valid[:keep] = (
                scores[:, final_rows:].copy(), weight_sum[final_rows:].copy(), valid[final_rows:].copy())
            scores[:, keep:], weight_sum[keep:], valid[keep:] = 0, 0, False
