"""Modelo OmniCloudMask (paquete omnicloudmask)."""
from __future__ import annotations

import numpy as np

from .devices import resolve_device
from .inputs import SceneBands, Window10
from .timing import track

NAME = "omnicloudmask"
NO_DATA = 255
CLASSES = ("clear", "thick cloud", "thin cloud", "cloud shadow")


def bands_for(nir: str) -> tuple:
    """Rojo, Verde y NIR en el orden que espera el modelo."""
    return ("B04", "B03", nir)


def classify(scene: SceneBands, window: Window10, *, nir: str, resampling: str, patch: int, overlap: int,
             version: float, weights_dir: str, device: str = "auto", predict=None, timings=None) -> np.ndarray:
    """Clases 0 a 3 para la ventana, 255 donde una banda no tiene datos."""
    if predict is None:
        from omnicloudmask import predict_from_array as predict
    chosen = resolve_device(device)
    stack = np.empty((3, window.height, window.width), dtype="float32")
    valid = np.ones((window.height, window.width), dtype=bool)
    with track(timings, "read"):
        for index, band in enumerate(bands_for(nir)):
            dn = scene.read_dn(band, window, resampling if band == nir else "nearest")
            valid &= dn != 0
            stack[index] = dn
    with track(timings, "model"):
        predicted = np.asarray(predict(
            input_array=stack, patch_size=patch, patch_overlap=overlap, batch_size=1,
            inference_device=chosen, mosaic_device="cpu", inference_dtype="fp32",
            no_data_value=0, apply_no_data_mask=False, export_confidence=False,
            destination_model_dir=weights_dir, model_version=version))
    if predicted.shape != (1, window.height, window.width) or predicted.max() > 3:
        raise ValueError("OmniCloudMask debe devolver clases 0 a 3 con forma 1×H×W.")
    classes = predicted[0].astype("uint8")
    classes[~valid] = NO_DATA
    return classes
