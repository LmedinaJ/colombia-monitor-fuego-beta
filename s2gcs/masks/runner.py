"""Corre los métodos de máscara elegidos en una escena."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import MaskConfig
from . import cloudsen12, omnicloudmask, scl
from .devices import resolve_device
from .inputs import SceneBands, Window10
from .outputs import MaskFile, clear_from_classes
from .timing import Timings

LEGEND_CLASSES = "0=clear,1=thick_cloud,2=thin_cloud,3=cloud_shadow,255=no_data"
LEGEND_CLEAR = "0=excluded,1=retained,255=no_data"


class Models:
    """Carga cada modelo una sola vez. load_seconds tiene el tiempo gastado en cargar y calentar."""

    def __init__(self, cfg: MaskConfig):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.load_seconds = {}
        self._cloudsen12 = None

    def cloudsen12(self):
        if self._cloudsen12 is None:
            started = time.perf_counter()
            self._cloudsen12 = cloudsen12.load_model(self.cfg.weights_dir, self.cfg.device)
            size = self.cfg.cloudsen12_window
            cloudsen12.probabilities(self._cloudsen12[0], np.random.rand(12, size, size).astype("float32"))
            self.load_seconds["cloudsen12"] = round(time.perf_counter() - started, 2)
        return self._cloudsen12

    def warm_up_omnicloudmask(self):
        """El paquete conserva sus modelos después de la primera llamada, así que se cargan con una imagen pequeña."""
        if "omnicloudmask" in self.load_seconds:
            return
        from omnicloudmask import predict_from_array
        started = time.perf_counter()
        predict_from_array(
            input_array=np.random.rand(3, 256, 256).astype("float32") + 0.1, patch_size=self.cfg.omnicloudmask_patch,
            patch_overlap=self.cfg.omnicloudmask_overlap, batch_size=1, inference_device=self.device,
            mosaic_device="cpu", inference_dtype="fp32", no_data_value=0, apply_no_data_mask=False,
            destination_model_dir=self.cfg.weights_dir, model_version=self.cfg.omnicloudmask_version)
        self.load_seconds["omnicloudmask"] = round(time.perf_counter() - started, 2)


def _stats(counts, names=None) -> dict:
    valid = int(counts.sum() - counts[255])
    out = dict(valid_pixels=valid, no_data_pixels=int(counts[255]))
    if names:
        out["class_pixels"] = {name: int(counts[index]) for index, name in enumerate(names)}
    return out


def run_scl(scene, window, cfg, out_dir, log, models):
    """Un resultado por perfil de cfg.scl_profiles. La capa se lee una sola vez."""
    read_started = time.perf_counter()
    layer = scene.read_dn("SCL", window, "nearest")
    read_s = time.perf_counter() - read_started
    percentages = scl.class_percentages(layer)
    results = {}
    for index, (name, exclude) in enumerate(cfg.scl_profiles.items()):
        started = time.perf_counter()
        timings = Timings()
        timings.seconds["read"] = read_s if index == 0 else 0.0
        path = out_dir / f"scl_{name}_clear_mask_10m.tif"
        tags = dict(method=f"SCL {name}", excluded_classes=json.dumps(exclude), resampling="nearest",
                    legend=LEGEND_CLEAR, product_id=scene.product_id)
        with timings.track("write"):
            with MaskFile(path, scene, window, tags) as clear:
                clear.write(window, scl.clear_mask(layer, exclude))
        counts = clear.counts
        results[f"scl_{name}"] = dict(
            method="scl", profile=name, files=dict(clear=str(path)),
            seconds=time.perf_counter() - started + (read_s if index == 0 else 0.0), timings=timings.rounded(),
            valid_pixels=int(counts[0] + counts[1]), no_data_pixels=int(counts[255]), retained_pixels=int(counts[1]),
            excluded_classes=list(exclude), class_pct=percentages)
    return results


def _dl_files(method, scene, window, out_dir, tags):
    classes = MaskFile(out_dir / f"{method}_classes_10m.tif", scene, window, dict(tags, legend=LEGEND_CLASSES))
    clear = MaskFile(out_dir / f"{method}_clear_mask_10m.tif", scene, window, dict(tags, legend=LEGEND_CLEAR))
    return classes, clear


def _dl_result(method, classes, clear, started, timings, **extra):
    counts = classes.counts
    return dict(method=method, files=dict(classes=str(classes.path), clear=str(clear.path)),
                seconds=time.perf_counter() - started, timings=timings.rounded(),
                retained_pixels=int(counts[0]), **_stats(counts, cloudsen12.CLASSES), **extra)


def run_cloudsen12(scene, window, cfg, out_dir, log, models):
    model, device = models.cloudsen12()
    started = time.perf_counter()
    timings = Timings()
    tags = dict(method="CloudSEN12 L2A", model=cloudsen12.MODEL, input="12 bands, reflectance 0-1",
                resampling=cfg.cloudsen12_resampling, window=cfg.cloudsen12_window, stride=cfg.cloudsen12_stride,
                tiling="overlapping windows, scores averaged", product_id=scene.product_id)
    classes, clear = _dl_files("cloudsen12", scene, window, out_dir, tags)
    ok = False
    try:
        def write(core, array):
            with timings.track("write"):
                classes.write(core, array)
                clear.write(core, clear_from_classes(array))
        cloudsen12.run_blended(lambda array: cloudsen12.probabilities(model, array), scene, window,
                               size=cfg.cloudsen12_window, stride=cfg.cloudsen12_stride,
                               resampling=cfg.cloudsen12_resampling, write=write, log=log, timings=timings)
        ok = True
    finally:
        with timings.track("write"):
            classes.close(ok)
            clear.close(ok)
    return {"cloudsen12": _dl_result("cloudsen12", classes, clear, started, timings, device=device,
                                     resampling=cfg.cloudsen12_resampling)}


def run_omnicloudmask(scene, window, cfg, out_dir, log, models):
    started = time.perf_counter()
    timings = Timings()
    bands = omnicloudmask.bands_for(cfg.omnicloudmask_nir)
    tags = dict(method="OmniCloudMask", model_version=cfg.omnicloudmask_version, input_bands=",".join(bands),
                nir_resampling=cfg.omnicloudmask_resampling, patch=cfg.omnicloudmask_patch,
                overlap=cfg.omnicloudmask_overlap, product_id=scene.product_id)
    classes, clear = _dl_files("omnicloudmask", scene, window, out_dir, tags)
    ok = False
    try:
        array = omnicloudmask.classify(
            scene, window, nir=cfg.omnicloudmask_nir, resampling=cfg.omnicloudmask_resampling,
            patch=cfg.omnicloudmask_patch, overlap=cfg.omnicloudmask_overlap,
            version=cfg.omnicloudmask_version, weights_dir=cfg.weights_dir, device=models.device, timings=timings)
        with timings.track("write"):
            classes.write(window, array)
            clear.write(window, clear_from_classes(array))
        ok = True
    finally:
        with timings.track("write"):
            classes.close(ok)
            clear.close(ok)
    return {"omnicloudmask": _dl_result("omnicloudmask", classes, clear, started, timings, device=models.device,
                                        input_bands=list(bands))}


RUNNERS = {"scl": run_scl, "cloudsen12": run_cloudsen12, "omnicloudmask": run_omnicloudmask}


def run_scene(scene: SceneBands, cfg: MaskConfig, out_dir, *, methods=None, window: Window10 | None = None,
              log=print, models: Models | None = None) -> dict:
    """Corre los métodos y escribe las máscaras. Devuelve un resumen por método."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    window = window or scene.full
    models = models or Models(cfg)
    results = {}
    for method in methods or cfg.methods:
        log(f"Máscara {method} · ventana {window.height}x{window.width}")
        made = RUNNERS[method](scene, window, cfg, out_dir, log, models)
        results.update(made)
        log(f"Máscara {method} lista en {sum(r['seconds'] for r in made.values()):.1f} s")
    summary = dict(product_id=scene.product_id, window=dict(row=window.row, col=window.col,
                                                           height=window.height, width=window.width),
                   model_load_s=models.load_seconds, methods=results)
    (out_dir / "masks_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
