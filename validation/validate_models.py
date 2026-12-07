"""Verifica los supuestos de entrada de CloudSEN12 L2A y OmniCloudMask en una escena real.

  python validation/validate_models.py --scene-dir DIR --weights-dir DIR --out validation/results

DIR contiene los 13 archivos de bandas y scene_inputs.json escritos por el paso de descarga.
Cada experimento cambia una sola cosa e informa cuánto se mueve el resultado.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2gcs.masks import cloudsen12, omnicloudmask, scl  # noqa: E402
from s2gcs.masks.inputs import SceneBands  # noqa: E402
from s2gcs.stac import SPECTRAL_BANDS  # noqa: E402

CLASS_NAMES = ("clear", "thick cloud", "thin cloud", "cloud shadow")


def compare(reference: np.ndarray, other: np.ndarray, valid: np.ndarray) -> dict:
    """Concordancia en píxeles válidos: misma clase y misma decisión despejado / no despejado."""
    a, b = reference[valid], other[valid]
    return dict(same_class_pct=round(float((a == b).mean() * 100), 3),
                same_clear_decision_pct=round(float(((a == 0) == (b == 0)).mean() * 100), 3),
                clear_pct_reference=round(float((a == 0).mean() * 100), 3),
                clear_pct_other=round(float((b == 0).mean() * 100), 3))


def fractions(array: np.ndarray, valid: np.ndarray) -> dict:
    values = array[valid]
    return {name: round(float((values == index).mean() * 100), 3) for index, name in enumerate(CLASS_NAMES)}


def run_cloudsen12(args, scene, window, valid_report):
    model, device = cloudsen12.load_model(args.weights_dir, args.device)
    refl, valid = scene.reflectance(SPECTRAL_BANDS, window, "nearest")
    out = dict(device=device, model_bands=list(model.bands), pipeline_bands=list(SPECTRAL_BANDS),
               reflectance_range=dict(min=float(refl.min()), p50=float(np.median(refl)), p99=float(np.percentile(refl, 99)),
                                      max=float(refl.max())))

    def predict(array):
        started = time.perf_counter()
        result = np.asarray(model.predict(np.ascontiguousarray(array)))
        print(f"  CloudSEN12 {time.perf_counter() - started:.0f} s", flush=True)
        return result

    print("CloudSEN12: referencia (una pasada sobre toda la ventana)", flush=True)
    reference = predict(refl)
    results = {"reference_fractions": fractions(reference, valid)}

    print("CloudSEN12: bloque por bloque como en el pipeline", flush=True)
    blocked = np.full(valid.shape, 255, dtype="uint8")

    def store(core, array):
        blocked[core.row - window.row:core.row - window.row + core.height,
                core.col - window.col:core.col - window.col + core.width] = array
    cloudsen12.run(model, scene, window, block=args.block, halo=60, resampling="nearest", write=store)
    results["blocks_halo60_vs_single_pass"] = compare(reference, blocked, valid)

    print("CloudSEN12: bloques sin halo", flush=True)
    nohalo = np.full(valid.shape, 255, dtype="uint8")

    def store_nohalo(core, array):
        nohalo[core.row - window.row:core.row - window.row + core.height,
               core.col - window.col:core.col - window.col + core.width] = array
    cloudsen12.run(model, scene, window, block=args.block, halo=0, resampling="nearest", write=store_nohalo)
    results["blocks_halo0_vs_single_pass"] = compare(reference, nohalo, valid)

    print("CloudSEN12: bilineal en lugar de vecino más cercano para las bandas de 20 m y 60 m", flush=True)
    refl_bilinear, _ = scene.reflectance(SPECTRAL_BANDS, window, "bilinear")
    results["bilinear_vs_nearest"] = compare(reference, predict(refl_bilinear), valid)

    print("Controles de CloudSEN12: entradas que NO se le deben dar al modelo", flush=True)
    controls = {}
    controls["digital_numbers_0_10000"] = compare(reference, predict(refl * 10000), valid)
    controls["offset_minus_0.1_applied_twice"] = compare(reference, predict(np.maximum(refl - 0.1, 0)), valid)
    swapped = refl[[0, 3, 2, 1] + list(range(4, 12))]
    controls["blue_and_red_swapped"] = compare(reference, predict(swapped), valid)
    results["controls_wrong_inputs"] = controls
    out["experiments"] = results
    return out, reference


def run_omnicloudmask(args, scene, window, valid_report):
    from omnicloudmask import predict_from_array
    out = {}
    valid = valid_report

    def predict(stack, valid_pixels, label):
        started = time.perf_counter()
        result = np.asarray(predict_from_array(
            input_array=stack, patch_size=1000, patch_overlap=300, batch_size=1, inference_device=args.device,
            mosaic_device="cpu", inference_dtype="fp32", no_data_value=0, apply_no_data_mask=False,
            destination_model_dir=args.weights_dir, model_version=4.0))[0].astype("uint8")
        result[~valid_pixels] = 255
        print(f"  OmniCloudMask {label} {time.perf_counter() - started:.0f} s", flush=True)
        return result

    def stack_for(nir, nir_resampling):
        bands = []
        for band in ("B04", "B03", nir):
            bands.append(scene.read_dn(band, window, nir_resampling if band == nir else "nearest").astype("float32"))
        return np.stack(bands)

    print("OmniCloudMask: referencia (Rojo, Verde, B8A bilineal, valores crudos)", flush=True)
    base_stack = stack_for("B8A", "bilinear")
    reference = predict(base_stack, valid, "reference")
    results = {"reference_fractions": fractions(reference, valid)}

    print("OmniCloudMask: B08 en lugar de B8A", flush=True)
    results["b08_vs_b8a"] = compare(reference, predict(stack_for("B08", "bilinear"), valid, "B08"), valid)
    print("OmniCloudMask: B8A con vecino más cercano en lugar de bilineal", flush=True)
    results["b8a_nearest_vs_bilinear"] = compare(reference, predict(stack_for("B8A", "nearest"), valid, "nearest"), valid)
    print("OmniCloudMask: reflectancia 0-1 en lugar de valores crudos", flush=True)
    results["reflectance_vs_raw_values"] = compare(reference, predict(base_stack / 10000.0, valid, "reflectance"), valid)
    print("Control de OmniCloudMask: azul en lugar de verde", flush=True)
    wrong = np.stack([base_stack[0], scene.read_dn("B02", window, "nearest").astype("float32"), base_stack[2]])
    results["control_blue_instead_of_green"] = compare(reference, predict(wrong, valid, "control"), valid)
    out["experiments"] = results
    return out, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--row", type=int, default=6000)
    parser.add_argument("--col", type=int, default=6000)
    parser.add_argument("--size", type=int, default=2040)
    parser.add_argument("--block", type=int, default=1020)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = SceneBands.from_record(Path(args.scene_dir) / "scene_inputs.json")
    window = scene.crop(args.row, args.col, args.size)
    _, valid = scene.reflectance(("B02",), window)
    report = dict(product_id=scene.product_id, window=dict(row=window.row, col=window.col, height=window.height,
                                                          width=window.width), valid_pixels=int(valid.sum()))

    report["cloudsen12"], cs_reference = run_cloudsen12(args, scene, window, valid)
    report["omnicloudmask"], oc_reference = run_omnicloudmask(args, scene, window, valid)

    scl_clear = scl.run(scene, window, [0, 1, 3, 8, 9, 10])["clear"]
    scl_class = np.where(scl_clear == 255, 255, 1 - scl_clear).astype("uint8")
    report["between_methods"] = dict(
        cloudsen12_vs_omnicloudmask=compare(cs_reference, oc_reference, valid),
        cloudsen12_vs_scl=compare(cs_reference, scl_class, valid),
        omnicloudmask_vs_scl=compare(oc_reference, scl_class, valid),
        scl_cloud_pct=round(float((scl_class[valid] == 1).mean() * 100), 3))
    confusion = np.zeros((4, 4), dtype="int64")
    np.add.at(confusion, (cs_reference[valid], oc_reference[valid]), 1)
    report["between_methods"]["confusion_rows_cloudsen12_cols_omnicloudmask"] = confusion.tolist()

    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out_dir / "crop_masks.npz", cloudsen12=cs_reference, omnicloudmask=oc_reference,
                        scl=scl_class, valid=valid)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
