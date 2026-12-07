"""Cuánto depende el resultado de CloudSEN12 del teselado, con y sin mezcla.

Dos recortes de la misma escena comparten un área pero empiezan en píxeles distintos, así que sus ventanas caen en
bordes diferentes. Un teselado que no depende de los bordes da la misma respuesta en el área compartida.

  python validation/compare_tilings.py --scene-dir DIR --weights-dir DIR --out validation/results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2gcs.masks import cloudsen12  # noqa: E402
from s2gcs.masks.inputs import SceneBands, Window10  # noqa: E402


def classify(model, scene, window, mode, size, stride, halo=60):
    out = np.full((window.height, window.width), 255, dtype="uint8")

    def write(piece, classes):
        r, c = piece.row - window.row, piece.col - window.col
        out[r:r + piece.height, c:c + piece.width] = classes
    started = time.perf_counter()
    if mode == "blocks":
        cloudsen12.run(model, scene, window, block=size, halo=halo, resampling="nearest", write=write)
    else:
        cloudsen12.run_blended(lambda array: cloudsen12.probabilities(model, array), scene, window,
                               size=size, stride=stride, resampling="nearest", write=write)
    return out, time.perf_counter() - started


def agreement(a, b):
    valid = (a != 255) & (b != 255)
    x, y = a[valid], b[valid]
    return dict(same_class_pct=round(float((x == y).mean() * 100), 2),
                same_clear_decision_pct=round(float(((x == 0) == (y == 0)).mean() * 100), 2),
                non_clear_pct_a=round(float((x != 0).mean() * 100), 2),
                non_clear_pct_b=round(float((y != 0).mean() * 100), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--row", type=int, default=6000)
    parser.add_argument("--col", type=int, default=6000)
    parser.add_argument("--size", type=int, default=2040)
    parser.add_argument("--shift", type=int, default=240)
    args = parser.parse_args()

    scene = SceneBands.from_record(Path(args.scene_dir) / "scene_inputs.json")
    model, device = cloudsen12.load_model(args.weights_dir, "cpu")
    first = scene.crop(args.row, args.col, args.size)
    second = scene.crop(args.row + args.shift, args.col + args.shift, args.size - args.shift)
    report = dict(device=device, crop_a=vars(first), crop_b=vars(second), tilings={})
    saved = {}
    for label, mode, size, stride in (("blocks_510_halo60", "blocks", 510, 0), ("blended_510_stride330", "blend", 510, 330),
                                      ("blended_510_stride258", "blend", 510, 258), ("blended_630_stride390", "blend", 630, 390)):
        a, seconds_a = classify(model, scene, first, mode, size, stride)
        b, seconds_b = classify(model, scene, second, mode, size, stride)
        shared = a[args.shift:, args.shift:]
        report["tilings"][label] = dict(seconds=round(seconds_a + seconds_b, 1), shared_area_between_crops=agreement(shared, b))
        saved[label] = a
        print(label, report["tilings"][label], flush=True)
    np.savez_compressed(Path(args.out) / "tilings_crop_a.npz", **saved)
    (Path(args.out) / "tilings_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
