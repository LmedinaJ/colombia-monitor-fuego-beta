"""Máscaras de nubes y sombras para una escena: SCL, CloudSEN12 L2A y OmniCloudMask.

Colab:
  %run /content/s2_gcs_pipeline/scripts/masks.py --manifest gs://bucket/.../manifest.json
  %run /content/s2_gcs_pipeline/scripts/masks.py --scene-dir /content/scene --methods scl cloudsen12
  %run /content/s2_gcs_pipeline/scripts/masks.py --scene-dir /content/scene --crop 6000 6000 2040

La carpeta de la escena tiene los archivos de bandas y scene_inputs.json del paso de descarga.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.config import ConfigError, MASK_METHODS, load_settings, parse_scl_profiles, validate  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene-dir", help="carpeta con los archivos de bandas y scene_inputs.json")
    source.add_argument("--manifest", help="gs://.../manifest.json de una escena archivada")
    parser.add_argument("--work-dir", default="/content/mask_scene", help="dónde descarga --manifest la escena")
    parser.add_argument("--out", help="carpeta de salida; por defecto masks.output_dir de la configuración")
    parser.add_argument("--methods", nargs="+", choices=MASK_METHODS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--weights-dir", help="dónde se guardan o descargan los pesos del modelo")
    parser.add_argument("--scl", nargs="+", metavar="NAME=CODES",
                        help="perfiles SCL a comparar, por ejemplo default=0,1,3,8,9,10 clouds=8,9 cirrus=10")
    parser.add_argument("--omnicloudmask-nir", choices=("B08", "B8A"))
    parser.add_argument("--cloudsen12-resampling", choices=("nearest", "bilinear"))
    parser.add_argument("--crop", nargs=3, type=int, metavar=("ROW", "COL", "SIZE"),
                        help="procesa solo una ventana de la escena, en píxeles de 10 m")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--no-install", action="store_true", help="omite pip install")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        settings = validate(load_settings(args.config))
        overrides = {"methods": args.methods, "device": args.device, "weights_dir": args.weights_dir,
                     "scl_profiles": parse_scl_profiles(args.scl) if args.scl else None,
                     "omnicloudmask_nir": args.omnicloudmask_nir,
                     "cloudsen12_resampling": args.cloudsen12_resampling}
        cfg = dataclasses.replace(settings.masks, **{k: v for k, v in overrides.items() if v is not None})
        settings = validate(dataclasses.replace(settings, masks=cfg))
    except ConfigError as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)
    if settings.run.install_dependencies and not args.no_install:
        from s2gcs.deps import install_mask_dependencies
        install_mask_dependencies(cfg.methods)

    from s2gcs.masks.inputs import SceneBands
    from s2gcs.masks.runner import run_scene

    if args.manifest:
        from s2gcs.deps import ensure_gcs_client
        ensure_gcs_client()
        from s2gcs.gcs import authenticate
        from s2gcs.masks.archive import fetch_scene
        client = authenticate(settings.gcs.project, read_only=True)
        try:
            record = fetch_scene(client, args.manifest, args.work_dir)
        finally:
            client.close()
    else:
        record = Path(args.scene_dir) / "scene_inputs.json"
    scene = SceneBands.from_record(record)
    window = scene.crop(*args.crop) if args.crop else scene.full
    out_dir = Path(args.out or cfg.output_dir) / (scene.product_id.removesuffix(".SAFE") or "scene")
    summary = run_scene(scene, cfg, out_dir, window=window)
    if not args.no_figure:
        from s2gcs.masks.report import comparison_figure
        print("Figura:", comparison_figure(scene, summary, out_dir / "masks_comparison.png", show=True))
    return summary


if __name__ == "__main__":
    main(None if "__file__" in globals() else [])
