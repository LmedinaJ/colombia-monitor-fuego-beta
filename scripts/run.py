"""Punto de entrada. Lee config.toml; los parámetros de la línea de comandos lo reemplazan.

Colab:
  %run /content/s2_gcs_pipeline/scripts/run.py
  %run /content/s2_gcs_pipeline/scripts/run.py --scene-workers 2 --end-date 2026-01-15
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.config import ConfigError, load_settings, override, validate  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--tiles", nargs="+")
    parser.add_argument("--tiles-file")
    parser.add_argument("--output-dir")
    parser.add_argument("--all-scenes", action=argparse.BooleanOptionalAction)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--scene-workers", type=int)
    parser.add_argument("--download-workers", type=int)
    parser.add_argument("--upload-workers", type=int)
    parser.add_argument("--chunk-mib", type=int)
    parser.add_argument("--save-to-gcs", action=argparse.BooleanOptionalAction)
    parser.add_argument("--cleanup", action=argparse.BooleanOptionalAction)
    parser.add_argument("--plot-scl", action=argparse.BooleanOptionalAction)
    return parser.parse_args(argv)


def settings_from(args):
    overrides = {
        "search.start_date": args.start_date, "search.end_date": args.end_date,
        "search.sources": args.sources, "search.tiles": args.tiles, "search.tiles_file": args.tiles_file,
        "run.output_dir": args.output_dir, "run.all_scenes": args.all_scenes,
        "run.max_scenes": args.max_scenes, "run.scene_workers": args.scene_workers,
        "run.cleanup_after_upload": args.cleanup,
        "download.workers": args.download_workers,
        "gcs.upload_workers": args.upload_workers, "gcs.chunk_mib": args.chunk_mib,
        "gcs.enabled": args.save_to_gcs, "preview.enabled": args.plot_scl,
    }
    return validate(override(load_settings(args.config), overrides))


def main(argv=None):
    args = parse_args(argv)
    try:
        settings = settings_from(args)
    except ConfigError as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)
    if settings.run.install_dependencies:
        from s2gcs.deps import install_dependencies
        install_dependencies(preview=settings.preview.enabled)
    from s2gcs.app import execute
    return execute(settings)


if __name__ == "__main__":
    # Una celda pegada en un notebook no tiene __file__ y recibe los argumentos del kernel.
    main(None if "__file__" in globals() else [])
