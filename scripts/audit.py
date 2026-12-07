"""Resumen de lo que hay guardado en GCS. Solo lectura.

Colab:
  %run /content/s2_gcs_pipeline/scripts/audit.py
  %run /content/s2_gcs_pipeline/scripts/audit.py --start-date 2026-01-01 --end-date 2026-02-01 --days   (solo los días con problemas; --all-days lista todos los días)
  %run /content/s2_gcs_pipeline/scripts/audit.py --start-date 2026-01-01 --end-date 2026-02-01 --vs-catalog --verify
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.config import ConfigError, load_settings  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--root", help="gs://bucket/prefijo; por defecto gcs.root de la configuración")
    parser.add_argument("--project")
    parser.add_argument("--start-date", help="AAAA-MM-DD, inclusivo")
    parser.add_argument("--end-date", help="AAAA-MM-DD, exclusivo")
    parser.add_argument("--vs-catalog", action="store_true",
                        help="compara con las escenas que lista Earth Search (necesita --start-date y --end-date)")
    parser.add_argument("--verify", action="store_true",
                        help="verifica cada escena contra su manifiesto (tamaño, generación, sha256); lee un manifiesto por escena")
    parser.add_argument("--sources", nargs="+", help="fuentes del catálogo para --vs-catalog; por defecto las de la configuración")
    parser.add_argument("--tiles", nargs="+", help="solo estos tiles; por defecto todos los de Colombia")
    parser.add_argument("--days", action="store_true", help="agrega una tabla de los días con problemas")
    parser.add_argument("--all-days", action="store_true", help="agrega una tabla con todos los días")
    parser.add_argument("--problems", type=int, default=20, help="escenas con problemas a listar")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)
    root = args.root or settings.gcs.root
    if args.vs_catalog and not (args.start_date and args.end_date):
        print("--vs-catalog necesita --start-date y --end-date.", file=sys.stderr)
        raise SystemExit(2)
    from s2gcs.deps import ensure_gcs_client
    ensure_gcs_client()
    from s2gcs.audit import format_report, scan, summarize
    from s2gcs.gcs import authenticate

    print(f"Consultando {root}", flush=True)
    client = authenticate(args.project or settings.gcs.project, read_only=True)
    try:
        scenes, outside = scan(client, root, start_day=args.start_date, end_day=args.end_date)
    finally:
        client.close()
    summary = summarize(scenes, outside)
    print("\n" + format_report(summary, root, show_days=args.days, all_days=args.all_days, problems_limit=args.problems))
    if args.verify:
        from s2gcs.audit import format_verification, verify_scenes
        with_manifest = [key for key, files in scenes.items() if "manifest.json" in files]
        print(f"Verificando {len(with_manifest):,} escenas contra su manifest…", flush=True)
        client = authenticate(args.project or settings.gcs.project, read_only=True)
        try:
            problems = verify_scenes(client, root, with_manifest)
        finally:
            client.close()
        summary["verification"] = problems
        print("\n" + format_verification(problems, len(with_manifest)))
    if args.vs_catalog:
        import dataclasses
        from s2gcs.deps import ensure_catalog_client
        ensure_catalog_client()
        from s2gcs.audit import compare_catalog, format_comparison
        from s2gcs.stac import list_scenes
        from s2gcs.tiles import normalize_tiles, resolve_tiles
        search = dataclasses.replace(settings.search, tiles=args.tiles or settings.search.tiles)
        tiles = normalize_tiles(args.tiles) if args.tiles else resolve_tiles(search)
        catalog = []
        for source in args.sources or settings.search.sources:
            print(f"Consultando catálogo {source} ({len(tiles)} teselas)…", flush=True)
            catalog += list_scenes(source, args.start_date, args.end_date, tiles)
        summary["comparison"] = compare_catalog(scenes, catalog, root)
        print("\n" + format_comparison(summary["comparison"]))
    return summary


if __name__ == "__main__":
    main(None if "__file__" in globals() else [])
