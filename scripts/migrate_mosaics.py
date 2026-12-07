"""Copia mosaicos mensuales de tile completos desde el archivo antiguo y actualiza sus manifiestos.

Colab (vista previa y luego copia; los originales se conservan):
  %run /content/s2_gcs_pipeline/scripts/migrate_mosaics.py --month 2026-01
  %run /content/s2_gcs_pipeline/scripts/migrate_mosaics.py --month 2026-01 --apply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

LEGACY_ROOT = ("gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/MONITOR_01/"
               "LIBRARY_IMAGES/SENTINEL2/MONTHLY_PIPELINE")


def main(argv=None):
    from s2gcs.config import load_settings, validate
    from s2gcs.months import month_range
    from s2gcs.mosaic.publish import chunk_location
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--month", required=True, help="AAAA-MM")
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--source-root", default=LEGACY_ROOT, help="raíz antigua antes de MÉTODO/AAAA_MM/CHUNKS")
    parser.add_argument("--method", choices=("minnbr", "median"))
    parser.add_argument("--tiles", nargs="+", help="solo estos tiles MGRS")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--apply", action="store_true", help="copia y publica los manifiestos actualizados; nunca borra los originales")
    args = parser.parse_args(argv)
    settings = validate(load_settings(args.config))
    month_range(args.month)
    if not 1 <= args.workers <= 16:
        parser.error("--workers debe estar entre 1 y 16.")
    method = args.method or settings.mosaic.method
    source_uri = f"{args.source_root.rstrip('/')}/{method.upper()}/{args.month.replace('-', '_')}/CHUNKS"
    bucket, prefix = chunk_location(settings.mosaic.output_root, method, args.month)
    destination_uri = f"gs://{bucket}/{prefix}"
    from s2gcs.tiles import normalize_tiles
    tiles = normalize_tiles(args.tiles) if args.tiles else None
    from s2gcs.deps import ensure_gcs_client
    ensure_gcs_client()
    from s2gcs.gcs import authenticate
    from s2gcs.mosaic.migrate import migrate_tiles
    client = authenticate(settings.gcs.project, read_only=not args.apply)
    try:
        return migrate_tiles(client, source_uri, destination_uri, month=args.month, method=method,
                             tiles=tiles, apply=args.apply, workers=args.workers)
    finally:
        client.close()


if __name__ == "__main__":
    import importlib
    importlib.invalidate_caches()
    for name in ("s2gcs.mosaic.publish", "s2gcs.mosaic.migrate"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    main()
