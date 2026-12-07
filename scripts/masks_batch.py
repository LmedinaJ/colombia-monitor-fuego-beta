"""Máscaras para una lista fija de escenas archivadas, con el tiempo de cada paso.

Colab con GPU:
  %run /content/s2_gcs_pipeline/scripts/masks_batch.py --scenes S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850.SAFE ...
  %run /content/s2_gcs_pipeline/scripts/masks_batch.py --list /content/scenes.txt
  %run /content/s2_gcs_pipeline/scripts/masks_batch.py --random 5
  %run /content/s2_gcs_pipeline/scripts/masks_batch.py --tile 19NEC --random 3
  %run /content/s2_gcs_pipeline/scripts/masks_batch.py --tile 19NEC --start-date 2026-01-01 --end-date 2026-01-15

Una escena es un product id, una URL gs://.../manifest.json o una carpeta local con scene_inputs.json.
En el archivo de lista use una por línea; # inicia un comentario. Con --random, --tile o fechas, las escenas salen
del archivo en GCS, solo las completas. Escribe las máscaras, una figura por escena y
masks_test_report.md / .csv / .json en la carpeta de salida.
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
    parser.add_argument("--scenes", nargs="+", default=[], help="product ids, URL de manifiestos o carpetas locales")
    parser.add_argument("--list", help="archivo de texto con una escena por línea")
    parser.add_argument("--limit", type=int, help="solo las primeras N escenas")
    parser.add_argument("--random", type=int, metavar="N", help="N escenas al azar del archivo")
    parser.add_argument("--seed", type=int, help="semilla de --random, para repetir una selección")
    parser.add_argument("--tile", nargs="+", help="escenas del archivo de estos tiles MGRS, por ejemplo 19NEC")
    parser.add_argument("--start-date", help="escenas del archivo desde este día, AAAA-MM-DD")
    parser.add_argument("--end-date", help="escenas del archivo antes de este día, AAAA-MM-DD")
    parser.add_argument("--source", default="earth-search", help="carpeta de la fuente en GCS para los product ids")
    parser.add_argument("--methods", nargs="+", choices=MASK_METHODS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--scl", nargs="+", metavar="NAME=CODES",
                        help="perfiles SCL a comparar, por ejemplo default=0,1,3,8,9,10 clouds=8,9 cirrus=10")
    parser.add_argument("--weights-dir")
    parser.add_argument("--out", help="por defecto masks.output_dir de la configuración")
    parser.add_argument("--work-dir", default="/content/mask_scenes", help="dónde se descargan las escenas")
    parser.add_argument("--keep-scenes", action="store_true", help="no borra los archivos de bandas descargados")
    parser.add_argument("--crop", nargs=3, type=int, metavar=("ROW", "COL", "SIZE"),
                        help="solo una ventana de cada escena, en píxeles de 10 m")
    parser.add_argument("--no-show", action="store_true", help="no muestra las figuras")
    parser.add_argument("--no-install", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        settings = validate(load_settings(args.config))
        overrides = {"methods": args.methods, "device": args.device, "weights_dir": args.weights_dir,
                     "scl_profiles": parse_scl_profiles(args.scl) if args.scl else None}
        cfg = dataclasses.replace(settings.masks, **{k: v for k, v in overrides.items() if v is not None})
        validate(dataclasses.replace(settings, masks=cfg))
    except ConfigError as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)

    from s2gcs.masks.batch import parse_items
    lines = Path(args.list).read_text().splitlines() if args.list else []
    items = parse_items([*args.scenes, *lines])
    from_archive = bool(args.random or args.tile or args.start_date or args.end_date)
    if args.limit and not from_archive:
        items = items[:args.limit]
    if not items and not from_archive:
        print("Indique escenas con --scenes o --list, o use --random, --tile o fechas.", file=sys.stderr)
        raise SystemExit(2)
    tiles = None
    if args.tile:
        from s2gcs.tiles import normalize_tiles
        try:
            tiles = normalize_tiles(args.tile)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(2)

    if settings.run.install_dependencies and not args.no_install:
        from s2gcs.deps import install_mask_dependencies
        install_mask_dependencies(cfg.methods)

    client = None
    if from_archive or any(not Path(item).is_dir() for item in items):
        from s2gcs.deps import ensure_gcs_client
        ensure_gcs_client()
        from s2gcs.gcs import authenticate
        client = authenticate(settings.gcs.project, read_only=True)
    from s2gcs.masks.batch import run_batch
    selection = None
    try:
        if from_archive:
            from s2gcs.masks.select import choose, complete_scenes, describe
            available = complete_scenes(client, settings.gcs.root, tiles=tiles, start_day=args.start_date,
                                        end_day=args.end_date, source=args.source)
            if not available:
                print("No hay escenas completas con ese filtro.", file=sys.stderr)
                raise SystemExit(2)
            picked, seed = choose(available, random_count=args.random, limit=args.limit, seed=args.seed)
            selection = dict(
                description=describe(tiles=tiles, random_count=args.random, limit=args.limit, seed=seed,
                                     start_day=args.start_date, end_day=args.end_date, available=len(available),
                                     picked=len(picked)),
                seed=seed, tiles=tiles, scenes=[scene["product"] for scene in picked])
            print("Selección:", selection["description"])
            for scene in picked:
                print(f"  {scene['day']} {scene['tile']} {scene['product']}")
            items = parse_items([*items, *[scene["manifest"] for scene in picked]])
        report = run_batch(items, cfg, client=client, root=settings.gcs.root, source=args.source,
                           work_dir=args.work_dir, out_dir=args.out or cfg.output_dir, methods=args.methods,
                           crop=args.crop, keep=args.keep_scenes, show=not args.no_show, selection=selection)
    finally:
        if client is not None:
            client.close()
    print("\n" + Path(report["files"]["markdown"]).read_text())
    print("Archivos:", report["files"])
    return report


if __name__ == "__main__":
    main(None if "__file__" in globals() else [])
