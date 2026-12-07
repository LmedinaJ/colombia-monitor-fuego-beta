"""Una región del mosaico mensual, lista para el canvas de entrenamiento (muestras y clasificación).

Colab:
  %run /content/s2_gcs_pipeline/scripts/region_mosaic.py --month 2026-01 --region-id 7 --build-missing
  %run /content/s2_gcs_pipeline/scripts/region_mosaic.py --month 2026-01 --region-id 7 --regions regions.zip

Encuentra en GCS los compuestos de tile del mes (ver mosaic.py) que se traslapan con la región, descarga sus chunks,
recorta la región en una malla métrica (por defecto 20 m, la zona UTM de la región) y escribe
<out-dir>/region_<id>/fire_composite_<inicio>_<fin>/fire_quality_mosaic.tif y .json con las bandas que lee el canvas:
red nir swir1 swir2 NDVI NBR nbr month time scene_index. Use la ruta impresa como MOSAIC_PATH en
workflow.training_canvas(PARAMETERS, mosaic_path=MOSAIC_PATH, ...). Las extensiones de los tiles publicados identifican
los mosaicos disponibles de la región sin necesitar las adquisiciones originales. Las huellas de escenas o --tiles-index
pueden identificar tiles adicionales; con --build-missing los tiles que aún no están en GCS se
componen primero. Las regiones por defecto son mosaic.regions de la configuración.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.mosaic.bands import EXTRA_BANDS  # noqa: E402
from s2gcs.config import ConfigError, load_settings, validate  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--month", required=True, help="AAAA-MM")
    parser.add_argument("--region-id", required=True)
    parser.add_argument("--regions", help="ZIP de regiones, GeoPackage o id de archivo de Drive; por defecto mosaic.regions de la configuración")
    parser.add_argument("--regions-layer", help="nombre del shapefile o de la capa cuando el archivo tiene varios")
    parser.add_argument("--region-id-field", default="id_monitor")
    parser.add_argument("--tiles-index", help="índice de tiles opcional (shapefile, ZIP o id de archivo de Drive); sin él los tiles salen del archivo de escenas")
    parser.add_argument("--tile-field", default="Name")
    parser.add_argument("--drive-auth", action="store_true", help="autentica en Colab para leer archivos privados de Drive")
    parser.add_argument("--build-missing", action="store_true", help="compone los tiles de la región que no están en GCS")
    parser.add_argument("--resolution-m", type=float, default=20)
    parser.add_argument("--crs", help="CRS métrico; por defecto la zona UTM de la región")
    parser.add_argument("--bands", nargs="*", default=[], choices=EXTRA_BANDS,
                        help="bandas espectrales extra además de red nir swir1 swir2; los tiles deben tenerlas (mosaic.bands)")
    parser.add_argument("--out-dir", default="/content/mosaic_work/regions")
    parser.add_argument("--work-dir")
    parser.add_argument("--output-root", help="gs://... donde están los chunks; por defecto mosaic.output_root")
    parser.add_argument("--gcs-root", help="gs://... archivo de escenas; por defecto gcs.root (se usa con --build-missing)")
    parser.add_argument("--method")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--keep-chunks", action="store_true")
    parser.add_argument("--no-install", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from s2gcs.resources import configure_gdal_cache
    cache = configure_gdal_cache()
    if cache:
        print(f"Caché de bloques de GDAL: {cache} MB (GDAL_CACHE_MAX).", flush=True)
    try:
        settings = validate(load_settings(args.config))
        overrides = {"output_root": args.output_root, "method": args.method, "work_dir": args.work_dir,
                     "workers": args.workers}
        settings = dataclasses.replace(settings, mosaic=dataclasses.replace(
            settings.mosaic, **{k: v for k, v in overrides.items() if v is not None}))
        if args.gcs_root:
            settings = dataclasses.replace(settings, gcs=dataclasses.replace(settings.gcs, root=args.gcs_root))
        settings = validate(settings)
        from s2gcs.months import month_range
        month_range(args.month)
    except (ConfigError, ValueError) as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)
    if settings.run.install_dependencies and not args.no_install:
        from s2gcs.deps import install_region_dependencies
        install_region_dependencies()
    from s2gcs.deps import ensure_gcs_client
    ensure_gcs_client()
    from s2gcs.gcs import authenticate
    # Los mosaicos regionales preparados también se archivan en GCS, incluso cuando todos los tiles ya existen.
    client = authenticate(settings.gcs.project)
    try:
        return run(args, settings, client)
    finally:
        client.close()


def run(args, settings, client):
    from s2gcs.mosaic.prepare import PrepareError, prepare_region
    from s2gcs.mosaic.regions import fetch_vector, pick_region, read_regions, tiles_for_region
    cfg = settings.mosaic
    work = Path(cfg.work_dir)
    regions_file = fetch_vector(args.regions or cfg.regions, work / "vectors", authenticate=args.drive_auth)
    regions = read_regions(regions_file, args.regions_layer, args.region_id_field)
    geometry, name, _ = pick_region(regions, args.region_id, args.region_id_field)
    print(f"Región {args.region_id}: {name}")
    wanted = None
    if args.tiles_index:
        index_file = fetch_vector(args.tiles_index, work / "vectors", authenticate=args.drive_auth)
        wanted = tiles_for_region(geometry, index_file, args.tile_field)
    try:
        result = prepare_region(client, settings, geometry=geometry, region_id=args.region_id, month=args.month,
                                wanted=wanted, resolution_m=args.resolution_m, crs=args.crs, extras=tuple(args.bands),
                                build_missing=args.build_missing, out_dir=args.out_dir, keep_chunks=args.keep_chunks,
                                log=lambda message: print(message, flush=True))
    except PrepareError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)
    print(f"\nListo en {result['seconds']} s · {result['valid_pixels']:,} píxeles con dato · "
          f"{result['shape'][1]}×{result['shape'][0]}")
    print(f'MOSAIC_PATH = "{result["path"]}"')
    if result.get("gcs_manifest"):
        print("Archivo regional GCS:", result["gcs_manifest"])
    return result


if __name__ == "__main__":
    # Toma también la carpeta de tiles actual en kernels de Colab ya abiertos.
    import importlib
    importlib.invalidate_caches()
    for name in ("s2gcs.mosaic.bands", "s2gcs.mosaic.timing", "s2gcs.mosaic.warp", "s2gcs.mosaic.compose", "s2gcs.mosaic.outputs",
                 "s2gcs.mosaic.tile", "s2gcs.mosaic.benchmark",
                 "s2gcs.mosaic.publish", "s2gcs.mosaic.fetch", "s2gcs.mosaic.batch",
                 "s2gcs.mosaic.region", "s2gcs.mosaic.regional_archive", "s2gcs.mosaic.prepare", "s2gcs.mosaic.catalog"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    main(None if "__file__" in globals() else [])
