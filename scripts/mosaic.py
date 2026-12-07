"""Compuesto mensual por tile MGRS a partir de las escenas archivadas en GCS, escrito como chunks para el ensamblaje M2.

Colab:
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 19NEC 18NYG
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --method median --mask-classes 8 9 10
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --bands core          # blue green red nir swir1 swir2
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --bands red nir swir2
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --warp index
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 19NEC --compare-warp
  %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 19NEC --crop 3800 3800 3072 --compare-warp

Los tiles de salida van a mosaic.output_root/<MÉTODO>/<AAAA_MM>/_month_tiles/.
Esta carpeta está separada de CHUNKS/ de M1 y COG/ de M2 dentro del mismo mes.
Por tile: descarga las bandas y SCL de sus escenas, conserva por píxel la observación con el menor NBR
(minnbr) o la mediana, escribe un GeoTIFF Int16 por banda más dayOfYear en la malla nacional EPSG:4326 a 10 m
(las bandas de 20 m se llevan a 10 m con vecino más cercano) y los sube con un manifiesto. Un tile ya
publicado se salta, así que una corrida se puede repetir.
Warp (mosaic.warp o --warp): gdal (un warp de GDAL por banda y escena, el valor por defecto) o index (el píxel de origen
de cada píxel de salida se calcula una vez por ventana y malla y se reutiliza; luego cada banda es una lectura y una búsqueda).
--compare-warp compone el tile (o el --crop) con ambos, imprime el tiempo de cada paso y cuántos píxeles
difieren, y no sube nada; las ventanas se comparan de a un grupo, así que la memoria no crece con el tile.
Bandas (mosaic.bands o --bands): cualquiera de blue green red rededge1 rededge2 rededge3 nir nir08 swir1 swir2, o los
grupos all (por defecto, las diez) y core (blue green red nir swir1 swir2). NIR y SWIR2 siempre se leen
para el puntaje NBR, se escriban o no.
Se imprimen la utilización de CPU, la RAM del sistema, la utilización de GPU y la VRAM al inicio, cada 10 minutos y al salir.
El cálculo del mosaico usa CPU (NumPy/Rasterio); las métricas de GPU describen todo el dispositivo.

Prueba local con escenas que ya están en disco (carpetas con scene_inputs.json); no se sube nada:
  python mosaic.py --month 2026-01 --tile 18NYG --local-scenes /data/sceneA /data/sceneB --out-dir /data/out
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.config import ConfigError, MOSAIC_METHODS, load_settings, validate  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--month", required=True, help="AAAA-MM")
    parser.add_argument("--tiles", nargs="+", help="solo estos tiles MGRS; por defecto todos los tiles con escenas ese mes")
    parser.add_argument("--limit-tiles", type=int, help="solo los primeros N tiles")
    parser.add_argument("--source", default="earth-search", help="carpeta de la fuente en GCS")
    parser.add_argument("--method", choices=MOSAIC_METHODS)
    parser.add_argument("--mask-classes", nargs="+", type=int, metavar="CODE",
                        help="clases SCL excluidas; por defecto las de la configuración (8 9)")
    parser.add_argument("--warp", choices=("gdal", "index"), help="método de warp; por defecto el de la configuración (gdal)")
    parser.add_argument("--compare-warp", action="store_true",
                        help="compone el tile (o el --crop) con ambos métodos de warp y compara tiempo y píxeles; no sube nada")
    parser.add_argument("--bands", nargs="+", metavar="BAND",
                        help="bandas a escribir: nombres o los grupos all, core. Por defecto las de la configuración (all)")
    parser.add_argument("--output-root", help="gs://bucket/prefijo para los chunks")
    parser.add_argument("--gcs-root", help="gs://bucket/prefijo del archivo de escenas; por defecto gcs.root")
    parser.add_argument("--work-dir")
    parser.add_argument("--workers", type=int, help="ventanas procesadas a la vez")
    parser.add_argument("--crop", nargs=3, type=int, metavar=("ROW", "COL", "SIZE"),
                        help="solo una ventana del tile, en píxeles de la malla; no se sube nada")
    parser.add_argument("--keep-scenes", action="store_true", help="conserva las escenas descargadas y los archivos de chunks")
    parser.add_argument("--local-scenes", nargs="+", help="carpetas de escenas con scene_inputs.json, sin GCS")
    parser.add_argument("--tile", help="tile de las escenas locales")
    parser.add_argument("--out-dir", help="dónde van los chunks locales")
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
        overrides = {"method": args.method, "mask_classes": args.mask_classes, "output_root": args.output_root,
                     "work_dir": args.work_dir, "workers": args.workers, "warp": args.warp}
        if args.bands:
            from s2gcs.mosaic.bands import resolve_bands
            overrides["bands"] = list(resolve_bands(args.bands))
        mosaic = dataclasses.replace(settings.mosaic, **{k: v for k, v in overrides.items() if v is not None})
        settings = dataclasses.replace(settings, mosaic=mosaic)
        if args.gcs_root:
            settings = dataclasses.replace(settings, gcs=dataclasses.replace(settings.gcs, root=args.gcs_root))
        settings = validate(settings)
        from s2gcs.months import month_range
        month_range(args.month)
    except (ConfigError, ValueError) as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)

    if settings.run.install_dependencies and not args.no_install:
        from s2gcs.deps import install_mask_dependencies
        install_mask_dependencies(["scl"])

    from s2gcs.resources import resource_monitor
    print("Mosaico: cálculo en CPU (NumPy/Rasterio). GPU: métricas del dispositivo completo.", flush=True)
    with resource_monitor():
        return run_monitored(args, settings)


def run_monitored(args, settings):
    if args.local_scenes:
        return run_local(args, settings)

    tiles = None
    if args.tiles:
        from s2gcs.tiles import normalize_tiles
        try:
            tiles = normalize_tiles(args.tiles)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(2)
    from s2gcs.deps import ensure_gcs_client
    ensure_gcs_client()
    from s2gcs.gcs import authenticate
    from s2gcs.mosaic.batch import run_month
    client = authenticate(settings.gcs.project)
    try:
        report = run_month(client, settings, args.month, tiles=tiles, source=args.source,
                           limit_tiles=args.limit_tiles, keep=args.keep_scenes, crop=args.crop,
                           compare=args.compare_warp)
    finally:
        client.close()
    print("\n" + Path(report["markdown"]).read_text() if report["tiles"] else "No hay escenas completas ese mes.")
    failed = [row["tile"] for row in report["tiles"] if row["status"] == "failed"]
    if failed:
        print("Fallaron:", ", ".join(failed), "· vuelva a ejecutar el mismo comando para reanudar.")
    return report


def run_local(args, settings):
    from s2gcs.mosaic.compose import SceneSource
    from s2gcs.mosaic.tile import compose_tile
    from s2gcs.tiles import tile_of
    scenes = [SceneSource.from_record(Path(folder) / "scene_inputs.json") for folder in args.local_scenes]
    tile = args.tile or tile_of(scenes[0].product_id)
    if not tile or not args.out_dir:
        print("Con --local-scenes indique --out-dir y --tile (si el producto no trae la tesela).", file=sys.stderr)
        raise SystemExit(2)
    cfg = settings.mosaic
    if args.compare_warp:
        from s2gcs.mosaic.benchmark import compare_backends, format_comparison
        result = compare_backends(scenes, mask_classes=cfg.mask_classes, bands=cfg.bands, method=cfg.method,
                                  window=cfg.window, workers=cfg.workers, crop=args.crop)
        print(format_comparison(result))
        return result
    info = compose_tile(scenes, args.out_dir, tile=tile, month=args.month, method=cfg.method,
                        mask_classes=cfg.mask_classes, country=cfg.country, window=cfg.window,
                        workers=cfg.workers, compression=cfg.compression, crop=args.crop, bands=cfg.bands,
                        warp=cfg.warp)
    sizes = {band: Path(path).stat().st_size for band, path in info["files"].items()}
    print(f"{tile}: {info['valid_pct']}% de píxeles con dato · {info['seconds']} s")
    for band, path in info["files"].items():
        print(f"  {band:<9} {sizes[band] / 1e6:8.2f} MB  {path}")
    print(f"  total     {sum(sizes.values()) / 1e6:8.2f} MB")
    return info


if __name__ == "__main__":
    # %run conserva los módulos importados: se recargan los escritores/lectores tras reemplazar el ZIP.
    import importlib
    importlib.invalidate_caches()
    for name in ("s2gcs.mosaic.bands", "s2gcs.mosaic.timing", "s2gcs.mosaic.warp", "s2gcs.mosaic.compose", "s2gcs.mosaic.outputs",
                 "s2gcs.mosaic.tile", "s2gcs.mosaic.benchmark",
                 "s2gcs.mosaic.publish", "s2gcs.mosaic.fetch", "s2gcs.mosaic.batch",
                 "s2gcs.mosaic.region", "s2gcs.mosaic.regional_archive", "s2gcs.mosaic.prepare", "s2gcs.mosaic.catalog"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    main(None if "__file__" in globals() else [])
