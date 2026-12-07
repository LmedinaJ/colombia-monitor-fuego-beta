"""Panel en el notebook: elegir una región y un mes entre los datos disponibles, preparar el mosaico de la
región y abrir el canvas de entrenamiento para dibujar muestras y clasificar.

Colab, incluido un notebook independiente sin configuración de workflow:
  %run /content/s2_gcs_pipeline/scripts/panel.py
Un botón prepara o reutiliza el mosaico regional y abre el mapa de dibujo y clasificación.
Usa workflow, PARAMETERS y RF_PARAMETERS del notebook cuando existen. Opciones:
  %run /content/s2_gcs_pipeline/scripts/panel.py --out-dir /content/drive/MyDrive/FuegoMonitor/mosaicos --drive-auth

Desde Python:
  import sys; sys.path.insert(0, "/content/s2_gcs_pipeline")
  from panel import show_panel
  panel = show_panel(workflow=workflow, parameters=PARAMETERS, rf_parameters=RF_PARAMETERS)
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.config import ConfigError, load_settings, validate  # noqa: E402
from s2gcs.mosaic.storage import DEFAULT_GEE_FOLDER  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--regions", help="ZIP de regiones, GeoPackage o id de archivo de Drive; por defecto el del workflow, "
                                         "si no mosaic.regions de la configuración")
    parser.add_argument("--regions-layer")
    parser.add_argument("--region-id-field", default="id_monitor")
    parser.add_argument("--drive-auth", action="store_true", help="autentica en Colab para leer archivos privados de Drive")
    parser.add_argument("--out-dir", default="/content/mosaic_work/regions", help="dónde se escriben los mosaicos de región")
    parser.add_argument("--drive-root", help="muestras/modelos/resultados persistentes; por defecto DRIVE_ROOT o MyDrive/FuegoMonitor")
    parser.add_argument("--gee-project", help="proyecto de Earth Engine en Cloud; por defecto GEE_PROJECT o gcs.project")
    parser.add_argument("--gee-folder", help="carpeta de resultados regionales de GEE; debajo se crea una ImageCollection por modelo")
    parser.add_argument("--output-root", help="gs://... donde están los compuestos de tile; por defecto mosaic.output_root")
    parser.add_argument("--source", default="earth-search")
    parser.add_argument("--no-install", action="store_true")
    return parser.parse_args(argv)


def show_panel(*, workflow=None, parameters=None, rf_parameters=None, config=None, regions=None, regions_layer=None,
               region_id_field="id_monitor", drive_auth=False, out_dir="/content/mosaic_work/regions",
               output_root=None, source="earth-search", install=True, drive_root=None,
               gee_folder=DEFAULT_GEE_FOLDER, gee_project=None):
    settings = validate(load_settings(config or HERE / "config" / "config.toml"))
    if output_root:
        settings = dataclasses.replace(settings, mosaic=dataclasses.replace(settings.mosaic, output_root=output_root))
        settings = validate(settings)
    if install and settings.run.install_dependencies:
        from s2gcs.deps import install_panel_dependencies
        install_panel_dependencies()
    from s2gcs.deps import ensure_gcs_client
    ensure_gcs_client()
    from s2gcs.gcs import authenticate
    from s2gcs.mosaic.panel import open_panel
    from s2gcs.mosaic.regions import fetch_vector, read_regions
    from s2gcs.mosaic.storage import DEFAULT_DRIVE_ROOT, mount_drive
    drive_root = mount_drive(drive_root or getattr(workflow, "archive_dir", None) or DEFAULT_DRIVE_ROOT)
    existing_regions = getattr(workflow, "regions_path", None)
    source_file = regions or (existing_regions if existing_regions and Path(existing_regions).is_file()
                              else settings.mosaic.regions)
    regions_file = fetch_vector(str(source_file), Path(settings.mosaic.work_dir) / "vectors", authenticate=drive_auth)
    frame = read_regions(regions_file, regions_layer, region_id_field)
    client = authenticate(settings.gcs.project)
    return open_panel(settings, client, frame, workflow=workflow, parameters=parameters, rf_parameters=rf_parameters,
                      source=source, out_dir=out_dir, id_field=region_id_field, drive_root=drive_root,
                      gee_folder=gee_folder, gee_project=gee_project)


def main(argv=None):
    args = parse_args(argv)
    names = {}
    try:
        from IPython import get_ipython
        shell = get_ipython()
        names = dict(shell.user_ns) if shell is not None else {}
    except ImportError:
        pass
    try:
        return show_panel(workflow=names.get("workflow"), parameters=names.get("PARAMETERS"),
                          rf_parameters=names.get("RF_PARAMETERS"), config=args.config, regions=args.regions,
                          regions_layer=args.regions_layer, region_id_field=args.region_id_field,
                          drive_auth=args.drive_auth, out_dir=args.out_dir, output_root=args.output_root,
                          source=args.source, install=not args.no_install,
                          drive_root=args.drive_root or names.get("DRIVE_ROOT"),
                          gee_folder=args.gee_folder or names.get("GEE_ASSET_FOLDER", DEFAULT_GEE_FOLDER),
                          gee_project=args.gee_project or names.get("GEE_PROJECT"))
    except ConfigError as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    # %run ejecuta este archivo de nuevo, pero las importaciones normales quedan en caché en Colab.
    # Toma un ZIP de subida actualizado sin borrar los mosaicos preparados ni reiniciar el entorno.
    importlib.invalidate_caches()
    for name in ("s2gcs.deps", "s2gcs.gcs", "s2gcs.mosaic.bands", "s2gcs.mosaic.timing", "s2gcs.mosaic.warp", "s2gcs.mosaic.compose", "s2gcs.mosaic.outputs",
                 "s2gcs.mosaic.tile", "s2gcs.mosaic.benchmark",
                 "s2gcs.mosaic.publish", "s2gcs.mosaic.fetch", "s2gcs.mosaic.batch",
                 "s2gcs.mosaic.region", "s2gcs.mosaic.regional_archive", "s2gcs.mosaic.prepare", "s2gcs.mosaic.catalog", "s2gcs.mosaic.canvas", "s2gcs.mosaic.storage",
                 "s2gcs.mosaic.panel"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    main(None if "__file__" in globals() else [])
