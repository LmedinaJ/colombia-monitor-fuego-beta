"""Corrida automática de un mes: escenas, modelo, clasificación, GCS y GEE."""
from __future__ import annotations

import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from .daily_classify import _refuse_lags
from .fire_rf import list_models, load_bundle_gcs, load_training, save_bundle_gcs, train_rf
from .monitor_config import MonitorConfig, MonitorConfigError, local_path
from .region_scenes import (download_gcs_file, load_region, month_scenes, overlapping_tiles, region_tiles,
                            tile_footprints, tile_layer)
from .rf_export import gcs_results, ingest_to_gee, model_properties
from .months import month_range
from .sample_files import latest_sets, list_sample_files
from .units import DEFAULT_PIXEL_M, hectares



class ModeloNoEncontrado(RuntimeError):
    pass


def tag_of(config: MonitorConfig, region_id: int, pixel_m=None) -> str:
    """Igual que el TAG del cuaderno: región, clases SCL excluidas y tamaño de píxel. Sin pixel_m no lleva el tamaño
    y sirve para buscar lo clasificado a cualquiera."""
    tag = f"r{region_id:02d}_scl{''.join(map(str, config.clasificacion.excluir_scl))}"
    return f"{tag}_{int(pixel_m)}m" if pixel_m else tag


def results_uri(config: MonitorConfig, region_id: int) -> str:
    return f"{config.rutas.resultados.rstrip('/')}/r{region_id:02d}_{config.corrida.mes}"


def work_dir(config: MonitorConfig) -> Path:
    return local_path(config, config.rutas.trabajo)


# regiones

def load_regions(config: MonitorConfig, client) -> list[tuple]:
    """[(número, nombre, geometría)] de las regiones que pide la configuración."""
    from .mosaic.regions import read_regions
    source = config.rutas.regiones
    path = (download_gcs_file(client, source, work_dir(config) / "regiones") if source.startswith("gs://")
            else local_path(config, source))
    table = read_regions(path, id_field="region", name_field="region_nam")
    available = sorted(int(n) for n in table["region"])
    wanted = available if config.corrida.regiones == "todas" else config.corrida.regiones
    missing = [n for n in wanted if n not in available]
    if missing:
        raise MonitorConfigError(f"Las regiones {missing} no están en el archivo de regiones. Hay: {available}.")
    regions = []
    for number in wanted:
        geometry, name = load_region(path, number)
        regions.append((number, name, geometry))
    return regions


# modelos

def model_name_for(config: MonitorConfig, region_id: int) -> str:
    return config.modelo.nombre if config.modelo.modo == "unico" else config.modelo.por_region[region_id]


def model_uri(config: MonitorConfig, name: str) -> str:
    return f"{config.rutas.modelos.rstrip('/')}/{name}.joblib"


def sample_files_for(config: MonitorConfig, region_id: int, sets: str = "all") -> list[str]:
    """Muestras para entrenar: todas las de la carpeta, o solo las de la región con un modelo por región.
    Si una región y mes tienen varios juegos de muestras (ids 0001, 0004, ...), con sets="all" se usan todos (un
    juego puede completar a otro, por ejemplo uno solo de no fuego) y con sets="latest" solo el más reciente."""
    rows = list_sample_files(local_path(config, config.rutas.muestras))
    if sets == "latest":
        rows = latest_sets(rows)
    if config.modelo.modo == "por_region":
        rows = [row for row in rows if row["region"] == region_id]
    return [row["path"] for row in rows]


def get_model(config: MonitorConfig, client, write_client, name: str, region_id: int, cache: dict, log=print):
    """El modelo de GCS. Si no está y entrenar_si_falta es true, se entrena con las muestras y se guarda."""
    if name in cache:
        return cache[name]
    uri = model_uri(config, name)
    try:
        bundle = load_bundle_gcs(client, uri)
        log(f"Modelo {name}: leído de GCS")
    except FileNotFoundError:
        if not config.modelo.entrenar_si_falta:
            have = ", ".join(row["name"] for row in list_models(client, config.rutas.modelos)) or "ninguno"
            raise ModeloNoEncontrado(
                f"No existe el modelo {name} en {config.rutas.modelos}. Hay: {have}. "
                "Con entrenar_si_falta = true en [modelo] se entrena con las muestras.") from None
        files = sample_files_for(config, region_id)
        if not files:
            raise ModeloNoEncontrado(f"No existe el modelo {name} y no hay muestras en "
                                     f"{local_path(config, config.rutas.muestras)} para entrenarlo.") from None
        log(f"Modelo {name}: no está en GCS, se entrena con {len(files)} archivos de muestras")
        e = config.entrenamiento
        bundle, cv = train_rf(load_training(files), n_estimators=e.arboles, max_depth=e.profundidad or None,
                              min_samples_leaf=e.minimo_por_hoja)
        bundle["name"] = name
        if not cv.empty:
            overall = cv.iloc[-1]
            log(f"Validación espacial: f1 {overall['f1']}, recall {overall['recall']}, precisión {overall['precision']}")
        try:
            save_bundle_gcs(write_client, bundle, uri)
            log(f"Modelo guardado en {uri}")
        except FileExistsError:
            log(f"El modelo {name} apareció en GCS mientras se entrenaba: se deja el de GCS")
    _refuse_lags(bundle)
    cache[name] = bundle
    return bundle


def model_exists(config: MonitorConfig, client, name: str) -> bool:
    return any(row["name"] == name for row in list_models(client, config.rutas.modelos))


# descarga

def tiles_of_regions(config: MonitorConfig, client, regions: list[tuple]) -> list[str]:
    """Los tiles que tocan las regiones, con la malla de tiles de Colombia (colombia_tiles.geojson). Si la malla no
    está, a partir de las escenas del mes de referencia."""
    layer = tile_layer()
    if layer:
        tiles = set()
        for _, _, geometry in regions:
            tiles |= region_tiles(geometry, layer)
        if tiles:
            return sorted(tiles)
    scenes = month_scenes(client, config.rutas.escenas, config.descarga.mes_referencia)
    footprints = tile_footprints(client, config.rutas.escenas, scenes)
    tiles = set()
    for _, _, geometry in regions:
        tiles |= overlapping_tiles(footprints, geometry)
    if not tiles:
        raise MonitorConfigError("No se encontraron tiles para las regiones con el mes de referencia "
                                 f"{config.descarga.mes_referencia}. Pon los tiles en [descarga] tiles.")
    return sorted(tiles)


# escenas de la fuente

def source_scenes(config: MonitorConfig, geometry, tiles: list[str]) -> list[dict]:
    """Escenas del mes en el catálogo (fuente) que tocan la región, por fecha. Solo las primeras si hay max_escenas."""
    from shapely.geometry import shape
    from .stac import list_scenes
    start, end = month_range(config.corrida.mes)
    found = list_scenes(config.descarga.fuente, start, end, tiles)
    rows = [dict(day=scene.acquisition[:10], tile=scene.tile, product=scene.key, scene=scene)
            for scene in found if shape(scene.geometry).intersects(geometry)]
    rows.sort(key=lambda r: (r["day"], r["tile"], r["product"]))
    return rows[:config.corrida.max_escenas] if config.corrida.max_escenas else rows


_windows: dict = {}


def _windows_for(config: MonitorConfig, client, bundle, month: str):
    """El MonthWindows del mes si el modelo usa ventanas (se reutiliza entre escenas del mismo mes); si no, None."""
    from .month_windows import WINDOW_FEATURES, MonthWindows, gcs_locator
    from .scene_access import SceneArchive
    if not any(name in WINDOW_FEATURES for name in (bundle.get("features") or ())):
        return None
    root = config.rutas.escenas.rstrip("/").removesuffix("/SINGLE_MOSAICS")
    key = (root, month)
    if key not in _windows:
        _windows[key] = MonthWindows(gcs_locator(client, root), month, cache_dir=work_dir(config) / "ventanas_estandar",
                                     env=SceneArchive(client, config.rutas.escenas).read_env,
                                     features=bundle.get("features"))
    return _windows[key]


def fetch_and_classify(config: MonitorConfig, client, write_client, scene: dict, geometry, bundle, *, tag: str,
                       out_uri: str, existing: set, log=print) -> dict:
    """Baja la escena de la fuente, la clasifica de disco, sube el resultado y borra los archivos locales.
    Si el resultado ya está en GCS (y no se pide reemplazar) no baja nada."""
    from .daily_classify import classify_downloaded
    from .download import download_scene
    from .stac import calibrated_assets, product_uri
    k, d = config.clasificacion, config.descarga
    name = f"rf_{tag}_{scene['day']}_{scene['tile']}_{scene['product']}.tif"
    if name in existing and not k.reemplazar:
        return dict(file=name, status="exists")
    item = scene["scene"].item
    assets, calibration, _ = calibrated_assets(item, d.fuente)
    folder = work_dir(config) / "descarga" / scene["product"]
    try:
        files, metrics = download_scene(assets, calibration, folder, label=scene["product"][:40], workers=d.trabajadores,
                                        attempts=3)
        log(f"  descarga: {metrics['output_bytes'] / 1e6:.0f} MB en {metrics['download_s']:.0f} s")
        if d.guardar_en_gcs:
            from .gcs import upload_scene
            upload_scene(write_client, config.rutas.escenas, files, product_id=product_uri(item),
                         acquisition=scene["scene"].acquisition, geometry=scene["scene"].geometry, source=d.fuente,
                         workers=6, chunk_mib=8, attempts=3)
        result = classify_downloaded(folder, calibration, geometry, bundle, work_dir(config) / "clasificacion", out_uri,
                                     name, write_client=write_client, threshold=k.umbral, exclude=tuple(k.excluir_scl),
                                     overwrite=k.reemplazar, tile=scene["tile"],
                                     windows=_windows_for(config, client, bundle, scene["day"][:7]))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if result["status"] == "done" and name in existing:
        result["status"] = "overwritten"
    return result


# una región

def process_region(config: MonitorConfig, client, write_client, region: tuple, bundle, tiles: list[str], *, ee=None,
                   log=print) -> list[dict]:
    """Procesa las escenas de una región una por una: la baja, la clasifica, sube el resultado a GCS y crea su imagen
    de GEE antes de seguir con la siguiente."""
    region_id, _, geometry = region
    tag = tag_of(config, region_id, bundle.get("pixel_m") or DEFAULT_PIXEL_M)
    out_uri = results_uri(config, region_id)
    rows = []
    scenes = source_scenes(config, geometry, tiles)
    existing = {row["file"] for row in gcs_results(client, out_uri, tag=tag).to_dict("records")}
    log(f"Región {region_id}: {len(scenes)} escenas en {config.descarga.fuente}")
    for number, scene in enumerate(scenes, 1):
        row = dict(region=region_id, fecha=scene["day"], tile=scene["tile"], clasificacion="", gee="",
                   fuego_ha=None, segundos=None, error="")
        started = time.time()
        try:
            done = fetch_and_classify(config, client, write_client, scene, geometry, bundle, tag=tag, out_uri=out_uri,
                                      existing=existing, log=log)
            row["clasificacion"] = done["status"]
            if done["status"] in ("done", "overwritten"):
                row["fuego_ha"] = round(hectares(done["fire_pixels"], done.get("pixel_m", DEFAULT_PIXEL_M)), 1)
            if done["status"] in ("done", "overwritten", "exists"):
                table = gcs_results(client, out_uri, tag=tag)
                table = table[table["file"] == done["file"]]
                assets = ingest_to_gee(table, config.rutas.gee_coleccion, dry_run=config.salida.gee == "prueba", ee=ee,
                                       overwrite=config.clasificacion.reemplazar, properties=model_properties(bundle))
                row["gee"] = str(assets["status"].iloc[0]) if len(assets) else "sin archivo"
        except Exception as exc:   # una escena con problema no detiene la corrida
            row["error"] = f"{type(exc).__name__}: {exc}"
            log(f"Región {region_id} {scene['day']} {scene['tile']}: error, {row['error']}")
        row["segundos"] = round(time.time() - started, 1)
        rows.append(row)
        log(f"  {number}/{len(scenes)} {scene['day']} {scene['tile']}: {row['clasificacion'] or 'error'}, "
            f"GEE {row['gee'] or '-'}, {row['segundos']} s")
    return rows


# todo el mes

def run_monitor(config: MonitorConfig, client, write_client, *, ee=None, log=print) -> pd.DataFrame:
    """Corre el mes: descarga si se pide, y por cada región el modelo, la clasificación, GCS y GEE.
    Devuelve el informe, una fila por escena, y lo guarda como CSV en la carpeta de trabajo."""
    regions = load_regions(config, client)
    log(f"Mes {config.corrida.mes}, regiones {[r[0] for r in regions]}, GEE: {config.salida.gee}")
    tiles = [str(t) for t in config.descarga.tiles] or tiles_of_regions(config, client, regions)
    log(f"Tiles: {len(tiles)}")
    cache, rows = {}, []
    for region in regions:
        name = model_name_for(config, region[0])
        try:
            bundle = get_model(config, client, write_client, name, region[0], cache, log)
        except ModeloNoEncontrado as exc:
            log(f"Región {region[0]}: {exc}")
            rows.append(dict(region=region[0], error=str(exc)))
            continue
        rows += process_region(config, client, write_client, region, bundle, tiles, ee=ee, log=log)
    report = pd.DataFrame(rows)
    folder = work_dir(config) / "informes"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"corrida_{config.corrida.mes}_{datetime.now():%Y%m%d-%H%M%S}.csv"
    report.to_csv(path, index=False)
    log(f"Informe: {path}")
    return report


def plan(config: MonitorConfig, client, log=print) -> pd.DataFrame:
    """Lo que haría la corrida, sin hacerlo: escenas, resultados que ya hay y estado del modelo, por región."""
    rows = []
    regions = load_regions(config, client)
    tiles = [str(t) for t in config.descarga.tiles] or tiles_of_regions(config, client, regions)
    for region_id, name, geometry in regions:
        scenes = source_scenes(config, geometry, tiles)
        done = gcs_results(client, results_uri(config, region_id), tag=tag_of(config, region_id))
        model = model_name_for(config, region_id)
        have = model_exists(config, client, model)
        rows.append(dict(region=region_id, nombre=name, escenas=len(scenes), ya_clasificadas=len(done), modelo=model,
                         modelo_en_gcs=have if have else ("se entrena" if config.modelo.entrenar_si_falta else "NO EXISTE")))
    return pd.DataFrame(rows)
