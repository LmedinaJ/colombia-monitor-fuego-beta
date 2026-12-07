"""Escenas de una región de monitoreo en el archivo de GCS. Solo lectura."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audit import scene_issue
from .config import split_gcs_root
from .scene_access import SceneArchive


def list_tiles(client, root: str) -> list[str]:
    """Carpetas de tiles MGRS bajo root."""
    bucket, base = split_gcs_root(root)
    prefix = base + "/" if base else ""
    listing = client.list_blobs(bucket, prefix=prefix, delimiter="/")
    list(listing)
    names = (name[len(prefix):].strip("/") for name in listing.prefixes)
    return sorted(name for name in names if not name.startswith("_"))


TILE_LAYER = Path(__file__).resolve().parent.parent / "config" / "colombia_tiles.geojson"
_layer_cache: dict = {}


def tile_layer(path=TILE_LAYER) -> dict:
    """{tile: huella nominal} de los 167 tiles Sentinel-2 de Colombia, de la malla de teselado de la ESA
    (colombia_tiles.geojson). Vacío cuando el archivo no está."""
    key = str(path)
    if key not in _layer_cache:
        path = Path(path)
        if path.is_file():
            import geopandas as gpd
            _layer_cache[key] = {row["tile"]: row.geometry for _, row in gpd.read_file(path).iterrows()}
        else:
            _layer_cache[key] = {}
    return _layer_cache[key]


def region_tiles(geometry, layer: dict | None = None) -> set:
    """Tiles de la malla que comparten área con la región, estén o no en GCS."""
    return overlapping_tiles(tile_layer() if layer is None else layer, geometry)


def month_scenes(client, root: str, month: str, tiles=None, workers: int = 16) -> list[dict]:
    """Todas las escenas de un mes (AAAA-MM), con una marca para las que tienen todos sus archivos."""
    bucket, base = split_gcs_root(root)
    prefix = base + "/" if base else ""
    tiles = list(tiles) if tiles else list_tiles(client, root)

    def one(tile):
        found = {}
        for blob in client.list_blobs(bucket, prefix=f"{prefix}{tile}/{month}-"):
            parts = blob.name[len(prefix):].split("/")
            if len(parts) != 6:
                continue
            _, day, source, level, product, name = parts
            found.setdefault((day, source, level, product), {})[name] = int(blob.size or 0)
        return tile, found

    scenes = []
    with ThreadPoolExecutor(workers) as pool:
        for tile, found in pool.map(one, tiles):
            for (day, source, level, product), files in sorted(found.items()):
                scenes.append(dict(tile=tile, day=day, source=source, level=level, product=product,
                                   complete=scene_issue(files) is None))
    return scenes


def tile_footprints(client, root: str, scenes: list[dict], workers: int = 16) -> dict:
    """{tile: huella} a partir del manifiesto de una escena por tile."""
    from shapely.geometry import shape
    archive = SceneArchive(client, root)
    first = {}
    for scene in scenes:
        if scene["complete"]:
            first.setdefault(scene["tile"], scene)

    def read(item):
        tile, scene = item
        blob = client.bucket(archive.bucket).get_blob(f"{archive.folder(scene)}/manifest.json")
        geometry = json.loads(blob.download_as_bytes(timeout=60)).get("geometry") if blob else None
        return tile, shape(geometry) if geometry else None

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(read, first.items()))


def overlapping_tiles(footprints: dict, geometry) -> set:
    """Tiles cuya huella comparte área con la geometría de la región."""
    return {tile for tile, area in footprints.items()
            if area is not None and area.intersection(geometry).area > 0}


def region_scenes(client, root: str, geometry, month: str, tiles=None) -> list[dict]:
    """Escenas completas del mes cuyo tile se traslapa con la geometría de la región (EPSG:4326)."""
    scenes = month_scenes(client, root, month, tiles)
    hit = overlapping_tiles(tile_footprints(client, root, scenes), geometry)
    return [scene for scene in scenes if scene["complete"] and scene["tile"] in hit]


def month_status(client, root: str, geometry, month: str, tiles=None, layer: dict | None = None) -> dict:
    """Lo que hay en GCS para una región y un mes, sin fallar cuando no hay nada. Los tiles que necesita la región
    salen de la malla de tiles (region_tiles, con layer o la incluida); si no hay malla, de los
    manifiestos de las escenas.
    Claves: scenes (las completas de esos tiles), footprints y hit (tiles del mes y los que tocan la
    región), expected y missing (tiles que necesita la región, y los que no tienen escena completa), counts (todas,
    que tocan, incompletas) y message (qué hacer cuando algo falta)."""
    import pandas as pd
    every = month_scenes(client, root, month, tiles)
    footprints = tile_footprints(client, root, every) if every else {}
    expected = region_tiles(geometry, layer)
    hit = expected or (overlapping_tiles(footprints, geometry) if footprints else set())
    touching = [scene for scene in every if scene["tile"] in hit]
    scenes = [scene for scene in touching if scene["complete"]]
    incomplete = len(touching) - len(scenes)
    missing = sorted(hit - {scene["tile"] for scene in scenes}) if expected else []
    start = pd.Period(month).start_time.strftime("%Y-%m-%d")
    end = (pd.Period(month) + 1).start_time.strftime("%Y-%m-%d")
    if scenes:
        message = f"{len(scenes)} escenas de {month} tocan la región" + (
            f" ({incomplete} más están incompletas y no se usan)" if incomplete else "")
        if missing:
            message += f". Sin escenas completas en los tiles {', '.join(missing)}"
    elif not every:
        message = (f"No hay escenas de {month} en GCS. Descárgalas con run.py (sección 2): "
                   f"--start-date {start} --end-date {end}")
    elif not touching:
        message = (f"Hay {len(every)} escenas de {month} en {len({s['tile'] for s in every})} tiles, "
                   "pero ninguno toca la región. Faltan los tiles de esa zona: descárgalos con run.py (sección 2).")
    else:
        message = (f"{len(touching)} escenas de {month} tocan la región, pero todas están incompletas "
                   "(faltan archivos). Revísalas con audit.py o descárgalas otra vez con run.py.")
    return dict(scenes=scenes, footprints=footprints, hit=hit, expected=expected, missing=missing, message=message,
                counts=dict(all=len(every), touching=len(touching), incomplete=incomplete))


def resolve_tiles(spec, status: dict, layer: dict | None = None) -> list[str]:
    """Tiles a revisar: None -> los que toca la región, "todos" -> los 167 de Colombia, o la lista dada."""
    if isinstance(spec, str):
        if spec.lower() != "todos":
            return [spec]
        return sorted(tile_layer() if layer is None else layer)
    return sorted(spec or status.get("expected") or status.get("hit") or ())


def catalogue_gap(client, root: str, month: str, tiles, source: str = "earth-search", search=None) -> dict:
    """Compara lo que tiene el catálogo para estos tiles en un mes con lo que GCS tiene completo, y cuenta lo que
    falta. Una adquisición cuenta como presente en GCS cuando hay una escena completa del mismo tile, día y satélite
    (el nombre del producto puede diferir entre catálogos). Las que faltan no están descargadas o están incompletas.
    search(source, start, end, tiles) devuelve escenas con tile, acquisition y key; por defecto la búsqueda
    en el catálogo del propio pipeline, que es la que usa run.py. Claves: catalogue, in_gcs, missing, absent, incomplete,
    tiles_missing, by_tile y text."""
    import pandas as pd
    from datetime import datetime, timezone
    tiles = sorted(tiles)
    if search is None:
        from .deps import ensure_catalog_client
        from .stac import list_scenes
        ensure_catalog_client()
        layer = tile_layer()
        known = [layer[tile] for tile in tiles if tile in layer]
        bbox = None
        if known:   # buscar solo el área de estos tiles, no toda Colombia
            from shapely.ops import unary_union
            bbox = unary_union(known).bounds

        def search(source, start, end, tiles):
            return list_scenes(source, start, end, tiles, bbox=bbox)
    start = pd.Period(month).start_time.strftime("%Y-%m-%d")
    end = (pd.Period(month) + 1).start_time.strftime("%Y-%m-%d")
    found = search(source, start, end, tiles)
    stored = month_scenes(client, root, month, tiles)
    complete = {(s["tile"], s["day"], s["product"][:3]) for s in stored if s["complete"]}
    present = {(s["tile"], s["day"], s["product"][:3]) for s in stored}

    by_tile: dict = {tile: dict(tile=tile, catalogue=0, in_gcs=0, absent=0, incomplete=0) for tile in tiles}
    for scene in found:
        day = datetime.fromisoformat(scene.acquisition.replace("Z", "+00:00")).astimezone(timezone.utc).strftime("%Y-%m-%d")
        key = (scene.tile, day, scene.key[:3])
        row = by_tile.setdefault(scene.tile, dict(tile=scene.tile, catalogue=0, in_gcs=0, absent=0, incomplete=0))
        row["catalogue"] += 1
        if key in complete:
            row["in_gcs"] += 1
        elif key in present:
            row["incomplete"] += 1
        else:
            row["absent"] += 1
    rows = [row for row in by_tile.values() if row["catalogue"]]
    total = sum(row["catalogue"] for row in rows)
    in_gcs = sum(row["in_gcs"] for row in rows)
    absent = sum(row["absent"] for row in rows)
    incomplete = sum(row["incomplete"] for row in rows)
    missing = absent + incomplete
    tiles_missing = sorted(row["tile"] for row in rows if row["absent"] or row["incomplete"])
    lines = [f"Catálogo {source}, {month}: {total} escenas en {len(rows)} tiles | completas en GCS: {in_gcs} | "
             f"faltan: {missing} ({absent} sin descargar, {incomplete} incompletas)"]
    lines += [f"  {row['tile']}: faltan {row['absent'] + row['incomplete']} de {row['catalogue']}"
              for row in rows if row["absent"] or row["incomplete"]]
    if not total:
        lines = [f"El catálogo {source} no tiene escenas de {month} para los tiles {', '.join(tiles)}."]
    return dict(catalogue=total, in_gcs=in_gcs, missing=missing, absent=absent, incomplete=incomplete,
                tiles_missing=tiles_missing, by_tile=rows, text="\n".join(lines))


def download_plan(client, root: str, geometry, month: str, status: dict, tiles=None,
                  run_py: str = "/content/s2_gcs_pipeline/scripts/run.py",
                  extra: str = "--scene-workers 5 --download-workers 16 --upload-workers 6 --chunk-mib 32") -> dict:
    """Lo que descargaría run.py para una región y un mes: los tiles que necesita la región y que no tienen escena completa en
    ese mes (todos si cada tile tiene escenas pero algunas están incompletas), y las fechas. tiles los reemplaza.
    Claves: tiles, start, end, args (para %run) y text (para imprimir). No descarga nada."""
    import pandas as pd
    chosen = sorted(tiles or status.get("missing") or status.get("expected") or status.get("hit") or ())
    start = pd.Period(month).start_time.strftime("%Y-%m-%d")
    end = (pd.Period(month) + 1).start_time.strftime("%Y-%m-%d")
    if not chosen:
        return dict(tiles=[], start=start, end=end, args="",
                    text="No se pudo saber qué tiles necesita la región. Escribe TILES = [...] con nombres de colombia_tiles.txt.")
    args = f"{run_py} --start-date {start} --end-date {end} --tiles {' '.join(chosen)} {extra}".strip()
    return dict(tiles=chosen, start=start, end=end, args=args,
                text=f"Se descargarían los tiles {', '.join(chosen)} del {start} al {end} (fin sin incluir).")


def count_by_day(scenes: list[dict]) -> list[dict]:
    """Escenas y tiles por día, en orden de fecha."""
    days = {}
    for scene in scenes:
        days.setdefault(scene["day"], []).append(scene)
    return [dict(day=day, scenes=len(rows), tiles=len({row["tile"] for row in rows}))
            for day, rows in sorted(days.items())]


def download_gcs_file(client, uri: str, folder) -> Path:
    """Baja un archivo de GCS a folder y devuelve su ruta local, por ejemplo el GeoJSON de las regiones."""
    bucket, name = split_gcs_root(uri)
    blob = client.bucket(bucket).get_blob(name)
    if blob is None:
        raise FileNotFoundError(f"No existe {uri}")
    dest = Path(folder) / Path(name).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(str(dest))
    return dest


def load_region(path, region_id, id_field: str = "region", name_field: str = "region_nam"):
    """(geometría en EPSG:4326, nombre) de una región de un GeoJSON, un ZIP con shapefile o un GeoPackage."""
    from .mosaic.regions import read_regions
    regions = read_regions(path, id_field=id_field, name_field=name_field)
    row = regions[regions[id_field].astype(float) == float(region_id)]
    if len(row) != 1:
        raise ValueError(f"El ID {region_id!r} no está en las regiones (hay {len(regions)}).")
    geometry = row.geometry
    union = geometry.union_all() if hasattr(geometry, "union_all") else geometry.unary_union
    return union, str(row.iloc[0][name_field])
