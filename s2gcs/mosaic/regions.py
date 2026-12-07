"""Regiones de monitoreo e índice de tiles: lee los vectores y elige los tiles de una región."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, is_zipfile

DRIVE_ID = re.compile(r"[-\w]{25,}")


def fetch_vector(source: str, folder, *, authenticate: bool = False) -> Path:
    """Un archivo local, o un id de archivo de Drive descargado una vez en folder."""
    if Path(source).exists():
        return Path(source)
    if not DRIVE_ID.fullmatch(source):
        raise FileNotFoundError(f"No existe {source} y no parece un ID de Drive.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{source}.zip"
    if target.is_file() and is_zipfile(target):
        return target
    partial = target.with_suffix(".part")
    if authenticate:
        from google.colab import auth
        import google.auth
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload
        auth.authenticate_user()
        credentials, _ = google.auth.default()
        service = build("drive", "v3", credentials=credentials, cache_discovery=False)
        with partial.open("wb") as stream:
            download = MediaIoBaseDownload(stream, service.files().get_media(fileId=source, supportsAllDrives=True))
            done = False
            while not done:
                _, done = download.next_chunk()
    else:
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown
        if not gdown.download(id=source, output=str(partial), quiet=True):
            raise RuntimeError("Drive no devolvió el archivo; si es privado use --drive-auth.")
    if not is_zipfile(partial):
        raise ValueError("El archivo de Drive no es un ZIP de datos vectoriales.")
    partial.replace(target)
    return target


def read_vector(path, layer: str | None = None):
    """Un archivo vectorial, o el único shapefile dentro de un ZIP (layer lo elige cuando hay varios)."""
    import geopandas as gpd
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist()
                       if name.lower().endswith(".shp") and not name.startswith("__MACOSX/")]
        if layer is not None:
            members = [name for name in members if Path(name).stem.casefold() == layer.casefold()]
        if len(members) != 1:
            raise ValueError(f"Se esperaba un shapefile en {path.name}; hay {members}. Use --layer con el nombre.")
        return gpd.read_file(f"zip://{path.resolve()}!{members[0]}")
    return gpd.read_file(path, layer=layer) if layer and path.suffix.lower() != ".shp" else gpd.read_file(path)


def read_regions(path, layer: str | None = None, id_field: str = "id_monitor", name_field: str = "nombre"):
    """Regiones en EPSG:4326 con una columna de id y otra de nombre, como las lee el otro pipeline."""
    regions = read_vector(path, layer)
    if regions.crs is None or regions.empty:
        raise ValueError("Las regiones necesitan geometrías y sistema de referencia.")
    if not regions.is_valid.all():
        regions.geometry = regions.geometry.make_valid()
    if name_field not in regions and name_field == "nombre" and "LEVEL_3" in regions:
        regions["nombre"] = regions["LEVEL_3"]
    if id_field not in regions and id_field == "id_monitor":
        regions["id_monitor"] = range(1, len(regions) + 1)
    for field in (id_field, name_field):
        if field not in regions:
            raise ValueError(f"Falta el campo {field!r} en las regiones.")
    if regions[id_field].isna().any() or regions[id_field].duplicated().any():
        raise ValueError("Cada región necesita un ID único.")
    return regions.to_crs(4326)


def pick_region(regions, region_id, id_field: str = "id_monitor", name_field: str = "nombre"):
    """(geometría en EPSG:4326, nombre, fila) de una región."""
    row = regions.loc[regions[id_field].astype(str) == str(region_id)]
    if len(row) != 1:
        raise ValueError(f"El ID {region_id!r} no está en las regiones (hay {len(regions)}).")
    geometry = row.geometry
    union = geometry.union_all() if hasattr(geometry, "union_all") else geometry.unary_union
    return union, str(row.iloc[0][name_field]), row


def tiles_from_archive(client, root: str, geometry, *, start_day: str, end_day: str, source: str = "earth-search") -> list[str]:
    """Tiles cuyas escenas en el archivo se traslapan con la región, según la huella guardada en los manifiestos de escena.
    Se lee un manifiesto por tile, así que no hace falta un índice de tiles."""
    import json
    from urllib.parse import urlsplit
    from shapely.geometry import shape
    from ..masks.select import complete_scenes
    first = {}
    for scene in complete_scenes(client, root, start_day=start_day, end_day=end_day, source=source):
        first.setdefault(scene["tile"], scene)
    hit, without = [], []
    for tile, scene in sorted(first.items()):
        parts = urlsplit(scene["manifest"])
        blob = client.bucket(parts.netloc).get_blob(parts.path.lstrip("/"))
        footprint = json.loads(blob.download_as_bytes(timeout=60)).get("geometry") if blob else None
        if not footprint:
            without.append(tile)
            continue
        area = shape(footprint)
        if area.intersects(geometry) and area.intersection(geometry).area > 0:
            hit.append(tile)
    if without and not hit:
        raise ValueError("Las escenas del archivo no guardan su huella; indique --tiles-index.")
    return hit


def tiles_for_region(geometry, index_path, tile_field: str = "Name", layer: str | None = None) -> list[str]:
    """Tiles MGRS de un índice (shapefile o ZIP) que se traslapan con la región, por nombre."""
    index = read_vector(index_path, layer).to_crs(4326)
    if tile_field not in index:
        raise ValueError(f"El índice de teselas no tiene el campo {tile_field!r}.")
    hit = index.loc[index.intersects(geometry)]
    hit = hit.loc[hit.geometry.map(lambda polygon: polygon.intersection(geometry).area > 0)]
    return sorted(str(name).upper().removeprefix("T") for name in hit[tile_field])
