"""Encuentra los compuestos de tile publicados de un mes y trae sus chunks desde GCS."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..gcs import list_objects
from ..masks.archive import _fetch
from .bands import DAY_BAND, REGION_BANDS
from .grid import GridWindow, tile_number
from .publish import chunk_location


def published_tiles(client, output_root: str, method: str, month: str) -> dict:
    """{tile: manifiesto} de los tiles con un compuesto completo en GCS."""
    bucket, prefix = chunk_location(output_root, method, month)
    found = {}
    for name, blob in list_objects(client, bucket, prefix + "/").items():
        stem = Path(name).name
        if not (stem.startswith("manifest_") and stem.endswith(".json")):
            continue
        manifest = json.loads(blob.download_as_bytes(timeout=60))
        if manifest.get("status") == "complete" and manifest.get("month") == month:
            found[manifest["tile"]] = manifest
    return found


def tile_box(manifest: dict):
    """Huella de los chunks escritos en EPSG:4326 como una caja de shapely."""
    from shapely.geometry import box
    return box(*GridWindow(**manifest["grid"]["written_window"]).bounds)


def fetch_chunks(client, output_root: str, manifests: dict, dest, *, workers: int = 6, attempts: int = 3) -> dict:
    """Descarga los chunks de los tiles dados. Devuelve {número de tile: {banda: ruta}}."""
    bucket_name, _ = chunk_location(output_root, "minnbr", "2000-01")
    bucket = client.bucket(bucket_name)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = []
    for tile, manifest in manifests.items():
        for entry in manifest["files"]:
            jobs.append((tile, entry))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch, bucket, entry, dest / Path(entry["object"]).name, attempts) for _, entry in jobs]
        for future in futures:
            future.result()
    chunks = {}
    for tile, manifest in manifests.items():
        paths = {band: dest / Path(info["object"]).name for band, info in manifest["bands"].items()}
        missing = (set(REGION_BANDS) | {DAY_BAND}) - set(paths)
        if missing:
            raise ValueError(f"El manifiesto de {tile} no trae las bandas {sorted(missing)}.")
        chunks[tile_number(tile)] = paths
    return chunks
