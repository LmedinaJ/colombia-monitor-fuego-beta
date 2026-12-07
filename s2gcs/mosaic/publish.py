"""Chunks de un compuesto de tile en GCS: estructura, subida y verificación de que un tile ya está hecho."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import split_gcs_root
from ..gcs import SceneUploader, file_sha256
from .compose import NODATA, REFLECTANCE_SCALE
from .grid import CRS, PIXEL

LABEL = "composite"
TILE_FOLDER = "_month_tiles"


def chunk_location(output_root: str, method: str, month: str) -> tuple[str, str]:
    """Salidas de tile junto a CHUNKS de M1 y COG de M2, pero separadas de ellas."""
    bucket, base = split_gcs_root(output_root)
    return bucket, "/".join(filter(None, (base, method.upper(), month.replace("-", "_"), TILE_FOLDER)))


def manifest_name(prefix: str, tile: str) -> str:
    return f"{prefix}/manifest_{tile}.json"


def tile_state(inventory: dict, prefix: str, tile: str, *, method: str, mask_classes, products, bands=None) -> str:
    """'missing', 'done' o 'different' para un tile en la carpeta de chunks. bands: los archivos que debe tener el tile
    (nombres de banda y dayOfYear, en orden); un tile con otras bandas cuenta como distinto."""
    blob = inventory.get(manifest_name(prefix, tile))
    if blob is None:
        return "missing"
    content = blob.download_as_bytes(timeout=60)
    if (blob.metadata or {}).get("sha256") != hashlib.sha256(content).hexdigest():
        return "different"
    try:
        manifest = json.loads(content)
        same = (manifest["status"] == "complete" and manifest["method"] == method
                and sorted(manifest["mask_classes"]) == sorted(mask_classes)
                and (bands is None or manifest.get("band_order") == list(bands))
                and sorted(scene["product_id"].removesuffix(".SAFE") for scene in manifest["scenes"])
                == sorted(product.removesuffix(".SAFE") for product in products))
        if not same:
            return "different"
        for entry in manifest["files"]:
            remote = inventory.get(entry["object"])
            if (remote is None or int(remote.size) != int(entry["bytes"])
                    or str(remote.generation) != str(entry["generation"])
                    or (remote.metadata or {}).get("sha256") != entry["sha256"]):
                return "different"
    except (ValueError, KeyError, TypeError):
        return "different"
    return "done"


def open_folder(client, output_root: str, method: str, month: str, *, workers: int, chunk_mib: int, attempts: int,
                log=None):
    bucket, prefix = chunk_location(output_root, method, month)
    return SceneUploader(client, bucket, prefix, workers=workers, chunk_mib=chunk_mib, attempts=attempts,
                         label=LABEL, log=log)


def clear_stale(uploader: SceneUploader, files: dict) -> list:
    """Elimina los chunks de un tile no publicado (sin manifiesto) que difieren de los recién hechos,
    por ejemplo dejados por una sesión que murió, para que la subida pueda reemplazarlos. Los idénticos se reutilizan."""
    removed = []
    for path in map(Path, files.values()):
        name = f"{uploader.prefix}/{path.name}"
        remote = uploader.inventory.get(name)
        if remote is not None and (int(remote.size) != path.stat().st_size
                                   or (remote.metadata or {}).get("sha256") != file_sha256(path)):
            remote.delete(timeout=60)
            uploader.inventory.pop(name)
            removed.append(path.name)
    return removed


def upload_tile(uploader: SceneUploader, files: dict, info: dict, *, tile: str, month: str, method: str,
                mask_classes, country: str, scene_manifests: dict, warp: str = "gdal") -> dict:
    """Sube los archivos de banda y luego el manifiesto. files: banda -> ruta local."""
    paths = [Path(path) for path in files.values()]
    entries = uploader.upload_rasters(paths)
    by_name = {Path(entry["object"]).name: entry for entry in entries}
    manifest = dict(
        schema_version=1, status="complete", product_type="monthly_tile_composite", sensor="sentinel2",
        country=country, method=method, mask_classes=sorted(mask_classes), tile=tile, month=month,
        band_order=list(files), native_resolution_m=info["native_resolution_m"], warp_backend=warp,
        grid=dict(crs=CRS, pixel_degrees=PIXEL, resampling="nearest", tile_window=info["tile_window"],
                  written_window=info["area"]),
        value_scale=dict(bands=REFLECTANCE_SCALE, dayOfYear=1, offset=0, nodata=NODATA),
        files=entries,
        bands={band: dict(object=by_name[Path(path).name]["object"]) for band, path in files.items()},
        scenes=[dict(entry, manifest=scene_manifests.get(entry["product_id"])) for entry in info["scenes"]],
        valid_pct=info["valid_pct"], created_utc=datetime.now(timezone.utc).isoformat())
    content = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    name = manifest_name(uploader.prefix, tile)
    uploader.publish(name, hashlib.sha256(content).hexdigest(), len(content), content=content,
                     content_type="application/json")
    return dict(manifest=f"gs://{uploader.bucket_name}/{name}", bytes=sum(entry["bytes"] for entry in entries),
                files=len(entries), uploaded=uploader.stats.uploaded, reused=uploader.stats.reused)
