"""Mosaicos regionales versionados en GCS; objetos inmutables y un manifiesto completo al final."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

from ..gcs import SceneUploader, list_objects
from ..masks.archive import _fetch
from .publish import chunk_location
from .region import COMPOSITE_BANDS

RASTER = "fire_quality_mosaic.tif"
METADATA = "fire_quality_mosaic.json"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def region_request(geometry, *, region_id, month, method, resolution_m, extras, crs, manifests):
    """Incluye la geometría y las versiones de entrada, no solo los nombres de tile, en la solicitud reutilizable."""
    import rasterio
    return dict(schema_version=1, algorithm_version=1, region_id=str(region_id), month=month, method=method,
                geometry_sha256=hashlib.sha256(geometry.normalize().wkb).hexdigest(),
                resolution_m=float(resolution_m), bands=[*COMPOSITE_BANDS, *extras],
                crs=rasterio.crs.CRS.from_user_input(crs).to_string(),
                inputs={tile: hashlib.sha256(_json(manifest)).hexdigest()
                        for tile, manifest in sorted(manifests.items())})


def request_key(request):
    return hashlib.sha256(_json(request)).hexdigest()


def region_location(output_root, request):
    region = request["region_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", region):
        raise ValueError("Identificador de región inválido para GCS.")
    bucket, tiles = chunk_location(output_root, request["method"], request["month"])
    month_prefix = tiles.rsplit("/", 1)[0]
    prefix = (f"{month_prefix}/REGIONS/region_{region}/"
              f"{request['resolution_m']:g}m/{request_key(request)}")
    return bucket, prefix


def archived_region(client, output_root, request):
    """Devuelve un manifiesto completo que coincida solo cuando sus objetos registrados siguen coincidiendo."""
    bucket_name, prefix = region_location(output_root, request)
    inventory = list_objects(client, bucket_name, prefix + "/")
    blob = inventory.get(prefix + "/manifest.json")
    if blob is None:
        return None
    content = blob.download_as_bytes(if_generation_match=int(blob.generation), timeout=60)
    if (blob.metadata or {}).get("sha256") != hashlib.sha256(content).hexdigest():
        return None
    try:
        manifest = json.loads(content)
        if (manifest["schema_version"] != 1 or manifest["status"] != "complete" or
                manifest["product_type"] != "regional_mosaic" or manifest["request"] != request):
            return None
        files = {entry["object"]: entry for entry in manifest["files"]}
        if len(manifest["files"]) != 2 or set(files) != {prefix + "/" + RASTER, prefix + "/" + METADATA}:
            return None
        for name, entry in files.items():
            remote = inventory.get(name)
            if (remote is None or str(remote.generation) != str(entry["generation"]) or
                    int(remote.size) != int(entry["bytes"]) or
                    (remote.metadata or {}).get("sha256") != entry["sha256"]):
                return None
    except (ValueError, KeyError, TypeError):
        return None
    return dict(manifest=manifest, bucket=bucket_name, prefix=prefix,
                gcs_status="ok", gcs_manifest=f"gs://{bucket_name}/{prefix}/manifest.json")


def restore_region(client, archived, folder, *, attempts=3, log=print):
    """Descarga en las generaciones registradas, verifica los hashes e instala los metadatos al final."""
    import rasterio
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bucket = client.bucket(archived["bucket"])
    log("Restaurando mosaico regional desde GCS…")
    with tempfile.TemporaryDirectory(prefix=".regional_restore_", dir=folder) as work:
        work = Path(work)
        for entry in archived["manifest"]["files"]:
            _fetch(bucket, entry, work / Path(entry["object"]).name, attempts)
        metadata = json.loads((work / METADATA).read_text())
        request = archived["manifest"]["request"]
        if metadata.get("regional_request") != request or metadata.get("status") != "complete":
            raise ValueError("Los metadatos regionales no coinciden con el archivo GCS.")
        with rasterio.open(work / RASTER) as src:
            if (list(src.descriptions) != request["bands"] or str(src.crs) != request["crs"] or
                    [src.height, src.width] != metadata["shape"] or
                    any(abs(value - request["resolution_m"]) > 1e-6 for value in src.res)):
                raise ValueError("El ráster regional no coincide con sus metadatos.")
        (folder / METADATA).unlink(missing_ok=True)
        (work / RASTER).replace(folder / RASTER)
        (work / METADATA).replace(folder / METADATA)
    return metadata


def save_region(client, settings, request, folder, *, log=print):
    """Sube el ráster sin cambios más los metadatos y luego confirma el manifiesto regional."""
    folder = Path(folder)
    bucket_name, prefix = region_location(settings.mosaic.output_root, request)
    cfg = settings.gcs
    log("Guardando mosaico regional en GCS…")
    uploader = SceneUploader(client, bucket_name, prefix, workers=1, chunk_mib=cfg.chunk_mib,
                             attempts=cfg.attempts, label="región", log=log)
    raster = uploader.upload_file(folder / RASTER)
    content = (folder / METADATA).read_bytes()
    name = prefix + "/" + METADATA
    sha256 = hashlib.sha256(content).hexdigest()
    blob = uploader.publish(name, sha256, len(content), content=content, content_type="application/json")
    metadata = dict(object=name, bytes=len(content), sha256=sha256, generation=str(blob.generation))
    manifest = dict(schema_version=1, product_type="regional_mosaic", status="complete",
                    request=request, files=[raster, metadata])
    content = _json(manifest)
    name = prefix + "/manifest.json"
    uploader.publish(name, hashlib.sha256(content).hexdigest(), len(content),
                     content=content, content_type="application/json")
    return dict(gcs_status="ok", gcs_manifest=f"gs://{bucket_name}/{name}")


def local_matches(folder, request):
    """Un mosaico local de una solicitud más antigua o desconocida no se adopta en silencio."""
    folder = Path(folder)
    if not (folder / RASTER).is_file() or not (folder / METADATA).is_file():
        return False
    try:
        metadata = json.loads((folder / METADATA).read_text())
        if metadata.get("status") != "complete" or metadata.get("regional_request") != request:
            return False
        return metadata
    except (ValueError, KeyError, TypeError):
        return False
