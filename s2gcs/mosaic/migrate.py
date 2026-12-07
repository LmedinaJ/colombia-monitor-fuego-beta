"""Copia mosaicos de tile archivados a un prefijo nuevo y republica sus manifiestos al final."""
from __future__ import annotations

import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

from ..config import split_gcs_root
from .bands import DAY_BAND


def _verify(blob, entry, source=None):
    if (blob is None or int(blob.size or 0) != int(entry["bytes"]) or
            (blob.metadata or {}).get("sha256") != entry["sha256"]):
        raise ValueError("El objeto no coincide con el manifest: " + entry["object"])
    if source is not None and getattr(source, "crc32c", None):
        if getattr(blob, "crc32c", None) != source.crc32c:
            raise ValueError("El CRC32C de la copia no coincide con el original.")


def _copy_file(source_bucket, destination_bucket, source, name, entry):
    existing = destination_bucket.get_blob(name, timeout=60)
    if existing is not None:
        _verify(existing, entry, source)
        return existing, True
    try:
        result = source_bucket.copy_blob(
            source, destination_bucket, name,
            source_generation=int(source.generation), if_source_generation_match=int(source.generation),
            if_generation_match=0, timeout=300)
    except Exception as exc:
        if getattr(exc, "code", None) != 412:
            raise
        result = destination_bucket.get_blob(name, timeout=60)
        _verify(result, entry, source)
        return result, True
    _verify(result, entry, source)
    return result, False


def _publish(bucket, name, content):
    digest = hashlib.sha256(content).hexdigest()

    def verify(blob):
        if (blob is None or (blob.metadata or {}).get("sha256") != digest or
                blob.download_as_bytes(if_generation_match=int(blob.generation), timeout=60) != content):
            raise ValueError("Ya existe otro manifest en el destino; no se sobrescribe: " + name)

    existing = bucket.get_blob(name, timeout=60)
    if existing is not None:
        verify(existing)
        return
    blob = bucket.blob(name)
    blob.metadata = {"sha256": digest}
    try:
        blob.upload_from_string(content, content_type="application/json", if_generation_match=0,
                                checksum="auto", timeout=60)
    except Exception as exc:
        if getattr(exc, "code", None) != 412:
            raise
        verify(bucket.get_blob(name, timeout=60))


def migrate_tiles(client, source_uri, destination_uri, *, month, method="minnbr", tiles=None,
                  apply=False, workers=4, log=print):
    """Solo copias del lado del servidor; los objetos de origen nunca se modifican ni se borran.

    Valida todos los manifiestos de origen antes de copiar. Los ráster que ya existan en el destino deben
    coincidir en tamaño, metadatos SHA256 y CRC32C. Un manifiesto de destino completo se
    publica solo después de verificar cada ráster. Al repetir la corrida se reutilizan las copias idénticas.
    Los enlaces de procedencia al archivo de adquisiciones original no cambian.
    """
    if not 1 <= workers <= 16:
        raise ValueError("workers debe estar entre 1 y 16.")
    source_name, source_prefix = split_gcs_root(source_uri)
    destination_name, destination_prefix = split_gcs_root(destination_uri)
    if not source_prefix or not destination_prefix:
        raise ValueError("Indique prefijos completos, no la raíz del bucket.")
    if source_name == destination_name and (
            source_prefix == destination_prefix or source_prefix.startswith(destination_prefix + "/") or
            destination_prefix.startswith(source_prefix + "/")):
        raise ValueError("Los prefijos de origen y destino deben ser distintos y no solaparse.")
    source_bucket, destination_bucket = client.bucket(source_name), client.bucket(destination_name)
    inventory = {blob.name: blob for blob in source_bucket.list_blobs(
        prefix=source_prefix + "/", page_size=1000, timeout=60)}
    selected = set(tiles) if tiles else None
    plans, referenced = [], set()
    for name, blob in sorted(inventory.items()):
        if PurePosixPath(name).parent.as_posix() != source_prefix:
            continue
        filename = PurePosixPath(name).name
        if not (filename.startswith("manifest_") and filename.endswith(".json")):
            continue
        tile = filename.removeprefix("manifest_").removesuffix(".json")
        if selected is not None and tile not in selected:
            continue
        content = blob.download_as_bytes(if_generation_match=int(blob.generation), timeout=60)
        if (blob.metadata or {}).get("sha256") != hashlib.sha256(content).hexdigest():
            raise ValueError("SHA256 del manifest inválido: " + name)
        manifest = json.loads(content)
        if (manifest.get("schema_version") != 1 or manifest.get("status") != "complete" or
                manifest.get("product_type") != "monthly_tile_composite" or manifest.get("tile") != tile or
                manifest.get("month") != month or manifest.get("method") != method or
                DAY_BAND not in manifest.get("bands", {})):
            raise ValueError("El manifest no corresponde a una tesela completa del mes/método: " + name)
        entries = manifest["files"]
        files = {entry["object"]: entry for entry in entries}
        if len(files) != len(manifest["bands"]) or len(entries) != len(files):
            raise ValueError("El manifest debe contener un archivo distinto por banda: " + name)
        if {band["object"] for band in manifest["bands"].values()} != set(files):
            raise ValueError("Las bandas y archivos del manifest no coinciden: " + name)
        for object_name, entry in files.items():
            if PurePosixPath(object_name).parent.as_posix() != source_prefix or not object_name.endswith(".tif"):
                raise ValueError("El manifest apunta fuera del origen: " + object_name)
            source = inventory.get(object_name)
            _verify(source, entry)
            if str(source.generation) != str(entry["generation"]):
                raise ValueError("La generación del original cambió: " + object_name)
            if object_name in referenced:
                raise ValueError("Un archivo aparece en más de una tesela: " + object_name)
            referenced.add(object_name)
        plans.append((name, blob, manifest))
    report = dict(source=source_uri, destination=destination_uri, apply=apply, tiles=len(plans),
                  raster_files=len(referenced), bytes=sum(int(inventory[name].size) for name in referenced),
                  copied=0, reused=0, completed_tiles=0)
    log(f"Origen: {source_uri.rstrip('/')}/")
    log(f"Destino: {destination_uri.rstrip('/')}/")
    log(f"{report['tiles']} teselas completas · {report['raster_files']} TIFFs · {report['bytes']/1e9:.3f} GB")
    if not apply:
        log("Vista previa: no se copió ni eliminó nada. Añada --apply para copiar y actualizar manifests.")
        return report
    for index, (name, blob, manifest) in enumerate(plans, 1):
        updated = copy.deepcopy(manifest)

        def transfer(entry):
            source = inventory[entry["object"]]
            target = destination_prefix + "/" + PurePosixPath(entry["object"]).name
            remote, reused = _copy_file(source_bucket, destination_bucket, source, target, entry)
            return entry["object"], target, remote, reused

        with ThreadPoolExecutor(max_workers=workers) as pool:
            transferred = list(pool.map(transfer, manifest["files"]))
        mapping = {}
        for old, target, remote, reused in transferred:
            mapping[old] = (target, str(remote.generation))
            report["reused" if reused else "copied"] += 1
        for entry in updated["files"]:
            entry["object"], entry["generation"] = mapping[entry["object"]]
        for band in updated["bands"].values():
            band["object"] = mapping[band["object"]][0]
        updated["migration"] = dict(source_manifest=f"gs://{source_name}/{name}",
                                    source_generation=str(blob.generation))
        content = json.dumps(updated, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        _publish(destination_bucket, destination_prefix + "/" + PurePosixPath(name).name, content)
        report["completed_tiles"] += 1
        log(f"[{index}/{len(plans)}] {manifest['tile']}: copiada y verificada; original conservado.")
    log("Copia terminada. Los archivos originales siguen en el origen.")
    return report
