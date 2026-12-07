"""Estructura en Google Cloud Storage, verificación del archivo y subida de escenas."""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock

from .config import split_gcs_root
from .rasters import describe_raster
from .stac import COMMON_BANDS, SPECTRAL_BANDS
from .util import backoff_seconds

LEVEL = "L2A"
HASH_BLOCK = 8 * 1024 * 1024


@lru_cache(maxsize=1)
def transient_errors() -> tuple:
    """Errores que vale la pena reintentar: conexiones caídas, tiempos de espera, 5xx y 429."""
    import requests
    from google.api_core import exceptions as gexc
    from google.auth import exceptions as auth_exc
    from google.resumable_media import common as media_exc
    return (requests.exceptions.RequestException, ConnectionError, TimeoutError,
            auth_exc.TransportError, media_exc.InvalidResponse, media_exc.DataCorruption,
            gexc.ServerError, gexc.TooManyRequests, gexc.RetryError)


def scene_location(root: str, product_id: str, acquisition: str, source: str) -> tuple[str, str]:
    """Bucket y prefijo de objetos de una escena."""
    bucket, base = split_gcs_root(root)
    product = str(product_id).removesuffix(".SAFE")
    tile = re.search(r"_T(\d{2}[A-Z]{3})(?:_|$)", product)
    if not tile or not re.fullmatch(r"[A-Za-z0-9_.-]+", product):
        raise ValueError("El producto no contiene una tesela MGRS válida.")
    if not re.fullmatch(r"[a-z0-9-]+", source):
        raise ValueError("Fuente no válida para GCS.")
    stamp = datetime.fromisoformat(acquisition.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("La adquisición necesita zona horaria UTC.")
    day = stamp.astimezone(timezone.utc).strftime("%Y-%m-%d")
    return bucket, "/".join(filter(None, (base, tile.group(1), day, source, LEVEL, product)))


def _in_notebook() -> bool:
    """True dentro de un kernel de Jupyter o Colab. El inicio de sesión de Colab lo necesita."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")


def authenticate(project: str, read_only: bool = False):
    """Cliente de Storage. En un notebook de Colab inicia sesión primero; en cualquier otro proceso (un script lanzado en
    segundo plano, un servidor) usa las Application Default Credentials que ya existan, por ejemplo las que dejó
    auth.authenticate_user() en el notebook, o gcloud auth application-default login."""
    if _in_notebook():
        try:
            from google.colab import auth
        except ImportError:
            pass
        else:
            auth.authenticate_user()
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError
    from google.cloud import storage
    scope = "devstorage.read_only" if read_only else "devstorage.read_write"
    try:
        credential, detected_project = google.auth.default(
            scopes=[f"https://www.googleapis.com/auth/{scope}"])
    except DefaultCredentialsError as exc:
        raise RuntimeError(
            "No hay credenciales de Google. En Colab ejecute auth.authenticate_user() en una celda del notebook "
            "antes de lanzar procesos en segundo plano; en un servidor use gcloud auth application-default login "
            "o GOOGLE_APPLICATION_CREDENTIALS.") from exc
    client = storage.Client(project=project or detected_project, credentials=credential)
    try:
        from requests.adapters import HTTPAdapter
        for scheme in ("https://", "http://"):
            client._http.mount(scheme, HTTPAdapter(pool_connections=32, pool_maxsize=32))
    except AttributeError:
        pass
    return client


def list_objects(client, bucket_name: str, prefix: str) -> dict:
    blobs = client.list_blobs(bucket_name, prefix=prefix, page_size=1000, timeout=60)
    return {blob.name: blob for blob in blobs}


# Verificación del archivo

def _manifest_files(manifest: dict, *, product_id: str, source: str, prefix: str, inventory: dict):
    bands = set(COMMON_BANDS)
    if (manifest["status"] != "complete" or manifest["schema_version"] != 1
            or manifest["product_type"] != "individual_acquisition" or manifest["level"] != LEVEL
            or manifest["source"] != source or manifest["cloud_mask_applied"] is not False
            or manifest["extent"] != "complete_scene"
            or str(manifest["product_id"]).removesuffix(".SAFE") != str(product_id).removesuffix(".SAFE")
            or not bands.issubset(manifest["bands"])
            or not set(SPECTRAL_BANDS).issubset(manifest["calibration"])):
        return None
    files = {entry["object"]: entry for entry in manifest["files"]}
    if not files:
        return None
    for band in bands:
        item = manifest["bands"][band]
        if not 1 <= int(item["channel"]) <= int(files[item["object"]]["raster"]["count"]):
            return None
    for name, entry in files.items():
        remote = inventory.get(name)
        if (not name.startswith(prefix + "/") or remote is None
                or str(remote.generation) != str(entry["generation"])
                or int(remote.size) != int(entry["bytes"])
                or (remote.metadata or {}).get("sha256") != entry["sha256"]):
            return None
    return files


def stored_scene(client, root: str, product_id: str, acquisition: str, source: str, *, inventory=None):
    """Fila de resumen cuando la escena está completa en GCS; si no, None."""
    bucket_name, prefix = scene_location(root, product_id, acquisition, source)
    if inventory is None:
        inventory = list_objects(client, bucket_name, prefix + "/")
    blob = inventory.get(f"{prefix}/manifest.json")
    if blob is None:
        return None
    content = blob.download_as_bytes(timeout=60)
    if (blob.metadata or {}).get("sha256") != hashlib.sha256(content).hexdigest():
        return None
    try:
        files = _manifest_files(json.loads(content), product_id=product_id, source=source,
                                prefix=prefix, inventory=inventory)
    except (ValueError, KeyError, TypeError):
        return None
    if files is None:
        return None
    return dict(status="already_in_gcs", gcs_status="already_complete",
                gcs_manifest=f"gs://{bucket_name}/{prefix}/manifest.json",
                source_product_id=product_id, download_s=0., received_bytes=0,
                requests=0, gcs_checked_files=len(files))


class _Remote:
    """Los pocos campos del objeto que lee la verificación del archivo, sin el Blob completo."""
    __slots__ = ("name", "generation", "size", "metadata")

    def __init__(self, blob):
        self.name = blob.name
        self.generation = blob.generation
        self.size = blob.size
        sha = (blob.metadata or {}).get("sha256")
        self.metadata = {"sha256": sha} if sha is not None else {}


def find_archived(client, root: str, targets, log=None, workers: int = 8) -> dict:
    """Escenas que ya están completas en GCS. targets: tuplas (product_id, adquisición, fuente)."""
    bucket_name, base = split_gcs_root(root)
    by_prefix = {scene_location(root, product, acquisition, source)[1]: (product, acquisition, source)
                 for product, acquisition, source in targets}
    print("Inventario inicial GCS: consultando únicamente", root, flush=True)
    inventory = {}
    listing = client.list_blobs(bucket_name, prefix=base + "/" if base else "", page_size=1000, timeout=60)
    for index, blob in enumerate(listing, 1):
        if blob.name.rsplit("/", 1)[0] in by_prefix:
            inventory[blob.name] = blob if blob.name.endswith("/manifest.json") else _Remote(blob)
        if index % 10000 == 0:
            print(f"Inventario GCS: {index:,} objetos revisados…", flush=True)

    def check(prefix):
        product, acquisition, source = by_prefix[prefix]
        return (product, source), stored_scene(client, root, product, acquisition, source, inventory=inventory)

    with_manifest = [prefix for prefix in by_prefix if prefix + "/manifest.json" in inventory]
    archived = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check, prefix): prefix for prefix in with_manifest}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                key, stored = future.result()
                if stored:
                    archived[key] = stored
            except Exception as exc:
                product, _, source = by_prefix[futures[future]]
                if log:
                    log("inventory_scene_check_failed", product_id=product, source=source,
                        error_type=type(exc).__name__)
            if index % 100 == 0:
                print(f"Inventario GCS: {index}/{len(with_manifest)} manifiestos verificados…", flush=True)
    return archived


# Upload

def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_remote(remote, size: int, digest: str):
    if int(remote.size) != size or (remote.metadata or {}).get("sha256") != digest:
        raise ValueError("GCS contiene otro contenido en la misma ruta; no se sobrescribe.")
    return remote


@dataclass
class UploadStats:
    uploaded: int = 0
    reused: int = 0
    uploaded_bytes: int = 0
    check_s: float = 0.0
    transfer_s: float = 0.0
    hash_s: float = 0.0
    metadata_s: float = 0.0


class SceneUploader:
    """Sube los ráster de una escena y luego el manifiesto."""

    def __init__(self, client, bucket_name: str, prefix: str, *, workers: int, chunk_mib: int,
                 attempts: int, describe=describe_raster, label: str = LEVEL, log=None):
        self.label = label
        self.log = log if log is not None else lambda message: print(message, flush=True)
        self.client, self.bucket_name, self.prefix = client, bucket_name, prefix
        self.bucket = client.bucket(bucket_name)
        self.workers, self.chunk_mib, self.attempts = workers, chunk_mib, attempts
        self.chunk_bytes = chunk_mib * 1024 * 1024
        self.describe = describe
        self.stats = UploadStats()
        self._lock = Lock()
        self.inventory = self._list_existing()

    def _count(self, **deltas):
        with self._lock:
            for name, value in deltas.items():
                setattr(self.stats, name, getattr(self.stats, name) + value)

    def _list_existing(self) -> dict:
        started = time.perf_counter()
        try:
            return list_objects(self.client, self.bucket_name, self.prefix + "/")
        except transient_errors():
            return {}
        finally:
            self._count(check_s=time.perf_counter() - started)

    def _existing(self, name: str):
        try:
            return self.bucket.get_blob(name, timeout=60)
        except transient_errors():
            return None

    def _reuse(self, remote, size: int, digest: str):
        _check_remote(remote, size, digest)
        self._count(reused=1)
        return remote

    def _send(self, blob, path, content, content_type):
        if path is not None:
            blob.upload_from_filename(str(path), content_type=content_type,
                                      if_generation_match=0, timeout=300, checksum="auto")
        else:
            blob.upload_from_string(content, content_type=content_type,
                                    if_generation_match=0, timeout=60, checksum="auto")

    def publish(self, name: str, digest: str, size: int, *, path=None, content=None, content_type=None):
        """Sube un objeto. Un objeto idéntico que ya exista se reutiliza."""
        from google.api_core.exceptions import PreconditionFailed
        if name in self.inventory:
            return self._reuse(self.inventory[name], size, digest)
        transient = transient_errors()
        chunked = path is not None and size > self.chunk_bytes
        for attempt in range(self.attempts):
            blob = self.bucket.blob(name, chunk_size=self.chunk_bytes if chunked else None)
            blob.metadata = {"sha256": digest}
            started = time.perf_counter()
            try:
                self._send(blob, path, content, content_type)
            except PreconditionFailed:
                remote = self.bucket.get_blob(name, timeout=60)
                if remote is None:
                    raise
                return self._reuse(remote, size, digest)
            except transient as exc:
                if attempt == self.attempts - 1:
                    raise
                self.log(f"GCS: {Path(name).name} · {type(exc).__name__}; reintento "
                         f"{attempt + 2}/{self.attempts}")
                time.sleep(backoff_seconds(attempt))
                remote = self._existing(name)
                if remote is not None:
                    return self._reuse(remote, size, digest)
            else:
                _check_remote(blob, size, digest)
                self._count(uploaded=1, uploaded_bytes=size if path is not None else 0)
                return blob
            finally:
                self._count(transfer_s=time.perf_counter() - started)

    def upload_file(self, path: Path) -> dict:
        started = time.perf_counter()
        sha256 = file_sha256(path)
        hashed = time.perf_counter()
        size = path.stat().st_size
        raster = self.describe(path)
        self._count(hash_s=hashed - started, metadata_s=time.perf_counter() - hashed)
        name = f"{self.prefix}/{path.name}"
        self.log(f"GCS: {self.label} · {path.name} · {size / 1e6:.2f} MB")
        blob = self.publish(name, sha256, size, path=path, content_type="image/tiff")
        return dict(object=name, bytes=size, sha256=sha256, raster=raster, generation=str(blob.generation))

    def upload_rasters(self, paths: list) -> list:
        """Entradas en el orden de paths. Los archivos más grandes empiezan primero."""
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="gcs-upload") as pool:
            futures = {path: pool.submit(self.upload_file, path)
                       for path in sorted(paths, key=lambda item: item.stat().st_size, reverse=True)}
            try:
                return [futures[path].result() for path in paths]
            except BaseException:
                for future in futures.values():
                    future.cancel()
                raise


def upload_scene(client, root: str, files, *, product_id: str, acquisition: str, geometry,
                 source: str, workers: int, chunk_mib: int, attempts: int, describe=describe_raster) -> dict:
    """Sube una escena y publica su manifiesto al final. Devuelve las columnas de tiempos."""
    if not set(COMMON_BANDS).issubset(files.paths):
        raise ValueError("No se publica una escena incompleta en GCS.")
    started = time.perf_counter()
    bucket_name, prefix = scene_location(root, product_id, acquisition, source)
    uploader = SceneUploader(client, bucket_name, prefix, workers=workers, chunk_mib=chunk_mib,
                             attempts=attempts, describe=describe)
    paths = sorted({Path(path) for path, _ in files.paths.values()}, key=lambda path: path.name)
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Nombres de archivos duplicados en la escena.")

    raster_started = time.perf_counter()
    entries = uploader.upload_rasters(paths)
    rasters_s = time.perf_counter() - raster_started

    manifest = dict(
        schema_version=1, status="complete", product_type="individual_acquisition", level=LEVEL,
        source=source, product_id=product_id, acquisition_utc=acquisition, geometry=geometry,
        files=entries,
        bands={band: dict(object=f"{prefix}/{Path(path).name}", channel=channel)
               for band, (path, channel) in files.paths.items()},
        calibration=files.calibration, data_mask_band=files.mask_band,
        cloud_mask_applied=False, extent="complete_scene")
    content = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    manifest_name = f"{prefix}/manifest.json"
    manifest_started = time.perf_counter()
    uploader.publish(manifest_name, hashlib.sha256(content).hexdigest(), len(content),
                     content=content, content_type="application/json")
    manifest_s = time.perf_counter() - manifest_started

    stats = uploader.stats
    return dict(
        gcs_status="ok", gcs_manifest=f"gs://{bucket_name}/{manifest_name}",
        gcs_upload_s=time.perf_counter() - started, gcs_uploaded_objects=stats.uploaded,
        gcs_reused_objects=stats.reused, gcs_upload_workers=workers, gcs_chunk_mib=chunk_mib,
        gcs_hash_s=stats.hash_s, gcs_raster_metadata_s=stats.metadata_s,
        gcs_files_upload_wall_s=rasters_s, gcs_manifest_s=manifest_s,
        gcs_remote_check_sum_s=stats.check_s, gcs_sdk_upload_sum_s=stats.transfer_s,
        gcs_uploaded_raster_bytes=stats.uploaded_bytes,
        gcs_effective_MB_s=stats.uploaded_bytes / 1e6 / max(rasters_s, 1e-9))
