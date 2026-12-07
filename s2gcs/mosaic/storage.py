"""Artefactos persistentes del clasificador en Drive e ingestión explícita a GEE desde GCS."""
from __future__ import annotations

import json
import hashlib
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ..config import split_gcs_root
from ..gcs import file_sha256

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/FuegoMonitor"
DEFAULT_GEE_FOLDER = ("projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/"
                      "LIBRARY_CLASSIFICATIONS/REGIONAL")


def mount_drive(root):
    """Nunca crea una copia local que imite una carpeta de Drive de Colab sin montar."""
    root = Path(root).expanduser()
    if root.is_relative_to("/content/drive") and not Path("/content/drive/MyDrive").is_dir():
        try:
            from google.colab import drive
        except ImportError as exc:
            raise RuntimeError("Monte Google Drive o indique --drive-root con una carpeta local.") from exc
        drive.mount("/content/drive")
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError("Google Drive no quedó montado; no se guardarán muestras en una carpeta temporal.")
    return root


def asset_folder(value):
    value = str(value).strip().rstrip("/")
    if value.startswith("users/"):
        value = "projects/earthengine-legacy/assets/" + value
    if not re.fullmatch(r"projects/[A-Za-z0-9_-]+/assets/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", value):
        raise ValueError("Indique una carpeta GEE: projects/su-proyecto/assets/carpeta.")
    return value


def copy_artifact(source, folder):
    """Reutiliza las copias idénticas; conserva el contenido anterior distinto bajo nombres distintos."""
    source, folder = Path(source), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    digest = file_sha256(source)
    destination = folder / source.name
    if destination.is_file() and file_sha256(destination) != digest:
        destination = folder / f"{source.stem}_{digest[:12]}{source.suffix}"
    if destination.is_file():
        if file_sha256(destination) != digest:
            raise ValueError("Ya existe otro archivo diferente con este nombre en Drive.")
        return destination
    partial = destination.with_suffix(destination.suffix + ".partial")
    try:
        shutil.copy2(source, partial)
        if file_sha256(partial) != digest:
            raise ValueError("La copia a Drive no coincide con el archivo original.")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def write_record(path, record):
    path = Path(path)
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


class ResultPublisher:
    def __init__(self, client, staging_root, drive_root, *, region_id, start_date, end_date, source,
                 chunk_mib=16):
        self.client, self.staging_root, self.drive_root = client, staging_root, Path(drive_root)
        self.identity = dict(region_id=str(region_id), start_date=start_date, end_date=end_date, source=source)
        self.chunk_mib = chunk_mib
        self.ee = None

    def prepare(self, options):
        """La autorización interactiva corre en el callback del notebook, antes de las subidas en segundo plano."""
        asset_folder(options.get("gee_folder", ""))
        project = str(options.get("gee_project", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", project):
            raise ValueError("Indique el proyecto de Google Earth Engine.")
        mount_drive(self.drive_root)
        import ee
        ee.Authenticate()
        ee.Initialize(project=project)
        self.ee = ee

    def save(self, result, options):
        import rasterio
        destination = asset_folder(options["gee_folder"])
        if self.ee is None:
            raise RuntimeError("Autorice Google Earth Engine antes de guardar.")
        with rasterio.open(result.path) as src:
            if src.count != 1 or src.dtypes != ("uint8",) or src.crs is None or src.nodata != 255:
                raise ValueError("La clasificación debe ser uint8, una banda, con CRS y nodata=255.")
        digest = file_sha256(result.path)
        stem = f"{Path(result.path).stem}_{digest[:12]}"
        model_id = Path(result.model_path).stem
        region = self.identity["region_id"]
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in (model_id, region)):
            raise ValueError("El modelo y la región necesitan identificadores válidos para GEE.")
        period = self.identity["start_date"][:7].replace("-", "_")
        # La misma jerarquía campaña/REGIONAL/colección del modelo que M6_publisher.
        # Un sufijo de contenido conserva las clasificaciones anteriores cuando se reentrena un modelo.
        destination += "/" + model_id
        name = f"{destination}/{region}_{period}_{digest[:12]}"
        files = {}
        for key, folder in (("path", "classification"), ("metrics_path", "classification"),
                            ("resources_path", "classification"), ("samples_path", "samples"),
                            ("model_path", "models"), ("importance_path", "models")):
            path = getattr(result, key, None)
            if path is not None and Path(path).is_file():
                files[key] = str(copy_artifact(path, self.drive_root / folder))
        target_key = hashlib.sha256(name.encode()).hexdigest()[:8]
        record_path = self.drive_root / "classification" / f"{stem}_{target_key}_publication.json"
        record = dict(state="running", drive_status="ok", drive_files=files, sha256=digest, asset=name,
                      gee_project=options["gee_project"], record_path=str(record_path),
                      created_utc=datetime.now(timezone.utc).isoformat(), **self.identity)
        if record_path.is_file():
            previous = json.loads(record_path.read_text())
            if previous.get("sha256") == digest and previous.get("asset") == name and previous.get("state") == "submitted":
                return self.status(previous)
        write_record(record_path, record)
        try:
            existing = self.ee.data.getAsset(name)
            if existing:
                if existing.get("properties", {}).get("sha256") != digest:
                    raise ValueError("Ya existe otro contenido en el asset GEE; no se sobrescribe.")
                record.update(state="done", gee_status="complete")
                write_record(record_path, record)
                return record
        except Exception as exc:
            if not self._not_found(exc):
                record.update(state="error", error=str(exc))
                write_record(record_path, record)
                raise
        try:
            self._ensure_folder(destination, collection=True)
            bucket_name, prefix = split_gcs_root(self.staging_root)
            bucket = self.client.bucket(bucket_name)
            key = "/".join(filter(None, (prefix, "_classification_uploads", stem + ".tif")))
            blob = bucket.get_blob(key, timeout=60)
            if blob is None:
                blob = bucket.blob(key, chunk_size=self.chunk_mib * 1024 * 1024)
                blob.metadata = {"sha256": digest}
                try:
                    blob.upload_from_filename(str(result.path), content_type="image/tiff", if_generation_match=0,
                                              checksum="auto", timeout=300)
                except Exception as exc:
                    if getattr(exc, "code", None) != 412:
                        raise
                    blob = bucket.get_blob(key, timeout=60)
            if (blob is None or int(blob.size) != Path(result.path).stat().st_size or
                    (blob.metadata or {}).get("sha256") != digest):
                raise ValueError("La clasificación de GCS no coincide; no se publica en GEE.")
            manifest = dict(name=name, tilesets=[dict(id="classification", sources=[dict(uris=[f"gs://{bucket_name}/{key}"])])],
                            bands=[dict(id="fire_class", tilesetId="classification", tilesetBandIndex=0,
                                        pyramidingPolicy="MODE", missingData=dict(values=[255]))],
                            startTime=self.identity["start_date"] + "T00:00:00Z",
                            endTime=self.identity["end_date"] + "T00:00:00Z",
                            properties=dict(sha256=digest, model=Path(result.model_path).name,
                                            model_id=model_id, region=region, period=period,
                                            type="monthly_burned_area", periodicity="monthly",
                                            classes="0=no_fire,1=fire;255=nodata", **self.identity))
            task_id = self.ee.data.newTaskId()[0]
            record.update(task_id=task_id, gcs_uri=f"gs://{bucket_name}/{key}", manifest=manifest)
            write_record(record_path, record)
            task = self.ee.data.startIngestion(task_id, manifest, allow_overwrite=False)
            record.update(state="submitted", gee_status="pending", operation=task["name"], task_id=task["id"])
        except Exception as exc:
            record.update(state="error", error=str(exc))
            write_record(record_path, record)
            raise
        write_record(record_path, record)
        return record

    @staticmethod
    def _not_found(exc):
        code = getattr(exc, "code", None) or getattr(getattr(exc, "resp", None), "status", None)
        if code is not None:
            return code == 404
        return "not found" in str(exc).lower() or "does not exist" in str(exc).lower()

    def _ensure_folder(self, destination, *, collection=False):
        root, tail = destination.split("/assets/", 1)
        current = root + "/assets"
        parts = tail.split("/")
        if root == "projects/earthengine-legacy" and parts[0] == "users" and len(parts) > 1:
            current += "/" + "/".join(parts[:2])
            parts = parts[2:]
        for index, part in enumerate(parts):
            current += "/" + part
            expected_type = "IMAGE_COLLECTION" if collection and index == len(parts) - 1 else "FOLDER"
            try:
                asset = self.ee.data.getAsset(current)
            except Exception as exc:
                if not self._not_found(exc):
                    raise
                asset = self.ee.data.createAsset({"type": expected_type}, current)
            normalized = {"Folder": "FOLDER", "ImageCollection": "IMAGE_COLLECTION"}.get(asset.get("type"), asset.get("type"))
            if normalized != expected_type:
                raise ValueError("El destino GEE necesita carpetas y una ImageCollection por modelo.")

    def status(self, record):
        if record.get("state") != "submitted":
            return record
        result = dict(record)
        try:
            operation = self.ee.data.getOperation(record["operation"])
            if operation.get("done"):
                if operation.get("error"):
                    result.update(state="error", gee_status="failed", error=operation["error"].get("message", "GEE falló"))
                else:
                    result.update(state="done", gee_status="complete")
            else:
                result["gee_status"] = operation.get("metadata", {}).get("state", "pending")
            result.pop("status_error", None)
        except Exception as exc:
            result["status_error"] = str(exc)
        write_record(result["record_path"], result)
        return result
