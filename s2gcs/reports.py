"""Registros de la corrida, resúmenes CSV y sus copias en GCS."""
from __future__ import annotations

import csv
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from .config import split_gcs_root

CONTENT_TYPES = {".jsonl": "application/x-ndjson", ".csv": "text/csv", ".png": "image/png",
                 ".json": "application/json"}
TIMING_KEYS = ("download_stage_s", "download_s", "gcs_hash_s", "gcs_raster_metadata_s",
               "gcs_files_upload_wall_s", "gcs_manifest_s", "gcs_upload_s", "scene_elapsed_s",
               "effective_MB_s", "gcs_effective_MB_s", "gcs_uploaded_objects", "gcs_reused_objects")


class EventLog:
    """Líneas JSON solo de agregado, seguras de llamar desde varios hilos."""

    def __init__(self, path: Path, run_id: str):
        self.path, self.run_id = Path(path), run_id
        self._lock = Lock()

    def event(self, name: str, **fields):
        entry = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), run_id=self.run_id,
                     event=name, **fields)
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")

    def snapshot(self, dest: Path):
        with self._lock:
            dest.write_bytes(self.path.read_bytes())


def write_csv(path: Path, rows: list):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    partial = path.with_suffix(".partial.csv")
    with partial.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def write_json(path: Path, data, sort_keys: bool = False):
    partial = path.with_suffix(".partial.json")
    partial.write_text(json.dumps(data, indent=2, sort_keys=sort_keys), encoding="utf-8")
    partial.replace(path)


class RunMirror:
    """Copia los archivos de la corrida a GCS_ROOT/_logs/<run_id>/ con verificación de generación."""

    def __init__(self, client, root: str, run_id: str, every_s: float):
        self.bucket_name, base = split_gcs_root(root)
        self.prefix = "/".join(filter(None, (base, "_logs", run_id)))
        self.bucket = client.bucket(self.bucket_name)
        self.every_s = every_s
        self._generations = {}
        self._last = {}

    @property
    def url(self) -> str:
        return f"gs://{self.bucket_name}/{self.prefix}/"

    def due(self, key: str, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and key in self._last and now - self._last[key] < self.every_s:
            return False
        self._last[key] = now
        return True

    def upload(self, path: Path):
        from google.api_core.exceptions import PreconditionFailed
        key = f"{self.prefix}/{path.name}"
        for attempt in range(2):
            blob = self.bucket.blob(key)
            try:
                blob.upload_from_filename(str(path), content_type=CONTENT_TYPES[path.suffix],
                                          checksum="auto", timeout=120,
                                          if_generation_match=self._generations.get(path.name, 0))
            except PreconditionFailed:
                remote = self.bucket.get_blob(key, timeout=60)
                if attempt == 0 and remote is not None:
                    self._generations[path.name] = int(remote.generation)
                    continue
                raise
            self._generations[path.name] = int(blob.generation)
            return


class RunReports:
    """Archivos locales de una corrida y sus copias espaciadas en GCS."""

    def __init__(self, run_dir: Path, log: EventLog, mirror: RunMirror | None = None):
        self.log, self.mirror = log, mirror
        self.summary = run_dir / "download_summary.csv"
        self.state_path = run_dir / "batch_state.json"
        self.timing_path = run_dir / "upload_test_results.json"

    def _mirror_run_files(self, files):
        for path in files:
            try:
                self.mirror.upload(path)
            except Exception as exc:
                self.log.event("report_upload_failed", file=path.name, error_type=type(exc).__name__)
                print(f"Reporte GCS falló ({type(exc).__name__}); copia local conservada.", flush=True)

    def save_rows(self, rows: list):
        write_csv(self.summary, rows)
        if self.mirror is None or not self.mirror.due("reports"):
            return
        with tempfile.TemporaryDirectory(prefix=".log_snapshot_", dir=self.summary.parent) as work:
            snapshot = Path(work) / self.log.path.name
            self.log.snapshot(snapshot)
            self._mirror_run_files([self.summary, snapshot])

    def save_state(self, state: dict, force: bool = False):
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(self.state_path, state, sort_keys=True)
        if self.mirror is not None and self.mirror.due("state", force):
            self._mirror_run_files([self.state_path])

    def finish(self, rows: list, header: dict, extra_files=()) -> dict:
        """CSV final y resumen de tiempos. Devuelve las rutas y la carpeta de registros en GCS."""
        write_csv(self.summary, rows)
        scenes = []
        for row in rows:
            if row["status"] == "already_in_gcs":
                continue
            scenes.append(dict(
                product=row.get("source_product_id") or row.get("reference_product"),
                source=row["source"], status=row["status"], gcs_status=row.get("gcs_status"),
                error=row.get("error") or row.get("gcs_error"),
                downloaded_MB=round(row.get("received_bytes", 0) / 1e6, 2),
                uploaded_MB=round(row.get("gcs_uploaded_raster_bytes", 0) / 1e6, 2),
                **{key: round(row[key], 3) for key in TIMING_KEYS if row.get(key) is not None}))
        timing = dict(header, skipped_complete=sum(row["status"] == "already_in_gcs" for row in rows),
                      scenes=scenes,
                      timing_notes="gcs_upload_s abarca el listado, el hash, las subidas y el manifiesto. "
                                   "Las sumas por archivo en el CSV no son tiempo transcurrido.")
        write_json(self.timing_path, timing)
        result = dict(download_log=str(self.log.path), download_summary=str(self.summary),
                      upload_test_results=str(self.timing_path))
        if self.mirror is not None:
            print("Subiendo logs finales a GCS…", flush=True)
            self._mirror_run_files([self.log.path, self.summary, self.timing_path, self.state_path,
                                    *extra_files])
            result["gcs_logs"] = self.mirror.url
            print("Logs GCS:", self.mirror.url, flush=True)
        print("Log de descarga:", self.log.path, "\nResumen CSV:", self.summary, flush=True)
        print("\n=== UPLOAD_TEST_RESULTS ===\n" + json.dumps(timing, indent=2)
              + "\n=== END_UPLOAD_TEST_RESULTS ===", flush=True)
        return result
