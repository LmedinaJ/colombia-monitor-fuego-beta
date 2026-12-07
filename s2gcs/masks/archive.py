"""Trae de vuelta una escena archivada desde GCS para enmascararla."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from ..gcs import file_sha256, transient_errors
from ..util import backoff_seconds


def _fetch(bucket, entry: dict, dest: Path, attempts: int):
    """Descarga un objeto en su generación registrada. Un archivo local que coincida se conserva."""
    if dest.exists() and dest.stat().st_size == int(entry["bytes"]) and file_sha256(dest) == entry["sha256"]:
        return
    partial = dest.with_suffix(".partial")
    for attempt in range(attempts):
        try:
            bucket.blob(entry["object"], generation=int(entry["generation"])).download_to_filename(
                str(partial), timeout=300)
            if file_sha256(partial) != entry["sha256"]:
                raise ValueError("El archivo descargado no coincide con el manifiesto.")
            partial.replace(dest)
            return
        except transient_errors():
            if attempt == attempts - 1:
                raise
            time.sleep(backoff_seconds(attempt))
        finally:
            partial.unlink(missing_ok=True)


def fetch_scene(client, manifest_url: str, dest, *, workers: int = 6, attempts: int = 3, bands=None) -> Path:
    """Descarga los archivos listados en un manifiesto y escribe scene_inputs.json. Devuelve esa ruta.
    Con bands, solo se descargan esos archivos de banda."""
    parts = urlsplit(manifest_url)
    bucket = client.bucket(parts.netloc)
    blob = bucket.get_blob(parts.path.lstrip("/"))
    if blob is None:
        raise FileNotFoundError(f"No existe {manifest_url}")
    manifest = json.loads(blob.download_as_bytes(timeout=60))
    if manifest.get("status") != "complete":
        raise ValueError("La escena GCS no está completa.")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    chosen = {band: info for band, info in manifest["bands"].items() if bands is None or band in bands}
    if bands is not None and set(bands) - set(chosen):
        raise ValueError("Faltan bandas en el manifiesto: " + ", ".join(sorted(set(bands) - set(chosen))))
    wanted = {info["object"] for info in chosen.values()}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch, bucket, entry, dest / Path(entry["object"]).name, attempts)
                   for entry in manifest["files"] if entry["object"] in wanted]
        for future in futures:
            future.result()
    record = dict(
        product_id=manifest["product_id"], acquisition=manifest["acquisition_utc"],
        calibration=manifest["calibration"],
        bands={band: dict(file=str(dest / Path(info["object"]).name), channel=info["channel"])
               for band, info in chosen.items()})
    path = dest / "scene_inputs.json"
    path.write_text(json.dumps(record, indent=2))
    return path
