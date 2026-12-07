"""Descarga en paralelo de los archivos COG originales de una escena."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests

from .rasters import check_raster
from .stac import COMMON_BANDS
from .util import backoff_seconds


class DownloadError(RuntimeError):
    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class SceneFiles:
    folder: Path
    paths: dict
    calibration: dict
    mask_band: int | None = None

    def local_files(self) -> list[Path]:
        return sorted({Path(path) for path, _ in self.paths.values()})


def _fetch_once(session, url: str, dest: Path, check) -> dict:
    partial = dest.with_suffix(".partial.tif")
    started = time.perf_counter()
    try:
        with session.get(url, stream=True, timeout=(30, 300)) as response:
            if response.status_code != 200:
                status = response.status_code
                raise DownloadError(f"HTTP {status}", retryable=status == 429 or status >= 500)
            body_started = time.perf_counter()
            expected = response.headers.get("Content-Length")
            count = 0
            with partial.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        stream.write(chunk)
                        count += len(chunk)
        if expected and count != int(expected):
            raise DownloadError("Archivo incompleto", retryable=True)
        finished = time.perf_counter()
        check(partial)
        partial.replace(dest)
        return dict(bytes=count, request_s=finished - started, transfer_s=finished - body_started)
    finally:
        partial.unlink(missing_ok=True)


def fetch_file(url: str, dest: Path, *, attempts: int, check=check_raster, session_factory=requests.Session) -> dict:
    """Descarga a dest. Un archivo terminado de una corrida anterior se reutiliza."""
    if dest.exists() and dest.stat().st_size > 0:
        return dict(bytes=0, size=dest.stat().st_size, request_s=0.0, transfer_s=0.0, cached=True)
    for attempt in range(attempts):
        try:
            with session_factory() as session:
                result = _fetch_once(session, url, dest, check)
            return dict(result, size=dest.stat().st_size, cached=False)
        except (DownloadError, requests.exceptions.RequestException) as exc:
            if not getattr(exc, "retryable", True) or attempt == attempts - 1:
                raise
            print(f"Descarga {dest.stem}: {type(exc).__name__}; reintento {attempt + 2}/{attempts}", flush=True)
            time.sleep(backoff_seconds(attempt))


def download_scene(assets: dict, calibration: dict, folder: Path, *, label: str, workers: int,
                   attempts: int, log=None, fetch=fetch_file):
    """Obtiene los 13 archivos de bandas. Devuelve SceneFiles y las métricas de transferencia."""
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def one(band: str) -> dict:
        print(f"{label}: archivo completo {COMMON_BANDS.index(band) + 1}/13 · {band}", flush=True)
        if log:
            log("band_started", band=band)
        dest = folder / f"{band}.tif"
        t0 = time.perf_counter()
        try:
            result = fetch(assets[band].href, dest, attempts=attempts)
        except Exception as exc:
            if log:
                log("band_failed", band=band, error_type=type(exc).__name__)
            raise
        seconds = time.perf_counter() - t0
        if log:
            log("band_completed", band=band, file=str(dest), bytes=result["size"], duration_s=seconds)
        print(f"  {label}/{band}: {result['size'] / 1e6:.2f} MB · {seconds:.2f} s", flush=True)
        return result

    if log:
        log("parallel_download_started", workers=workers)
    print(f"{label}: {workers} descarga(s) paralela(s) por escena.", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="s2-download") as pool:
        futures = {pool.submit(one, band): band for band in COMMON_BANDS}
        try:
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    files = SceneFiles(folder=folder, calibration=calibration,
                       paths={band: (folder / f"{band}.tif", 1) for band in COMMON_BANDS})
    metrics = dict(
        download_s=time.perf_counter() - started,
        remote_request_s=sum(r["request_s"] for r in results.values()),
        body_transfer_s=sum(r["transfer_s"] for r in results.values()),
        received_bytes=sum(r["bytes"] for r in results.values()),
        output_bytes=sum(r["size"] for r in results.values()),
        requests=len(results), download_workers=workers, downloaded_layers=len(results),
        transfer_mode="archivos COG nativos completos; descarga en paralelo acotada hacia el disco local")
    return files, metrics
