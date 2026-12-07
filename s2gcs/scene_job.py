"""Descarga una escena, la sube a GCS y limpia los archivos locales."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .context import RunContext
from .download import SceneFiles, download_scene
from .gcs import stored_scene, upload_scene
from .stac import Scene, calibrated_assets, find_item, product_uri
from .util import safe_name


def _base_row(scene: Scene, source: str, folder: Path) -> dict:
    return dict(source=source, status="failed", reference_product=scene.product_id,
                acquisition=scene.acquisition, mgrs_tile=scene.tile, extent="complete_scene",
                local_record_file=str(folder / "scene_inputs.json"), error="")


def _write_inputs(files: SceneFiles, product_id: str, path: Path):
    record = dict(
        product_id=product_id,
        bands={band: dict(file=str(Path(file).resolve()), channel=channel)
               for band, (file, channel) in files.paths.items()},
        calibration=files.calibration, mask_band=files.mask_band)
    path.write_text(json.dumps(record, indent=2))


def _remove_local(files: SceneFiles) -> dict:
    try:
        for path in files.local_files():
            if not path.resolve().is_relative_to(files.folder.resolve()):
                raise ValueError("Archivo fuera del directorio de la escena.")
            path.unlink(missing_ok=True)
    except Exception as exc:
        return dict(local_cleanup_status="failed", local_cleanup_error=type(exc).__name__)
    return dict(local_cleanup_status="ok")


def _upload(ctx: RunContext, scene: Scene, source: str, files: SceneFiles, product_id: str, log) -> dict:
    gcs = ctx.settings.gcs
    log("upload_started")
    metrics = upload_scene(
        ctx.client, gcs.root, files, product_id=product_id, acquisition=scene.acquisition,
        geometry=scene.geometry, source=source, workers=gcs.upload_workers,
        chunk_mib=gcs.chunk_mib, attempts=gcs.attempts)
    log("upload_completed", manifest=metrics["gcs_manifest"], duration_s=metrics["gcs_upload_s"])
    print(f"GCS {source}: subida OK · {metrics['gcs_upload_s']:.1f} s · "
          f"{metrics['gcs_uploaded_raster_bytes'] / 1e6:.0f} MB · "
          f"{metrics['gcs_effective_MB_s']:.1f} MB/s", flush=True)
    return metrics


def process_source(ctx: RunContext, scene: Scene, source: str) -> dict:
    """Una fila de resumen de la escena en una fuente."""
    settings = ctx.settings
    folder = ctx.scenes_dir / safe_name(scene.product_id) / source
    row = _base_row(scene, source, folder)

    def log(event, **fields):
        ctx.log.event(event, source=source, reference_product=scene.product_id, **fields)

    started = time.perf_counter()
    log("download_started", acquisition=scene.acquisition)
    try:
        selection_started = time.perf_counter()
        item, match = find_item(scene, source)
        product_id = product_uri(item)
        if settings.gcs.enabled:
            log("gcs_inventory_check", product_id=product_id)
            stored = stored_scene(ctx.client, settings.gcs.root, product_id, scene.acquisition, source)
            if stored:
                row.update(stored)
                log("download_skipped", reason="already_complete_in_gcs", manifest=stored["gcs_manifest"])
                print(f"{source}: ya existe completa en GCS; no se descarga.", flush=True)
                return row
        assets, calibration, metadata_bytes = calibrated_assets(item, source)
        metadata_s = time.perf_counter() - selection_started
        files, metrics = download_scene(
            assets, calibration, folder, label=source, workers=settings.download.workers,
            attempts=settings.download.attempts, log=log)
    except Exception as exc:
        row["error"] = type(exc).__name__
        print(f"{source}: descarga falló ({row['error']}). Se conserva el informe y las otras fuentes.", flush=True)
        log("download_failed", error_type=type(exc).__name__)
        return row

    props = item.properties
    _write_inputs(files, product_id, Path(row["local_record_file"]))
    row.update(
        metrics, status="ok", product_id=item.id, source_product_id=product_id, match=match,
        processing_baseline=str(props.get("s2:processing_baseline", "")),
        spectral_calibration=json.dumps(calibration),
        boa_offset_already_applied=props.get("earthsearch:boa_offset_applied") if source == "earth-search" else False,
        metadata_s=metadata_s, metadata_bytes=metadata_bytes,
        download_stage_s=time.perf_counter() - started,
        effective_MB_s=metrics["received_bytes"] / 1e6 / max(metrics["download_s"], 1e-9))
    print(f"{source}: descarga terminada · {row['download_s']:.2f} s · {row['received_bytes'] / 1e6:.2f} MB", flush=True)
    log("download_completed", product_id=product_id, bytes=metrics["received_bytes"],
        duration_s=metrics["download_s"], files=[str(path) for path in files.local_files()])

    if not settings.gcs.enabled:
        row["gcs_status"] = "not_selected"
        return row
    try:
        row.update(_upload(ctx, scene, source, files, product_id, log))
    except Exception as exc:
        row.update(gcs_status="failed", gcs_error=type(exc).__name__)
        print(f"GCS {source}: subida falló ({type(exc).__name__}); archivos locales conservados.", flush=True)
        log("upload_failed", error_type=type(exc).__name__)
        return row
    if settings.run.cleanup_after_upload:
        row.update(_remove_local(files))
        log("local_rasters_removed" if row["local_cleanup_status"] == "ok" else "local_cleanup_failed")
    return row


def process_scene(ctx: RunContext, scene: Scene) -> list:
    """Filas de una escena, una por fuente, con el tiempo que tomó la escena."""
    started = time.perf_counter()
    rows = [process_source(ctx, scene, source) for source in ctx.settings.search.sources]
    elapsed = time.perf_counter() - started
    for row in rows:
        row["scene_elapsed_s"] = elapsed
    return rows
