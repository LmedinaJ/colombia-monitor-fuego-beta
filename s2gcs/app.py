"""Ejecuta una corrida del pipeline a partir de la configuración validada."""
from __future__ import annotations

from pathlib import Path

from .config import Settings
from .util import new_run_id


def execute(settings: Settings) -> dict:
    from .batch import run_batch
    from .context import RunContext
    from .gcs import authenticate
    from .reports import EventLog, RunMirror, RunReports
    from .tiles import resolve_tiles

    run_id = new_run_id()
    output_dir = Path(settings.run.output_dir)
    run_dir = output_dir / "download_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = EventLog(run_dir / "download_log.jsonl", run_id)
    tiles = resolve_tiles(settings.search)
    log.event("run_started", sources=settings.search.sources, start_date=settings.search.start_date,
              end_date=settings.search.end_date, all_scenes=settings.run.all_scenes,
              scene_workers=settings.run.scene_workers, download_workers=settings.download.workers,
              gcs_upload_workers=settings.gcs.upload_workers, gcs_upload_chunk_mib=settings.gcs.chunk_mib,
              save_to_gcs=settings.gcs.enabled, allowed_tiles=tiles)
    print("Fuentes activas:", ", ".join(settings.search.sources), flush=True)
    print("Log:", log.path, flush=True)
    print(f"Búsqueda: {len(tiles)} teselas.", flush=True)
    print("Teselas seleccionadas:", ", ".join(tiles), flush=True)

    client = authenticate(settings.gcs.project) if settings.gcs.enabled else None
    try:
        mirror = (RunMirror(client, settings.gcs.root, run_id, settings.gcs.report_every_s)
                  if client is not None else None)
        reports = RunReports(run_dir, log, mirror)
        ctx = RunContext(settings=settings, run_id=run_id, run_dir=run_dir,
                         scenes_dir=output_dir / "scenes", log=log, client=client)
        result = run_batch(ctx, reports, tiles)
        rows = result["rows"]
        extra = []
        if settings.preview.enabled:
            from .preview import plot_grid
            print("Generando vista previa SCL…", flush=True)
            shown = [r for r in rows if r["status"] in ("ok", "already_in_gcs")][:settings.preview.max_scenes]
            grid = plot_grid(shown, run_dir / "scl_original_masked_grid.png",
                             client=client, show=settings.preview.show,
                             max_side=settings.preview.max_side, log=log.event)
            if grid:
                extra.append(Path(grid))
        log.event("run_finished", downloads_ok=sum(r["status"] == "ok" for r in rows),
                  downloads_failed=sum(r["status"] not in ("ok", "already_in_gcs") for r in rows),
                  downloads_skipped=sum(r["status"] == "already_in_gcs" for r in rows),
                  uploads_ok=sum(r.get("gcs_status") == "ok" for r in rows),
                  uploads_failed=sum(r.get("gcs_status") == "failed" for r in rows))
        header = dict(run_id=run_id, scene_workers=settings.run.scene_workers,
                      download_workers=settings.download.workers,
                      upload_workers=settings.gcs.upload_workers, upload_chunk_mib=settings.gcs.chunk_mib,
                      deferred_scenes=result["deferred_scenes"],
                      batch_elapsed_s=round(result["batch_elapsed_s"], 3))
        return dict(reports.finish(rows, header, extra), rows=rows)
    except Exception as exc:
        log.event("run_failed", error_type=type(exc).__name__)
        raise
    finally:
        if client is not None:
            client.close()
