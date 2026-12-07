"""Cola de escenas: selección, reanudación desde GCS, escenas en paralelo y progreso."""
from __future__ import annotations

import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .context import RunContext
from .gcs import find_archived
from .reports import RunReports
from .scene_job import process_scene
from .stac import Scene, list_scenes


def select_scenes(ctx: RunContext, tiles: list) -> list:
    search = ctx.settings.search
    source = search.sources[0]
    scenes = list_scenes(source, search.start_date, search.end_date, tiles)
    print("Catálogo de selección:", source, flush=True)
    ctx.log.event("scenes_selected", count=len(scenes), products=[scene.product_id for scene in scenes])
    if not scenes:
        raise ValueError("No hay escenas en la región/intervalo; amplíe las fechas.")
    return scenes


def _archived_summary(ctx: RunContext, scenes: list) -> dict:
    if not ctx.settings.gcs.enabled:
        return {}
    targets = [(scene.product_id, scene.acquisition, source)
               for scene in scenes for source in ctx.settings.search.sources]
    try:
        return find_archived(ctx.client, ctx.settings.gcs.root, targets, log=ctx.log.event)
    except Exception as exc:
        ctx.log.event("batch_inventory_failed", error_type=type(exc).__name__)
        print("Inventario GCS no disponible; se conserva la comprobación por escena.", flush=True)
        return {}


def _load_text(ctx: RunContext) -> str:
    try:
        import psutil
        free = shutil.disk_usage(ctx.settings.run.output_dir).free / 1e9
        return (f" · RAM {psutil.virtual_memory().percent:.0f}% · CPU {psutil.cpu_percent():.0f}%"
                f" · disco libre {free:.0f} GB")
    except Exception:
        return ""


def run_batch(ctx: RunContext, reports: RunReports, tiles: list) -> dict:
    settings = ctx.settings
    sources = settings.search.sources
    run = settings.run
    started = time.perf_counter()

    scenes = select_scenes(ctx, tiles)
    capped = not run.all_scenes
    if capped and not run.pending_only:
        scenes = scenes[:run.max_scenes]
    mode = "Lote completo" if run.all_scenes else "Piloto"
    print(f"{mode}: {len(scenes)} escenas · {len(sources)} fuente(s) · "
          f"hasta {run.scene_workers} escenas simultáneas.", flush=True)

    archived = _archived_summary(ctx, scenes)
    done = [scene for scene in scenes if all((scene.product_id, source) in archived for source in sources)]
    done_keys = {scene.key for scene in done}
    pending = [scene for scene in scenes if scene.key not in done_keys]
    deferred = 0
    if capped and run.pending_only:
        deferred = max(0, len(pending) - run.max_scenes)
        pending = pending[:run.max_scenes]
        keep = done_keys | {scene.key for scene in pending}
        scenes = [scene for scene in scenes if scene.key in keep]
    print(f"Resumen inicial: {len(done)} escenas completas en GCS · {len(pending)} seleccionadas "
          f"para procesar · {deferred} fuera del piloto.", flush=True)
    ctx.log.event("batch_inventory_finished", complete_scenes=len(done), pending_scenes=len(pending),
                  deferred_scenes=deferred)

    state = dict(run_id=ctx.run_id, all_scenes=run.all_scenes, start_date=settings.search.start_date,
                 end_date=settings.search.end_date, scene_workers=run.scene_workers,
                 deferred_scenes=deferred, complete=False,
                 items=[dict(reference_product=scene.product_id, source=source, status="pending")
                        for scene in scenes for source in sources])
    rows = []
    done_by_id = {scene.product_id: scene for scene in done}
    for item in state["items"]:
        scene = done_by_id.get(item["reference_product"])
        if scene is None:
            continue
        row = dict(archived[(scene.product_id, item["source"])], source=item["source"],
                   reference_product=scene.product_id, acquisition=scene.acquisition,
                   mgrs_tile=scene.tile)
        rows.append(row)
        item.update(status="complete", result=row)
        ctx.log.event("download_skipped", reference_product=scene.product_id, source=item["source"],
                      reason="batch_inventory_complete", manifest=row["gcs_manifest"])
    state["complete"] = not pending
    reports.save_state(state)
    reports.save_rows(rows)

    finished = 0
    loop_started = time.perf_counter()

    def finish(scene: Scene, future):
        nonlocal finished
        items = [item for item in state["items"] if item["reference_product"] == scene.product_id]
        try:
            results = future.result()
            rows.extend(results)
            for item in items:
                row = next((row for row in results if row["source"] == item["source"]), {})
                ok = row.get("status") == "already_in_gcs" or (
                    row.get("status") == "ok" and (not settings.gcs.enabled or row.get("gcs_status") == "ok"))
                item.update(status="complete" if ok else "failed", result=row)
        except Exception as exc:
            ctx.log.event("scene_failed", product_id=scene.product_id, error_type=type(exc).__name__)
            for item in items:
                item.update(status="failed", error=type(exc).__name__)
                rows.append(dict(reference_product=scene.product_id, source=item["source"],
                                 status="failed", error=type(exc).__name__))
            print(f"Escena falló ({type(exc).__name__}); continúa el piloto.", flush=True)
        reports.save_state(state)
        reports.save_rows(rows)
        finished += 1
        elapsed = time.perf_counter() - loop_started
        eta = elapsed / finished * (len(pending) - finished)
        failed = sum(item["status"] == "failed" for item in state["items"])
        print(f"PROGRESO {finished}/{len(pending)} · {elapsed / 60:.0f} min · ETA ~{eta / 3600:.1f} h"
              f" · fallidas {failed}{_load_text(ctx)}", flush=True)

    queue = iter(enumerate(pending, 1))
    active = {}
    with ThreadPoolExecutor(max_workers=run.scene_workers, thread_name_prefix="scene") as pool:
        try:
            while True:
                while len(active) < run.scene_workers:
                    entry = next(queue, None)
                    if entry is None:
                        break
                    index, scene = entry
                    print(f"\nESCENA PENDIENTE {index}/{len(pending)} · {scene.product_id}", flush=True)
                    ctx.log.event("scene_started", index=index, product_id=scene.product_id)
                    for item in state["items"]:
                        if item["reference_product"] == scene.product_id:
                            item["status"] = "running"
                    reports.save_state(state)
                    active[pool.submit(process_scene, ctx, scene)] = scene
                if not active:
                    break
                completed, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in completed:
                    finish(active.pop(future), future)
        except BaseException:
            for future in active:
                future.cancel()
            raise

    state["complete"] = all(item["status"] == "complete" for item in state["items"])
    reports.save_state(state, force=True)
    return dict(rows=rows, deferred_scenes=deferred, batch_elapsed_s=time.perf_counter() - started)
