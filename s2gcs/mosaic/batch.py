"""Compuestos de cada tile de un mes: escenas del archivo, chunks a GCS, un reporte por tile."""
from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..masks.archive import fetch_scene
from ..masks.select import complete_scenes
from ..months import month_range
from .bands import fetch_bands, out_bands, resolve_bands
from .compose import SceneSource
from .publish import open_folder, tile_state
from .tile import compose_tile
from .timing import format_timings


def process_tile(client, settings, tile: str, month: str, entries: list, *, work_dir, keep=False, crop=None,
                 compare=False, log=print) -> dict:
    """Un tile: se salta si ya está publicado; si no, obtiene escenas, compone y sube. Nunca lanza excepciones; la fila lleva el estado."""
    cfg = settings.mosaic
    bands = resolve_bands(cfg.bands)
    started = time.perf_counter()
    row = dict(tile=tile, month=month, scenes=len(entries), status="failed")
    folder = Path(work_dir) / tile
    try:
        products = [entry["product"] for entry in entries]
        uploader = open_folder(client, cfg.output_root, cfg.method, month, workers=settings.gcs.upload_workers,
                               chunk_mib=settings.gcs.chunk_mib, attempts=settings.gcs.attempts, log=log)
        # un recorte o una comparación no sube nada, así que no importa lo que ya esté publicado
        state = "missing" if (crop or compare) else tile_state(uploader.inventory, uploader.prefix, tile, method=cfg.method,
                                                  mask_classes=cfg.mask_classes, products=products,
                                                  bands=out_bands(bands))
        if state == "done":
            row.update(status="already_in_gcs")
            return row
        if state == "different":
            raise ValueError("Ya hay un compuesto distinto de esta tesela y mes en GCS (otras escenas o "
                             "parámetros); bórrelo o use otro mosaic.output_root.")

        stage = time.perf_counter()
        scenes, scene_manifests = [], {}
        for entry in entries:
            path = fetch_scene(client, entry["manifest"], folder / "scenes" / entry["product"],
                               workers=cfg.download_workers, bands=fetch_bands(bands))
            scene = SceneSource.from_record(path)
            scenes.append(scene)
            scene_manifests[scene.product_id] = entry["manifest"]
        row["fetch_s"] = round(time.perf_counter() - stage, 2)
        log(f"{tile}: {len(scenes)} escenas descargadas en {row['fetch_s']:.0f} s")

        if compare:
            from .benchmark import compare_backends, format_comparison
            result = compare_backends(scenes, mask_classes=cfg.mask_classes, bands=bands, method=cfg.method,
                                      window=cfg.window, workers=cfg.workers, crop=crop, log=log)
            log(f"{tile}: " + format_comparison(result))
            row.update(status="compared_not_uploaded", comparison=result)
            return row

        info = compose_tile(scenes, folder / "chunks", tile=tile, month=month, method=cfg.method,
                            mask_classes=cfg.mask_classes, country=cfg.country, window=cfg.window,
                            workers=cfg.workers, compression=cfg.compression, crop=crop, bands=bands, warp=cfg.warp, log=log)
        row.update(compose_s=info["seconds"], valid_pct=info["valid_pct"], pixels=info["total_pixels"],
                   timings=info["timings"])
        log(f"{tile}: " + format_timings(info["timings"], info["seconds"]))

        stage = time.perf_counter()
        if crop:
            row.update(status="ok_not_uploaded", files=info["files"])
            return row
        from .publish import clear_stale, upload_tile
        if clear_stale(uploader, info["files"]):
            log(f"{tile}: se reemplazaron archivos a medias de una ejecución anterior")
        sent = upload_tile(uploader, info["files"], info, tile=tile, month=month, method=cfg.method,
                           mask_classes=cfg.mask_classes, country=cfg.country, scene_manifests=scene_manifests,
                           warp=cfg.warp)
        row.update(status="ok", upload_s=round(time.perf_counter() - stage, 2), mb=round(sent["bytes"] / 1e6, 1),
                   manifest=sent["manifest"])
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        log(f"{tile}: falló · {row['error']}")
    finally:
        if not keep and row["status"] != "ok_not_uploaded":
            shutil.rmtree(folder, ignore_errors=True)
        row["total_s"] = round(time.perf_counter() - started, 2)
    return row


def format_markdown(report: dict) -> str:
    rows = report["tiles"]
    ok = [row for row in rows if row["status"] in ("ok", "already_in_gcs")]
    lines = [f"# Mosaico {report['month']} · {report['method']} · SCL excluye {report['mask_classes']}", "",
             f"- Bandas: {', '.join(report.get('bands', []))} · warp: {report.get('warp', 'gdal')}",
             f"- Teselas: {len(ok)} correctas de {len(rows)} · destino: {report['destination']}",
             f"- Tiempo total: {report['elapsed_s'] / 60:.1f} min", "",
             "| Tesela | Escenas | Estado | Descarga s | Compuesto s | Subida s | MB | Válido % | Total s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| {tile} | {scenes} | {status} | {fetch_s} | {compose_s} | {upload_s} | {mb} | {valid_pct} | {total_s} |"
                     .format(**{key: row.get(key, "") for key in
                                ("tile", "scenes", "status", "fetch_s", "compose_s", "upload_s", "mb", "valid_pct",
                                 "total_s")}))
        if row.get("error"):
            lines.append(f"| | | ↳ {row['error']} | | | | | | |")
    return "\n".join(lines) + "\n"


def write_report(report: dict, folder, client=None, log_prefix: tuple | None = None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"mosaic_{report['month']}_{report['run_id']}"
    (folder / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
    (folder / f"{stem}.md").write_text(format_markdown(report))
    if client is not None and log_prefix is not None:
        bucket_name, prefix = log_prefix
        try:
            blob = client.bucket(bucket_name).blob(f"{prefix}/_logs/{stem}.json")
            blob.upload_from_string(json.dumps(report, default=str).encode(), content_type="application/json",
                                    timeout=60)
        except Exception:
            pass
    return folder / f"{stem}.md"


def run_month(client, settings, month: str, *, tiles=None, source: str = "earth-search", limit_tiles=None,
              keep=False, crop=None, compare=False, report_dir=None, log=print) -> dict:
    cfg = settings.mosaic
    start, end = month_range(month)
    available = complete_scenes(client, settings.gcs.root, tiles=tiles, start_day=start, end_day=end, source=source)
    by_tile = defaultdict(list)
    for scene in available:
        by_tile[scene["tile"]].append(scene)
    chosen = sorted(by_tile)[:limit_tiles] if limit_tiles else sorted(by_tile)
    from .publish import chunk_location
    bucket, prefix = chunk_location(cfg.output_root, cfg.method, month)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = dict(month=month, method=cfg.method, mask_classes=sorted(cfg.mask_classes), run_id=run_id,
                  bands=list(resolve_bands(cfg.bands)), warp=cfg.warp,
                  destination=f"gs://{bucket}/{prefix}", scenes_available=len(available), tiles=[])
    log(f"{len(available)} escenas completas en {len(by_tile)} teselas; se procesan {len(chosen)}.")
    started = time.perf_counter()
    report_dir = report_dir or Path(cfg.work_dir) / "reports"
    for index, tile in enumerate(chosen, 1):
        log(f"[{index}/{len(chosen)}] {tile}: {len(by_tile[tile])} escenas")
        report["tiles"].append(process_tile(client, settings, tile, month, by_tile[tile],
                                            work_dir=Path(cfg.work_dir) / "tiles", keep=keep, crop=crop, compare=compare, log=log))
        report["elapsed_s"] = time.perf_counter() - started
        report["markdown"] = str(write_report(report, report_dir, client, (bucket, prefix.rsplit("/", 3)[0])))
    report.setdefault("elapsed_s", 0.0)
    return report
