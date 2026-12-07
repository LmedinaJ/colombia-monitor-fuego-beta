"""Máscaras para una lista de escenas, con el tiempo de cada paso."""
from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import MaskConfig
from ..gcs import scene_location
from ..util import safe_name
from .archive import fetch_scene
from .inputs import SceneBands
from .report import comparison_figure
from .runner import Models, run_scene

from .report import method_title
from .scl import CLASS_NAMES as SCL_CLASS_NAMES
STEPS = ("read", "model", "blend", "write")


def parse_items(values) -> list[str]:
    """Product ids, URL de manifiestos o carpetas locales de escenas. Las líneas en blanco y los comentarios # se saltan."""
    items = []
    for value in values:
        text = str(value).split("#", 1)[0].strip()
        if text and text not in items:
            items.append(text)
    return items


def resolve_manifest(client, root: str, product: str, source: str) -> str:
    """URL gs:// del manifiesto de un producto, mirando el día de su nombre y los días alrededor."""
    match = re.search(r"_(\d{8})T\d{6}_", product)
    if not match:
        raise ValueError(f"No se reconoce la fecha en {product}")
    day = datetime.strptime(match.group(1), "%Y%m%d").date()
    for offset in (0, -1, 1):
        stamp = f"{(day + timedelta(days=offset)).isoformat()}T12:00:00+00:00"
        bucket, prefix = scene_location(root, product, stamp, source)
        if client.bucket(bucket).get_blob(f"{prefix}/manifest.json") is not None:
            return f"gs://{bucket}/{prefix}/manifest.json"
    raise FileNotFoundError(f"No hay manifiesto en GCS para {product} ({source})")


def hardware_info() -> dict:
    info = dict(python=platform.python_version(), platform=platform.platform(), cpus=os.cpu_count())
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.cuda.is_available())
        if info["cuda"]:
            props = torch.cuda.get_device_properties(0)
            info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 1e9, 1), cuda_version=torch.version.cuda)
    except ImportError:
        pass
    return info


def _folder_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.glob("*.tif"))


def _prepare(item: str, *, client, root, source, work_dir: Path, log):
    """Devuelve la ruta de scene_inputs.json, los segundos gastados en obtenerla, los bytes y si es una copia temporal."""
    local = Path(item)
    if local.is_dir():
        return local / "scene_inputs.json", 0.0, 0, False
    manifest = item if item.startswith("gs://") else resolve_manifest(client, root, item, source)
    if manifest.startswith("gs://") and not manifest.endswith(".json"):
        manifest = manifest.rstrip("/") + "/manifest.json"
    folder = work_dir / safe_name(Path(manifest).parent.name)
    log(f"Descargando de GCS: {manifest}")
    started = time.perf_counter()
    try:
        record = fetch_scene(client, manifest, folder)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return record, time.perf_counter() - started, _folder_bytes(folder), True


def _not_clear_pct(result: dict) -> float:
    valid = result.get("valid_pixels") or 0
    return round(100 * (1 - result["retained_pixels"] / valid), 2) if valid else 0.0


def process_item(item: str, cfg: MaskConfig, *, client, root, source, work_dir, out_dir, models, methods,
                 crop, keep, show, log) -> dict:
    row = dict(item=item, status="failed")
    started = time.perf_counter()
    folder = None
    try:
        record, fetch_s, fetch_bytes, temporary = _prepare(item, client=client, root=root, source=source,
                                                          work_dir=Path(work_dir), log=log)
        folder = record.parent if temporary else None
        scene = SceneBands.from_record(record)
        window = scene.crop(*crop) if crop else scene.full
        scene_out = Path(out_dir) / safe_name(scene.product_id.removesuffix(".SAFE") or "scene")
        summary = run_scene(scene, cfg, scene_out, methods=methods, window=window, log=log, models=models)
        figure_started = time.perf_counter()
        figure = comparison_figure(scene, summary, scene_out / "masks_comparison.png", show=show)
        figure_s = time.perf_counter() - figure_started
        row.update(
            status="ok", product=scene.product_id, window=summary["window"], figure=figure,
            fetch_s=round(fetch_s, 2), fetch_MB=round(fetch_bytes / 1e6, 1),
            fetch_MB_s=round(fetch_bytes / 1e6 / fetch_s, 1) if fetch_s else None,
            figure_s=round(figure_s, 2),
            methods={name: dict(seconds=round(result["seconds"], 2), timings=result["timings"],
                                not_clear_pct=_not_clear_pct(result), device=result.get("device"),
                                excluded_classes=result.get("excluded_classes"))
                     for name, result in summary["methods"].items()},
            scl_class_pct=next((result["class_pct"] for result in summary["methods"].values()
                                if "class_pct" in result), None))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        log(f"Escena falló: {row['error']}")
    finally:
        if folder is not None and not keep:
            shutil.rmtree(folder, ignore_errors=True)
    row["total_s"] = round(time.perf_counter() - started, 2)
    return row


def flat_rows(report: dict) -> list[dict]:
    rows = []
    for index, row in enumerate(report["scenes"], 1):
        flat = dict(n=index, product=row.get("product", row["item"]), status=row["status"],
                    error=row.get("error", ""), fetch_s=row.get("fetch_s"), fetch_MB=row.get("fetch_MB"),
                    fetch_MB_s=row.get("fetch_MB_s"))
        for name, result in row.get("methods", {}).items():
            flat[f"{name}_s"] = result["seconds"]
            for step, seconds in result["timings"].items():
                flat[f"{name}_{step}_s"] = seconds
            flat[f"{name}_not_clear_pct"] = result["not_clear_pct"]
        flat.update(figure_s=row.get("figure_s"), total_s=row["total_s"])
        rows.append(flat)
    return rows


def _fmt(value, digits=1):
    return "" if value is None else f"{value:.{digits}f}"


def format_markdown(report: dict) -> str:
    ok = [row for row in report["scenes"] if row["status"] == "ok"]
    methods = list(dict.fromkeys(name for row in ok for name in row.get("methods", {})))
    hardware = report["hardware"]
    gpu = f"{hardware['gpu']} ({hardware['gpu_memory_gb']} GB)" if hardware.get("gpu") else "sin GPU"
    lines = ["# Máscaras: prueba de tiempos", "",
             f"- Equipo: {gpu} · {hardware.get('cpus')} CPU · {hardware.get('ram_gb', '?')} GB RAM · torch {hardware.get('torch', '?')}",
             f"- Escenas: {len(ok)} correctas de {len(report['scenes'])} · métodos: {', '.join(methods)}",
             *([f"- Selección: {report['selection']['description']}"] if report.get("selection") else []),
             "- Carga de modelos (una vez, no incluida abajo): "
             + ", ".join(f"{name} {seconds:.1f} s" for name, seconds in report["model_load_s"].items()),
             f"- Tiempo total del lote: {report['batch_s'] / 60:.1f} min", "",
             "## Tiempo por escena (segundos)", ""]
    header = ["#", "Escena", "GCS", "MB/s"] + [method_title(m) for m in methods] + ["Figura", "Total"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    def cells(row, index):
        return ([str(index), row.get("product", row["item"]).removesuffix(".SAFE"), _fmt(row.get("fetch_s")),
                 _fmt(row.get("fetch_MB_s"), 0)]
                + [_fmt(row.get("methods", {}).get(m, {}).get("seconds")) for m in methods]
                + [_fmt(row.get("figure_s")), _fmt(row["total_s"])])
    for index, row in enumerate(report["scenes"], 1):
        lines.append("| " + " | ".join(cells(row, index)) + " |")
        if row["status"] != "ok":
            lines.append(f"| | ↳ {row.get('error', '')} |" + " |" * (len(header) - 2))
    if ok:
        def column(getter):
            return [value for value in (getter(row) for row in ok) if value is not None]
        getters = ([lambda r: r.get("fetch_s"), lambda r: r.get("fetch_MB_s")]
                   + [(lambda m: lambda r: r.get("methods", {}).get(m, {}).get("seconds"))(m) for m in methods]
                   + [lambda r: r.get("figure_s"), lambda r: r["total_s"]])
        for label, reducer in (("Suma", sum), ("Media", lambda v: sum(v) / len(v))):
            values = [reducer(column(g)) if column(g) else None for g in getters]
            lines.append("| | **" + label + "** | " + " | ".join(
                _fmt(v, 0 if g is getters[1] else 1) for v, g in zip(values, getters)) + " |")

        lines += ["", "## Dentro de cada método (segundos, media por escena)", "",
                  "| Método | Lectura de bandas | Modelo | Mezcla | Escritura |", "|---|---|---|---|---|"]
        for method in methods:
            steps = []
            for step in STEPS:
                values = [row["methods"][method]["timings"][step] for row in ok
                          if method in row["methods"] and step in row["methods"][method]["timings"]]
                steps.append(_fmt(sum(values) / len(values), 1) if values else "")
            lines.append(f"| {method_title(method)} | " + " | ".join(steps) + " |")

        classes = {}
        for method in methods:
            codes = next((row["methods"][method].get("excluded_classes") for row in ok
                          if method in row["methods"] and row["methods"][method].get("excluded_classes")), None)
            if codes:
                classes[method] = ",".join(str(code) for code in codes)
        lines += ["", "## Nubes y sombras (% de píxeles no claros)", "",
                  "| Escena | " + " | ".join(method_title(m) + (f" ({classes[m]})" if m in classes else "")
                                              for m in methods) + " |",
                  "|---|" + "---|" * len(methods)]
        for row in ok:
            lines.append(f"| {row['product'].removesuffix('.SAFE')} | " + " | ".join(
                _fmt(row["methods"].get(m, {}).get("not_clear_pct")) for m in methods) + " |")
        shares = [row for row in ok if row.get("scl_class_pct")]
        if shares:
            codes = sorted(SCL_CLASS_NAMES)
            lines += ["", "## Clases SCL (% de la escena)", "",
                      "| Escena | " + " | ".join(f"{code} {SCL_CLASS_NAMES[code]}" for code in codes) + " |",
                      "|---|" + "---|" * len(codes)]
            for row in shares:
                lines.append(f"| {row['product'].removesuffix('.SAFE')} | " + " | ".join(
                    _fmt(row["scl_class_pct"].get(str(code), row["scl_class_pct"].get(code)), 1) for code in codes) + " |")
        lines += ["", "## Figuras", ""]
        lines += [f"- {row['product'].removesuffix('.SAFE')}: `{row['figure']}`" for row in ok]
    return "\n".join(lines) + "\n"


def write_reports(report: dict, out_dir) -> dict:
    out_dir = Path(out_dir)
    paths = dict(json=out_dir / "masks_test_report.json", csv=out_dir / "masks_test_report.csv",
                 markdown=out_dir / "masks_test_report.md")
    paths["json"].write_text(json.dumps(report, indent=2))
    rows = flat_rows(report)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with paths["csv"].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    paths["markdown"].write_text(format_markdown(report))
    return {name: str(path) for name, path in paths.items()}


def run_batch(items, cfg: MaskConfig, *, client=None, root: str = "", source: str = "earth-search",
              work_dir="/content/mask_scenes", out_dir="/content/sentinel2_masks", methods=None, crop=None,
              keep: bool = False, show: bool = False, log=print, selection: dict | None = None) -> dict:
    """Corre las máscaras en cada ítem. El reporte se reescribe después de cada escena."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = list(methods or cfg.methods)
    started = time.perf_counter()
    models = Models(cfg)
    log("Cargando modelos…")
    if "cloudsen12" in methods:
        models.cloudsen12()
    if "omnicloudmask" in methods:
        models.warm_up_omnicloudmask()
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), hardware=hardware_info(),
                  settings=dict(methods=methods, device=models.device, crop=crop,
                                cloudsen12=dict(window=cfg.cloudsen12_window, stride=cfg.cloudsen12_stride,
                                                resampling=cfg.cloudsen12_resampling),
                                omnicloudmask=dict(nir=cfg.omnicloudmask_nir, version=cfg.omnicloudmask_version,
                                                   patch=cfg.omnicloudmask_patch, overlap=cfg.omnicloudmask_overlap)),
                  model_load_s=dict(models.load_seconds), selection=selection, scenes=[], batch_s=0.0)
    for number, item in enumerate(items, 1):
        log(f"\nESCENA {number}/{len(items)} · {item}")
        report["scenes"].append(process_item(
            item, cfg, client=client, root=root, source=source, work_dir=work_dir, out_dir=out_dir,
            models=models, methods=methods, crop=crop, keep=keep, show=show, log=log))
        report["batch_s"] = time.perf_counter() - started
        report["files"] = write_reports(report, out_dir)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return report
