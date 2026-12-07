"""Resumen de las escenas guardadas en GCS: conteos, meses, días y tamaños."""
from __future__ import annotations

import calendar
from collections import Counter

from .config import split_gcs_root
from .stac import COMMON_BANDS

EXPECTED_FILES = frozenset([f"{band}.tif" for band in COMMON_BANDS] + ["manifest.json"])


def scan(client, root: str, *, start_day: str | None = None, end_day: str | None = None, tiles=None,
         progress: bool = True):
    """Archivos por carpeta de escena. Devuelve {(tile, día, fuente, nivel, producto): {nombre: bytes}} y el conteo
    de objetos fuera de la estructura de escenas. Con tiles, solo se listan esas carpetas."""
    bucket_name, base = split_gcs_root(root)
    prefix = base + "/" if base else ""
    scenes, outside, seen = {}, 0, 0
    for listed in ([prefix + f"{tile}/" for tile in tiles] if tiles else [prefix]):
        for blob in client.list_blobs(bucket_name, prefix=listed, page_size=1000, timeout=60):
            seen += 1
            parts = blob.name[len(prefix):].split("/")
            if parts[0] == "_logs":
                continue
            if len(parts) != 6 or not parts[-1]:
                outside += 1
                continue
            tile, day, source, level, product, name = parts
            if (start_day and day < start_day) or (end_day and day >= end_day):
                continue
            scenes.setdefault((tile, day, source, level, product), {})[name] = int(blob.size or 0)
            if progress and seen % 10000 == 0:
                print(f"Inventario GCS: {seen:,} objetos revisados…", flush=True)
    return scenes, outside


def scene_issue(files: dict) -> str | None:
    missing = sorted(EXPECTED_FILES - set(files))
    extra = sorted(set(files) - EXPECTED_FILES)
    parts = []
    if missing:
        parts.append("faltan: " + ", ".join(missing))
    if extra:
        parts.append("sobran: " + ", ".join(extra))
    return "; ".join(parts) or None


def summarize(scenes: dict, outside: int = 0) -> dict:
    months, days, per_count, sources, problems, sizes = {}, {}, Counter(), Counter(), [], []
    tiles = set()
    for key, files in scenes.items():
        tile, day, source, level, _ = key
        size = sum(files.values())
        per_count[len(files)] += 1
        sources[(source, level)] += 1
        sizes.append(size)
        tiles.add(tile)
        issue = scene_issue(files)
        if issue:
            problems.append((key, issue))
        for bucket, label in ((months, day[:7]), (days, day)):
            entry = bucket.setdefault(label, dict(scenes=0, files=0, bytes=0, tiles=set(), days=set(), problems=0))
            entry["scenes"] += 1
            entry["files"] += len(files)
            entry["bytes"] += size
            entry["tiles"].add(tile)
            entry["days"].add(day)
            entry["problems"] += bool(issue)
    return dict(scenes=len(scenes), files=sum(per_count[n] * n for n in per_count), bytes=sum(sizes),
                min_bytes=min(sizes, default=0), max_bytes=max(sizes, default=0), tiles=len(tiles),
                per_count=per_count, sources=sources, problems=sorted(problems), months=months,
                days=days, outside=outside)


def compare_catalog(stored: dict, catalog_scenes, root: str) -> dict:
    """Escenas del catálogo frente a lo que hay en GCS. catalog_scenes: objetos Scene.
    Devuelve listas de (tile, día, fuente, producto): faltantes, incompletas (los archivos no coinciden) y el
    conteo de las completas. Las escenas guardadas que el catálogo no devolvió se listan como sobrantes."""
    from .gcs import scene_location
    base = split_gcs_root(root)[1]
    by_folder = {"/".join((tile, day, source, level, product)): (key, files)
                 for key, files in stored.items() for tile, day, source, level, product in [key]}
    wanted, missing, incomplete, complete = set(), [], [], 0
    for scene in catalog_scenes:
        _, prefix = scene_location(root, scene.product_id, scene.acquisition, scene.source)
        folder = prefix[len(base) + 1:] if base else prefix
        wanted.add(folder)
        label = tuple(folder.split("/"))
        if folder not in by_folder:
            missing.append((label[0], label[1], label[2], label[4]))
        elif scene_issue(by_folder[folder][1]):
            incomplete.append((label[0], label[1], label[2], label[4], scene_issue(by_folder[folder][1])))
        else:
            complete += 1
    extra = sorted((key[0], key[1], key[2], key[4]) for folder, (key, _) in by_folder.items() if folder not in wanted)
    return dict(catalog=len(wanted), complete=complete, missing=sorted(missing), incomplete=sorted(incomplete),
                extra=extra)


def format_comparison(result: dict, limit: int = 30) -> str:
    lines = [f"Earth Search: {result['catalog']:,} escenas · completas en GCS: {result['complete']:,}"
             f" · faltan: {len(result['missing']):,} · incompletas: {len(result['incomplete']):,}"
             f" · en GCS y no en el catálogo: {len(result['extra']):,}"]
    for title, rows in (("Faltan en GCS", result["missing"]), ("Incompletas", result["incomplete"]),
                        ("En GCS, no en el catálogo", result["extra"])):
        if rows:
            lines += ["", f"{title}:"] + ["  " + "  ".join(row) for row in rows[:limit]]
            if len(rows) > limit:
                lines.append(f"  … {len(rows) - limit:,} más")
    if not (result["missing"] or result["incomplete"]):
        lines += ["", "Todo lo que está en el catálogo ya está completo en GCS."]
    return "\n".join(lines)


def check_manifest(client, root: str, key: tuple) -> str | None:
    """None cuando el manifiesto de una escena concuerda con sus objetos; si no, el primer problema encontrado.
    Revisa el hash del manifiesto, el esquema, y la generación, tamaño y sha256 de cada archivo que el manifiesto lista."""
    import hashlib
    import json
    from .gcs import _manifest_files, list_objects, scene_location
    tile, day, source, level, product = key
    bucket_name, prefix = scene_location(root, product, f"{day}T00:00:00Z", source)
    inventory = list_objects(client, bucket_name, prefix + "/")
    blob = inventory.get(f"{prefix}/manifest.json")
    if blob is None:
        return "sin manifest"
    content = blob.download_as_bytes(timeout=60)
    if (blob.metadata or {}).get("sha256") != hashlib.sha256(content).hexdigest():
        return "manifest alterado o incompleto"
    try:
        manifest = json.loads(content)
        entries = {entry["object"]: entry for entry in manifest["files"]}
    except (ValueError, KeyError, TypeError):
        return "manifest ilegible"
    for name, entry in sorted(entries.items()):
        remote = inventory.get(name)
        short = name.rsplit("/", 1)[-1]
        if remote is None:
            return f"{short} no existe"
        if int(remote.size) != int(entry["bytes"]):
            return f"{short} tamaño {int(remote.size):,} y el manifest dice {int(entry['bytes']):,}"
        if str(remote.generation) != str(entry["generation"]):
            return f"{short} cambió después de subirse"
        if (remote.metadata or {}).get("sha256") != entry["sha256"]:
            return f"{short} sha256 distinto al del manifest"
    try:
        valid = _manifest_files(manifest, product_id=product, source=source, prefix=prefix, inventory=inventory)
    except (ValueError, KeyError, TypeError):
        valid = None
    return None if valid else "manifest con campos inválidos"


def verify_scenes(client, root: str, keys, workers: int = 8, progress: bool = True) -> list:
    """[(clave, problema)] de las escenas cuyo manifiesto no concuerda con GCS."""
    from concurrent.futures import ThreadPoolExecutor
    keys = list(keys)
    problems = []

    def one(key):
        try:
            return key, check_manifest(client, root, key)
        except Exception as exc:
            return key, f"error al revisar: {type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (key, problem) in enumerate(pool.map(one, keys), 1):
            if problem:
                problems.append((key, problem))
            if progress and index % 100 == 0:
                print(f"Verificación: {index:,}/{len(keys):,} escenas…", flush=True)
    return sorted(problems)


def format_verification(problems: list, checked: int, limit: int = 30) -> str:
    lines = [f"Verificación de descarga: {checked:,} escenas revisadas · con problemas: {len(problems):,}"]
    for key, problem in problems[:limit]:
        lines.append("  " + "/".join(key) + f"  {problem}")
    if len(problems) > limit:
        lines.append(f"  … {len(problems) - limit:,} más")
    if not problems:
        lines.append("Todos los archivos coinciden con su manifest (tamaño, generación y sha256).")
    return "\n".join(lines)


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} TB"


def missing_days(month: str, present: set) -> list:
    year, number = int(month[:4]), int(month[5:])
    every = [f"{month}-{day:02d}" for day in range(1, calendar.monthrange(year, number)[1] + 1)]
    return [day for day in every if day not in present]


def format_report(summary: dict, root: str, *, show_days: bool = False, all_days: bool = False,
                  problems_limit: int = 20) -> str:
    total = summary["scenes"]
    lines = [f"Archivo: {root}",
             f"Escenas: {total:,} · Archivos: {summary['files']:,} · Tamaño: {human(summary['bytes'])}"]
    if total:
        lines.append(f"Por escena: media {human(summary['bytes'] / total)} · mín {human(summary['min_bytes'])}"
                     f" · máx {human(summary['max_bytes'])}")
    lines.append(f"Teselas distintas: {summary['tiles']:,} · Fuentes: "
                 + ", ".join(f"{source}/{level} {count:,}" for (source, level), count in sorted(summary["sources"].items())))
    if summary["outside"]:
        lines.append(f"Objetos fuera del esquema de escenas: {summary['outside']:,}")

    lines += ["", f"Archivos por escena (esperado {len(EXPECTED_FILES)}):"]
    for count, scenes in sorted(summary["per_count"].items(), reverse=True):
        mark = "" if count == len(EXPECTED_FILES) else "  <-- revisar"
        lines.append(f"  {count:>3} archivos: {scenes:,} escenas{mark}")

    problems = summary["problems"]
    if problems:
        lines += ["", f"Escenas con problemas: {len(problems):,}"]
        for key, issue in problems[:problems_limit]:
            lines.append("  " + "/".join(key) + f"  {issue}")
        if len(problems) > problems_limit:
            lines.append(f"  … {len(problems) - problems_limit:,} más (use --problems)")

    lines += ["", f"{'mes':<8} {'escenas':>8} {'días':>8} {'teselas':>8} {'archivos':>9} {'tamaño':>10} {'problemas':>10}"]
    gaps = []
    for month, entry in sorted(summary["months"].items()):
        year, number = int(month[:4]), int(month[5:])
        lines.append(f"{month:<8} {entry['scenes']:>8,} {len(entry['days']):>3}/{calendar.monthrange(year, number)[1]:<4}"
                     f" {len(entry['tiles']):>8} {entry['files']:>9,} {human(entry['bytes']):>10} {entry['problems']:>10,}")
        absent = missing_days(month, entry["days"])
        if absent:
            gaps.append(f"  {month}: {', '.join(day[8:] for day in absent)}")
    if gaps:
        lines += ["", "Días sin escenas:"] + gaps

    if show_days or all_days:
        # por defecto solo los días con problemas; all_days lista todos los días
        rows = [(day, entry) for day, entry in sorted(summary["days"].items()) if all_days or entry["problems"]]
        lines += ["", f"{'día':<11} {'escenas':>8} {'teselas':>8} {'tamaño':>10} {'problemas':>10}"]
        if not rows:
            lines.append("ningún día con problemas")
        for day, entry in rows:
            lines.append(f"{day:<11} {entry['scenes']:>8,} {len(entry['tiles']):>8} "
                         f"{human(entry['bytes']):>10} {entry['problems']:>10,}")
    return "\n".join(lines)
