"""Los CSV de muestras exportados por 02_samples_fromMosaic.js: convención de nombres, listado, conjuntos y etiquetas."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

CSV_PREFIX = "samples_minnbr_"
NAME = re.compile(r"^samples_minnbr_(?:(?P<sample_id>\d+)_(?:(?P<updated>\d{8})_)?)?r(?P<region>\d+)_(?P<area>.+)_(?P<year>\d{4})_(?P<month>\d{2})\.csv$")


def list_sample_files(folder) -> list[dict]:
    """Los CSV samples_minnbr_*.csv de la carpeta, ordenados por región y fecha."""
    rows = []
    for path in Path(folder).glob(f"{CSV_PREFIX}*.csv"):
        fields = NAME.match(path.name)
        row = dict(path=str(path), file=path.name, size_mb=round(path.stat().st_size / 1e6, 1),
                   exported=datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d"),
                   region=None, area="", year=None, month=None, sample_id=None, updated=None)
        if fields:
            row.update(sample_id=fields["sample_id"], updated=fields["updated"], region=int(fields["region"]), area=fields["area"], year=int(fields["year"]),
                       month=int(fields["month"]))
        rows.append(row)
    return sorted(rows, key=lambda r: (r["region"] if r["region"] is not None else 999, r["year"] or 0,
                                       r["month"] or 0, r["file"]))


def _set_key(row: dict):
    """Cuál de dos conjuntos de muestras de la misma región y mes es más nuevo: la fecha en el nombre y luego el id."""
    return (row.get("updated") or "", int(row["sample_id"]) if row.get("sample_id") else -1)


def sets_by_month(rows: list[dict]) -> dict:
    """(región, año, mes) -> los archivos de esa región y mes, del más nuevo al más antiguo. Solo los que tienen región y mes."""
    groups: dict = {}
    for row in rows:
        if row["region"] is not None and row["year"] and row["month"]:
            groups.setdefault((row["region"], row["year"], row["month"]), []).append(row)
    return {key: sorted(group, key=_set_key, reverse=True) for key, group in groups.items()}


def latest_sets(rows: list[dict]) -> list[dict]:
    """Un archivo por región y mes, el conjunto de muestras más nuevo. Los archivos sin región o mes se conservan."""
    newest = {group[0]["path"] for group in sets_by_month(rows).values()}
    return [row for row in rows if row["region"] is None or not row["year"] or not row["month"]
            or row["path"] in newest]


def auto_model_name(rows: list[dict]) -> str:
    """Nombre del modelo según las muestras elegidas: rf_r01_2025-02 con una región y un mes, rf_r01_multi con
    una región y varios meses, rf_multi con varias regiones."""
    rows = [r for r in rows if r["region"] is not None and r["year"] and r["month"]]
    regions = {r["region"] for r in rows}
    months = {(r["year"], r["month"]) for r in rows}
    if not rows:
        return "rf_fire_minnbr"
    if len(regions) > 1:
        return "rf_multi"
    region = f"r{next(iter(regions)):02d}"
    if len(months) == 1:
        year, month = next(iter(months))
        return f"rf_{region}_{year}-{month:02d}"
    return f"rf_{region}_multi"


def file_label(row: dict) -> str:
    if row["region"] is None:
        return f"{row['file']} ({row['size_mb']} MB)"
    sample = f"  id {row['sample_id']}" if row.get("sample_id") else ""
    if row.get("updated"):
        sample += f" ({row['updated'][:4]}-{row['updated'][4:6]}-{row['updated'][6:]})"
    return f"r{row['region']:02d} {row['area']}  {row['year']}-{row['month']:02d}{sample}  (CSV {row['exported']}, {row['size_mb']} MB)"


def sample_lines(bundle) -> list[str]:
    """Las muestras con las que se entrenó el modelo, una línea por archivo, desde los metadatos del modelo."""
    samples = bundle.get("samples")
    if not samples:
        return ["Muestras: " + ", ".join(bundle.get("files") or ["no se guardaron"])]

    def one(value):
        return ", ".join(value) if isinstance(value, list) else (value or "?")
    lines = [f"Muestras ({len(samples)} archivos):"]
    for row in samples:
        lines.append(f"&nbsp;&nbsp;{row['file']}: id {one(row.get('sample_id') or row.get('version'))}, creada {one(row.get('created_at'))}, "
                     f"actualizada {one(row.get('sample_updated'))}, {row['points']:,} puntos, fuego {row['fire_share']:.1%}")
    return lines


def csv_tail(region_id, area: str, year, month) -> str:
    """El final del nombre de un CSV, desde la región: r01_<área>_<aaaa>_<mm>.csv"""
    return f"r{int(region_id):02d}_{area}_{year}_{int(month):02d}.csv"
