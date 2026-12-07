"""Mosaicos mensuales que ya están en GCS (COG, chunks, tiles). Solo lectura."""
from __future__ import annotations

import re

import pandas as pd

from .config import split_gcs_root

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2", "dayOfYear")
SYMBOLS = {"completo": "✓", "parcial": "~", "sin COG": "chunks", "falta": "—"}
_MONTH = re.compile(r"^\d{4}_\d{2}$")
_BAND = re.compile(r"_(?:minnbr|median)_(.+)_\d{4}_\d{2}_cog\.tif$", re.IGNORECASE)


def monthly_mosaics(client, root: str, method: str = "MINNBR") -> list[dict]:
    """Una fila por mes y carpeta (COG, CHUNKS, _month_tiles, REGIONS) bajo root/MÉTODO.
    root es la carpeta MONTHLY, no SINGLE_MOSAICS."""
    bucket, base = split_gcs_root(root)
    prefix = f"{base}/{method.upper()}/" if base else f"{method.upper()}/"
    found = {}
    for blob in client.list_blobs(bucket, prefix=prefix):
        parts = blob.name[len(prefix):].split("/")
        if len(parts) < 3 or not _MONTH.match(parts[0]):
            continue
        row = found.setdefault((parts[0], parts[1]), dict(
            month=parts[0].replace("_", "-"), folder=parts[1], files=0, bytes=0, bands=set(), updated=None))
        row["files"] += 1
        row["bytes"] += int(blob.size or 0)
        if parts[1] == "COG":
            match = _BAND.search(parts[-1])
            if match:
                row["bands"].add(match.group(1))
        updated = getattr(blob, "updated", None)
        if updated and (row["updated"] is None or updated > row["updated"]):
            row["updated"] = updated
    return [found[key] for key in sorted(found)]


def _months(first: str, last: str):
    year, month = int(first[:4]), int(first[5:7])
    while f"{year}-{month:02d}" <= last:
        yield f"{year}-{month:02d}"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def mosaic_months(rows: list[dict], through: str | None = None) -> list[dict]:
    """Una fila por mes desde el primero encontrado hasta el último (o hasta through, AAAA-MM): completo cuando el COG
    tiene las siete bandas, parcial cuando faltan algunas, sin COG cuando solo hay otra carpeta,
    falta cuando no hay nada."""
    by_month = {}
    for row in rows:
        by_month.setdefault(row["month"], {})[row["folder"]] = row
    if not by_month:
        return []
    last = max([*by_month, through] if through else list(by_month))
    status = []
    for month in _months(min(by_month), last):
        folders = by_month.get(month, {})
        cog = folders.get("COG")
        if cog and set(BANDS) <= cog["bands"]:
            state = "completo"
        elif cog:
            state = "parcial"
        else:
            state = "sin COG" if folders else "falta"
        status.append(dict(
            month=month, state=state,
            cog_gb=round(cog["bytes"] / 1e9, 2) if cog else 0.0,
            missing_bands=[band for band in BANDS if cog and band not in cog["bands"]],
            others={name: round(row["bytes"] / 1e9, 2) for name, row in sorted(folders.items()) if name != "COG"},
            updated=max((row["updated"] for row in folders.values() if row["updated"]), default=None)))
    return status


def mosaic_grid(status: list[dict]) -> pd.DataFrame:
    """Años como filas y meses como columnas: ✓ completo, ~ parcial, chunks sin COG, — falta."""
    years = sorted({item["month"][:4] for item in status})
    grid = pd.DataFrame("", index=years, columns=[f"{month:02d}" for month in range(1, 13)])
    for item in status:
        grid.loc[item["month"][:4], item["month"][5:7]] = SYMBOLS[item["state"]]
    grid.index.name = "año"
    return grid


def mosaic_problems(status: list[dict]) -> pd.DataFrame:
    """Meses que no están completos o que tienen otras carpetas (CHUNKS sobrantes, _month_tiles, REGIONS)."""
    rows = [dict(mes=item["month"], estado=item["state"], cog_gb=item["cog_gb"],
                 bandas_que_faltan=", ".join(item["missing_bands"]),
                 otras_carpetas=", ".join(f"{name} {gb} GB" for name, gb in item["others"].items()))
            for item in status if item["state"] != "completo" or item["others"]]
    return pd.DataFrame(rows, columns=["mes", "estado", "cog_gb", "bandas_que_faltan", "otras_carpetas"])


def mosaic_bands(rows: list[dict]) -> pd.DataFrame:
    """Cada banda encontrada en las carpetas COG, con los meses que la tienen y el primero y el último."""
    months = {}
    for row in rows:
        if row["folder"] == "COG":
            for band in row["bands"]:
                months.setdefault(band, []).append(row["month"])
    table = [dict(banda=band, meses=len(found), primero=min(found), ultimo=max(found),
                  esperada="sí" if band in BANDS else "no")
             for band, found in months.items()]
    table.sort(key=lambda item: (BANDS.index(item["banda"]) if item["banda"] in BANDS else len(BANDS), item["banda"]))
    return pd.DataFrame(table, columns=["banda", "meses", "primero", "ultimo", "esperada"])
