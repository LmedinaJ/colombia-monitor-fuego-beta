"""Qué muestras hay (en Drive o en GEE), por región y mes, para decidir con cuáles se entrena cada región.

drive_inventory lee los CSV de la carpeta de Drive (nombres y también su contenido: filas, fuego, y cuántas filas quedaron sin dato en
las ventanas, que es lo que pasa cuando faltan mosaicos mensuales). gee_inventory lista los assets que exporta 02_samples_fromMosaic.js
a LIBRARY_SAMPLES/SAMPLES_DELTAS. por_region resume cualquiera de las dos tablas.
"""
from __future__ import annotations

import re
from pathlib import Path

from .sample_files import NAME, list_sample_files

SENTINEL = -9999
WINDOW_COLUMN = "NDVI_12m_pre"           # sin dato aquí: faltan mosaicos de los 12 meses anteriores
YEAR_COLUMN = "NBR_min_anterior"         # sin dato aquí: faltan los mosaicos del año anterior (o el CSV no la trae)
COLUMNS = ["region", "mes", "set", "actualizado", "exportado", "ultimo", "filas", "fuego", "no_fuego", "pct_fuego", "pixel_m",
           "sin_dato_12m", "sin_dato_anterior", "area", "archivo"]
_ASSET = re.compile(r"^samples_minnbr_(?P<sample_id>\d+)_(?P<updated>\d{8})_r(?P<region>\d+)_(?P<area>.+)_(?P<year>\d{4})_(?P<month>\d{2})$")


def _day(text) -> str:
    return f"{text[:4]}-{text[4:6]}-{text[6:]}" if text else ""


def _mark_latest(frame):
    """Marca con ultimo=True el set más nuevo de cada región y mes (por fecha del nombre y luego por id)."""
    if frame.empty:
        return frame.assign(ultimo=[])
    key = frame.assign(_id=frame["set"].map(lambda value: int(value) if str(value).isdigit() else -1))
    newest = key.sort_values(["actualizado", "_id"]).groupby(["region", "mes"]).tail(1).index
    return frame.assign(ultimo=frame.index.isin(newest))


def drive_inventory(folder):
    """Una fila por CSV samples_minnbr_*.csv de la carpeta: región, mes, set, filas, fuego y no fuego, y qué porcentaje de las filas
    quedó sin dato (-9999) en NDVI_12m_pre y en NBR_min_anterior. Un CSV sin esas columnas cuenta como 100 % sin dato."""
    import pandas as pd
    rows = []
    for item in list_sample_files(folder):
        if item["region"] is None:
            continue
        table = pd.read_csv(item["path"])
        fire = pd.to_numeric(table["fire"], errors="coerce") if "fire" in table else pd.Series(dtype=float)

        def missing(column):
            if column not in table or not len(table):
                return 100.0
            values = pd.to_numeric(table[column], errors="coerce")
            return round(float(((values == SENTINEL) | values.isna()).mean() * 100), 1)

        pixel = table["scale_m"].dropna().iloc[0] if "scale_m" in table and table["scale_m"].notna().any() else None
        rows.append(dict(region=item["region"], mes=f"{item['year']}-{item['month']:02d}", set=item["sample_id"] or "",
                         actualizado=_day(item["updated"]), filas=len(table), fuego=int((fire == 1).sum()),
                         no_fuego=int((fire == 0).sum()), pixel_m=None if pixel is None else int(pixel),
                         sin_dato_12m=missing(WINDOW_COLUMN), sin_dato_anterior=missing(YEAR_COLUMN), area=item["area"],
                         archivo=item["file"]))
    return _finish(pd.DataFrame(rows, columns=[c for c in COLUMNS if c not in ("ultimo", "pct_fuego")]))


def gee_inventory(ee, folder: str, limit: int = 5000):
    """Una fila por tabla de la carpeta de assets (SAMPLES_DELTAS): región, mes, set, fecha del set y fecha en que se exportó el asset. Solo lee los nombres: las filas y el
    fuego no se consultan para no hacer una llamada por asset (están en el CSV de Drive)."""
    import pandas as pd
    rows, token = [], None
    while True:
        listing = ee.data.listAssets({"parent": folder, "pageSize": 1000, **({"pageToken": token} if token else {})})
        for asset in listing.get("assets", []):
            if asset.get("type") != "TABLE":
                continue
            name = (asset.get("id") or asset.get("name", "")).rsplit("/", 1)[-1]
            fields = _ASSET.match(name)
            if fields:
                rows.append(dict(region=int(fields["region"]), mes=f"{fields['year']}-{fields['month']}", set=fields["sample_id"],
                                 actualizado=_day(fields["updated"]), exportado=(asset.get("updateTime") or "")[:10],
                                 area=fields["area"], archivo=name))
        token = listing.get("nextPageToken")
        if not token or len(rows) >= limit:
            break
    return _finish(pd.DataFrame(rows, columns=["region", "mes", "set", "actualizado", "exportado", "area", "archivo"]))


def _finish(frame):
    frame = _mark_latest(frame.sort_values(["region", "mes", "actualizado", "set"], ignore_index=True) if len(frame) else frame)
    if {"fuego", "no_fuego"} <= set(frame.columns):
        total = (frame["fuego"] + frame["no_fuego"]).where(lambda s: s > 0)
        frame["pct_fuego"] = (frame["fuego"] / total * 100).round(1)
    return frame[[c for c in COLUMNS if c in frame.columns]]


def por_region(inventory, solo_ultimo: bool = False):
    """Resumen por región: cuántos meses y sets hay, cuáles meses, y las filas totales con fuego y no fuego. Por defecto cuenta todos los sets:
    un set puede completar a otro (por ejemplo el 0004 trae solo no fuego y el 0001 el fuego), así que quedarse con el más nuevo
    puede dejar una región sin fuego. Con solo_ultimo se cuenta únicamente el set más nuevo de cada región y mes."""
    import pandas as pd
    frame = inventory[inventory["ultimo"]] if solo_ultimo and "ultimo" in inventory else inventory
    rows = []
    for region, group in frame.groupby("region"):
        row = dict(region=region, tablas=len(group), meses=", ".join(sorted(set(group["mes"]))))
        for column in ("filas", "fuego", "no_fuego"):
            if column in group:
                row[column] = int(group[column].sum())
        if "sin_dato_12m" in group:
            row["sin_dato_12m_max"] = float(group["sin_dato_12m"].max())
            row["sin_dato_anterior_max"] = float(group["sin_dato_anterior"].max())
        rows.append(row)
    return pd.DataFrame(rows)
