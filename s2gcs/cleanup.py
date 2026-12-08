"""Ver qué modelos y clasificaciones hay en GCS y GEE, y borrar los que se elijan. Siempre se puede ensayar sin borrar.

Listar solo lee. Borrar empieza en modo de prueba (dry_run=True): devuelve la tabla de lo que borraría sin tocar nada.
Lo que se borra se limita a los nombres y carpetas que se pasan: modelos (nombre.joblib y su nombre.json), archivos
rf_*.tif de carpetas de resultados e imágenes de una colección de GEE.
"""
from __future__ import annotations

from pathlib import Path

from .config import split_gcs_root
from .rf_export import NAME, REGION


# --- Qué hay -------------------------------------------------------------------------------------------------------------
def available_models(client, models_uri: str):
    """Tabla de los modelos de una carpeta de GCS: modelo, mb, actualizado y si tiene su archivo de metadatos (.json)."""
    import pandas as pd
    from .fire_rf import list_models
    bucket, prefix = split_gcs_root(models_uri)
    with_json = {Path(b.name).stem for b in client.list_blobs(bucket, prefix=prefix + "/" if prefix else "")
                 if b.name.endswith(".json")}
    rows = [dict(modelo=row["name"], mb=row["size_mb"], actualizado=_day(row["updated"]), json=row["name"] in with_json,
                 uri=row["uri"]) for row in list_models(client, models_uri)]
    return pd.DataFrame(rows, columns=["modelo", "mb", "actualizado", "json", "uri"])


def result_folders(client, results_uri: str):
    """Tabla de lo clasificado bajo la carpeta de resultados: una fila por carpeta (región y mes) y tag, con cuántas escenas
    hay, su tamaño, el rango de fechas de las escenas y cuándo se clasificó por última vez."""
    import pandas as pd
    bucket, prefix = split_gcs_root(results_uri)
    found = {}
    for blob in client.list_blobs(bucket, prefix=prefix + "/" if prefix else ""):
        parts = blob.name[len(prefix) + 1 if prefix else 0:].split("/")
        if len(parts) != 2 or not parts[1].startswith("rf_") or not parts[1].endswith(".tif"):
            continue
        fields = NAME.match(parts[1])
        row = found.setdefault((parts[0], fields["tag"] if fields else "?"), dict(
            carpeta=parts[0], tag=fields["tag"] if fields else "?", escenas=0, mb=0.0, desde="9999", hasta="", clasificado=""))
        row["escenas"] += 1
        row["mb"] += (blob.size or 0) / 1e6
        if fields:
            row["desde"], row["hasta"] = min(row["desde"], fields["day"]), max(row["hasta"], fields["day"])
        row["clasificado"] = max(row["clasificado"], _day(getattr(blob, "updated", None)))
    rows = [dict(row, mb=round(row["mb"], 1), desde=row["desde"] if row["desde"] != "9999" else "") for row in found.values()]
    return pd.DataFrame(rows, columns=["carpeta", "tag", "escenas", "mb", "desde", "hasta", "clasificado"]).sort_values(
        ["carpeta", "tag"], ignore_index=True)


def gee_images(ee, collection: str, limit: int = 5000):
    """Tabla de las imágenes de una colección de GEE con sus propiedades: asset, region, mes, fecha, tile, tag, modelo y
    cuándo se clasificó. Si la colección no existe, la tabla queda vacía."""
    import pandas as pd
    columns = ["asset", "region", "mes", "fecha", "tile", "tag", "modelo", "clasificado"]
    try:
        info = ee.ImageCollection(collection).limit(limit).getInfo()
    except ee.EEException:
        return pd.DataFrame(columns=columns)
    rows = []
    for feature in info.get("features", []):
        p = feature.get("properties", {})
        rows.append(dict(asset=feature["id"], region=p.get("region"), mes=p.get("month"), fecha=p.get("date"), tile=p.get("tile"),
                         tag=p.get("tag"), modelo=p.get("model"), clasificado=p.get("classified_at")))
    return pd.DataFrame(rows, columns=columns).sort_values("asset", ignore_index=True)


def _day(value) -> str:
    return value.strftime("%Y-%m-%d") if value is not None and hasattr(value, "strftime") else ""


# --- Borrar ----------------------------------------------------------------------------------------------------------------
def delete_models(client, models_uri: str, names, *, dry_run: bool = True):
    """Borra los modelos con esos nombres (nombre.joblib y nombre.json). Devuelve una tabla con cada archivo y su estado:
    dry_run (no se borró), deleted o missing."""
    import pandas as pd
    bucket_name, prefix = split_gcs_root(models_uri)
    bucket = client.bucket(bucket_name)
    rows = []
    for name in names:
        if "/" in name or not name:
            raise ValueError(f"{name!r} no es un nombre de modelo: pase el nombre sin carpeta ni extensión.")
        for extension in (".joblib", ".json"):
            path = f"{prefix}/{name}{extension}" if prefix else f"{name}{extension}"
            blob = bucket.get_blob(path)
            if blob is None:
                rows.append(dict(archivo=f"gs://{bucket_name}/{path}", estado="missing"))
                continue
            if not dry_run:
                blob.delete()
            rows.append(dict(archivo=f"gs://{bucket_name}/{path}", estado="dry_run" if dry_run else "deleted"))
    return pd.DataFrame(rows, columns=["archivo", "estado"])


def delete_results(client, results_uri: str, folders, *, tag: str = "", dry_run: bool = True):
    """Borra los rf_*.tif de esas carpetas de resultados (por ejemplo "r01_2025-02"). Con tag, solo los de esa corrida
    (rf_<tag>_*.tif). Solo toca archivos rf_*.tif de esas carpetas. Devuelve una tabla con cada archivo y su estado."""
    import pandas as pd
    bucket_name, prefix = split_gcs_root(results_uri)
    rows = []
    for folder in folders:
        if not folder or "/" in folder:
            raise ValueError(f"{folder!r} no es una carpeta de resultados: pase solo el nombre, por ejemplo r01_2025-02.")
        base = f"{prefix}/{folder}/" if prefix else f"{folder}/"
        for blob in client.list_blobs(bucket_name, prefix=base + (f"rf_{tag}_" if tag else "rf_")):
            name = blob.name[len(base):]
            if "/" in name or not name.endswith(".tif"):
                continue
            if not dry_run:
                blob.delete()
            rows.append(dict(archivo=f"gs://{bucket_name}/{blob.name}", mb=round((blob.size or 0) / 1e6, 1),
                             estado="dry_run" if dry_run else "deleted"))
    return pd.DataFrame(rows, columns=["archivo", "mb", "estado"])


def folder_fields(folder: str):
    """La región (número) y el mes (AAAA-MM) de una carpeta de resultados r01_2025-02, o (None, None) si no sigue el nombre."""
    match = REGION.match(folder)
    month = folder.rsplit("_", 1)[-1]
    return (int(match["region"]) if match else None), (month if len(month) == 7 and month[4] == "-" else None)


def gee_images_of(images, folders, *, tag: str = ""):
    """De la tabla de gee_images, las imágenes que corresponden a esas carpetas de resultados (misma región y mes) y, si se
    da, a ese tag."""
    import pandas as pd
    parts = []
    for folder in folders:
        region, month = folder_fields(folder)
        if region is None or month is None:
            continue
        part = images[(images["region"] == region) & (images["mes"] == month)]
        parts.append(part[part["tag"] == tag] if tag else part)
    if not parts:
        return images.iloc[0:0]
    return pd.concat(parts).drop_duplicates("asset").reset_index(drop=True)


def delete_gee_images(ee, assets, *, dry_run: bool = True):
    """Borra esas imágenes de GEE (ids completos de asset). Devuelve una tabla con cada una y su estado: dry_run, deleted o
    missing."""
    import pandas as pd
    rows = []
    for asset in assets:
        try:
            ee.data.getAsset(asset)
        except ee.EEException:
            rows.append(dict(asset=asset, estado="missing"))
            continue
        if not dry_run:
            ee.data.deleteAsset(asset)
        rows.append(dict(asset=asset, estado="dry_run" if dry_run else "deleted"))
    return pd.DataFrame(rows, columns=["asset", "estado"])
