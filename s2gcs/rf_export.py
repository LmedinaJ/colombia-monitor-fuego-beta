"""Subir los GeoTIFF de la clasificación a GCS y crear los assets de GEE a partir de ellos."""
from __future__ import annotations

import re
from pathlib import Path

from .config import split_gcs_root

# rf_<tag>_<YYYY-MM-DD>_<tile>_<product>.tif
NAME = re.compile(r"^rf_(?P<tag>.+?)_(?P<day>\d{4}-\d{2}-\d{2})_(?P<tile>\d{2}[A-Z]{3})_(?P<product>.+)\.tif$")
REGION = re.compile(r"^r(?P<region>\d+)(_|$)")      # el tag empieza con la región, por ejemplo r01_scl013810
BANDS = [("fire", "MODE"), ("probability", "MEAN")]
MASKED = 255


def result_files(folder, tag: str | None = None) -> list[Path]:
    """Los rf_*.tif de la carpeta de resultados. Con tag, solo los de esa corrida (rf_<tag>_*.tif)."""
    return sorted(Path(folder).glob(f"rf_{tag}_*.tif" if tag else "rf_*.tif"))


def _clean(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)


def asset_name(file_name: str) -> str:
    """Nombre corto del asset: región, tile y fecha, por ejemplo r01_18NVG_2025-02-01."""
    fields = NAME.match(Path(file_name).name)
    if not fields:
        return _clean(Path(file_name).stem)
    region = REGION.match(fields["tag"])
    start = f"r{int(region['region']):02d}" if region else _clean(fields["tag"])
    return f"{start}_{fields['tile']}_{fields['day']}"


def asset_names(files) -> dict:
    """El nombre del asset de cada archivo. Si dos archivos darían el mismo nombre, por ejemplo dos escenas del mismo
    tile el mismo día, el primero (en orden de nombre de archivo) se queda con el nombre y los demás llevan _2, _3..."""
    names, count = {}, {}
    for file in sorted(files):
        base = asset_name(file)
        count[base] = count.get(base, 0) + 1
        names[file] = base if count[base] == 1 else f"{base}_{count[base]}"
    return names


def upload_to_gcs(client, files, gcs_dir: str, *, dry_run: bool = True, chunk_mib: int = 16):
    """Sube cada archivo a gcs_dir sin pisar los que ya están. Con dry_run solo dice qué haría.
    Devuelve una tabla con el archivo, su URI en GCS y el estado."""
    import pandas as pd
    from google.api_core.exceptions import PreconditionFailed
    bucket_name, prefix = split_gcs_root(gcs_dir)
    bucket = client.bucket(bucket_name)
    rows = []
    for path in map(Path, files):
        name = "/".join(filter(None, (prefix, path.name)))
        row = dict(file=path.name, gcs_uri=f"gs://{bucket_name}/{name}", mb=round(path.stat().st_size / 1e6, 1))
        if bucket.get_blob(name) is not None:
            row["status"] = "exists"
        elif dry_run:
            row["status"] = "dry_run"
        else:
            try:
                bucket.blob(name, chunk_size=chunk_mib * 1024 * 1024).upload_from_filename(
                    str(path), content_type="image/tiff", if_generation_match=0, timeout=600)
                row["status"] = "uploaded"
            except PreconditionFailed:
                row["status"] = "exists"
        rows.append(row)
    return pd.DataFrame(rows)


def gcs_results(client, uri: str, tag: str | None = None):
    """Los rf_*.tif que hay en una carpeta de GCS, con la forma que espera ingest_to_gee: file, gcs_uri, mb y status."""
    import pandas as pd
    bucket_name, prefix = split_gcs_root(uri)
    rows = []
    for blob in client.list_blobs(bucket_name, prefix=f"{prefix}/rf_{tag}_" if tag else f"{prefix}/rf_"):
        if blob.name.endswith(".tif"):
            rows.append(dict(file=Path(blob.name).name, gcs_uri=f"gs://{bucket_name}/{blob.name}",
                             mb=round((blob.size or 0) / 1e6, 1), status="exists",
                             classified_at=blob.updated.strftime("%Y-%m-%d") if getattr(blob, "updated", None) else ""))
    return pd.DataFrame(rows, columns=["file", "gcs_uri", "mb", "status", "classified_at"]).sort_values("file", ignore_index=True)


def download_results(client, uri: str, folder, tag: str | None = None) -> list[Path]:
    """Baja a folder los rf_*.tif de una carpeta de GCS (los que ya están completos se saltan). Devuelve las rutas."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bucket_name, _ = split_gcs_root(uri)
    bucket = client.bucket(bucket_name)
    paths = []
    for row in gcs_results(client, uri, tag).itertuples():
        dest = folder / row.file
        name = row.gcs_uri.removeprefix(f"gs://{bucket_name}/")
        blob = bucket.get_blob(name)
        if blob is None:
            continue
        if not (dest.exists() and dest.stat().st_size == int(blob.size or -1)):
            blob.download_to_filename(str(dest))
        paths.append(dest)
    return paths


def gee_manifest(gcs_uri: str, asset_id: str, file_name: str, extra: dict | None = None) -> dict:
    """Manifiesto de ingesta de una imagen de GEE: dos bandas, fire y probability, y el 255 como sin dato."""
    fields = NAME.match(file_name)
    properties = dict(source="rf_daily")
    manifest = dict(
        name=asset_id,
        tilesets=[dict(sources=[dict(uris=[gcs_uri])])],
        bands=[dict(id=band, tilesetBandIndex=index, pyramidingPolicy=policy, missingData=dict(values=[MASKED]))
               for index, (band, policy) in enumerate(BANDS)],
    )
    if fields:
        region = REGION.match(fields["tag"])
        properties.update(tag=fields["tag"], date=fields["day"], month=fields["day"][:7], tile=fields["tile"])
        if region:
            properties["region"] = int(region["region"])
        manifest["startTime"] = f"{fields['day']}T00:00:00Z"
    properties.update({key: value for key, value in (extra or {}).items() if value not in (None, "")})
    manifest["properties"] = properties
    return manifest


def ensure_collection(ee, collection: str) -> None:
    """Crea las carpetas y la colección de imágenes si no existen."""
    parts = collection.split("/")
    for i in range(4 if parts[0] == "projects" else 1, len(parts) + 1):
        path = "/".join(parts[:i])
        try:
            ee.data.getAsset(path)
        except ee.EEException:
            ee.data.createAsset(dict(type="IMAGE_COLLECTION" if i == len(parts) else "FOLDER"), path)


def model_properties(bundle) -> dict:
    """Lo que dice una imagen de GEE sobre el modelo que la clasificó: model (nombre), model_trained_at y pixel_m."""
    return dict(model=bundle.get("name"), model_trained_at=bundle.get("trained_at"), pixel_m=bundle.get("pixel_m"))


def ingest_to_gee(upload, collection: str, *, dry_run: bool = True, ee=None, overwrite: bool = False,
                  properties: dict | None = None):
    """Crea un asset por cada archivo que ya está en GCS, todos en la misma colección de imágenes. Los assets que
    existen se saltan, salvo con overwrite=True: se borran y se crean otra vez (estado replaced). properties se
    agrega a las de cada imagen (por ejemplo model_properties(bundle)); cada imagen lleva además classified_at, la fecha
    del archivo en GCS. Cada imagen se llama region_tile_fecha y lleva las propiedades region, date, month, tile y tag.
    upload es la tabla de upload_to_gcs. Devuelve una tabla con el asset y el id de la tarea."""
    import pandas as pd
    if ee is None:
        import ee
    ready = upload[upload["status"].isin(["uploaded", "exists", "dry_run"])]
    if not dry_run:
        ensure_collection(ee, collection)
    names = asset_names(list(ready["file"]))
    rows = []
    for _, item in ready.iterrows():
        asset_id = f"{collection}/{names[item['file']]}"
        row = dict(file=item["file"], asset=asset_id)
        if dry_run:
            row["status"] = "dry_run"
        else:
            found = _asset_exists(ee, asset_id)
            if found and not overwrite:
                row["status"] = "exists"
            else:
                if found:
                    ee.data.deleteAsset(asset_id)
                extra = dict(properties or {}, classified_at=item.get("classified_at", ""))
                manifest = gee_manifest(item["gcs_uri"], asset_id, item["file"], extra)
                task = ee.data.startIngestion(ee.data.newTaskId(1)[0], manifest)
                row.update(status="replaced" if found else "started", task=task.get("id", ""))
        rows.append(row)
    return pd.DataFrame(rows)


def _asset_exists(ee, asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException:
        return False
