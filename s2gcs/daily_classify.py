"""Clasifica las escenas diarias de una región con el random forest de fuego y guarda un GeoTIFF por escena en GCS."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

from .config import split_gcs_root
from .fire_rf import FEATURES, SCENE_FEATURES, scene_matrix, unsupported_features
from .units import DEFAULT_PIXEL_M
from .scene_access import BAND_FILES, EXCLUDE_SCL, SceneArchive, reflectance

MASKED = 255


def _refuse_lags(bundle):
    """Falla si el modelo usa algo que una escena diaria no da: meses previos o columnas de la tabla mensual."""
    if bundle.get("lags"):
        raise NotImplementedError(
            f"Este modelo usa los meses previos {bundle['lags']} (diferencias). La clasificación diaria todavía "
            "solo calcula las variables del mes de la escena: usa un modelo entrenado sin meses previos.")
    missing = unsupported_features(bundle)
    if missing:
        raise NotImplementedError(
            f"Este modelo usa bandas que una escena diaria no da: {', '.join(missing)}. La clasificación diaria "
            f"solo calcula las que salen de las seis bandas de la escena ({', '.join(SCENE_FEATURES)}): "
            "entrena con esas.")


def _fire_column(model) -> int:
    return list(model.classes_).index(1)


def classify_scene(base: str, calibration: dict, region, bundle, out_path, *, threshold: float = 0.5, shift=None,
                   strip_rows: int = 512, exclude=EXCLUDE_SCL, chunk: int = 1_000_000, pixel_m: int | None = None):
    """Clasifica la parte de una escena que cae en region (geometría EPSG:4326). pixel_m es 20 (la malla de la capa
    SCL) o 10 (la malla de B08); None toma la del entrenamiento del modelo, 20 si no la indica; las otras bandas y SCL se leen en esa malla con vecino más cercano, como hace GEE
    cuando muestrea a esa escala.
    Escribe out_path con 2 bandas: fuego (1 fuego, 0 no fuego, 255 nube, sombra, sin datos o fuera de la región)
    y probabilidad de fuego (0 a 100, 255 donde está enmascarado). Devuelve un dict con los conteos, o None cuando la escena
    no llega a la región."""
    import geopandas as gpd
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import WindowError
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds

    shift = shift or {}
    _refuse_lags(bundle)
    trained = bundle.get("pixel_m")
    explicit = pixel_m is not None
    pixel_m = pixel_m or trained or DEFAULT_PIXEL_M
    if pixel_m not in (10, 20):
        raise ValueError("pixel_m debe ser 10 o 20.")
    if explicit and trained and trained != pixel_m:
        raise ValueError(f"El modelo se entrenó con muestras de {trained} m y se pide clasificar a {pixel_m} m. "
                         "Usa el mismo tamaño de píxel: reexporta las muestras o cambia pixel_m.")
    model = bundle["model"]
    column = _fire_column(model)
    started = time.time()

    def read_on(src, bounds, rows, width):
        part = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        return src.read(1, window=part, out_shape=(rows, width), resampling=Resampling.nearest,
                        boundless=True, fill_value=0)

    with rasterio.open(f"{base}/{'SCL' if pixel_m == 20 else 'B08'}.tif") as scl_src:
        local = gpd.GeoSeries([region], crs=4326).to_crs(scl_src.crs).iloc[0]
        window = from_bounds(*local.bounds, transform=scl_src.transform).round_offsets().round_lengths()
        try:
            window = window.intersection(Window(0, 0, scl_src.width, scl_src.height))
        except WindowError:
            return None
        height, width = int(window.height), int(window.width)
        if height < 1 or width < 1:
            return None
        transform = scl_src.window_transform(window)
        inside = ~geometry_mask([local], out_shape=(height, width), transform=transform)
        if not inside.any():
            return None
        fire = np.full((height, width), MASKED, dtype="uint8")
        probability = np.full((height, width), MASKED, dtype="uint8")
        sources = {name: rasterio.open(f"{base}/{band}.tif") for name, band in BAND_FILES.items()}
        scl_file = rasterio.open(f"{base}/SCL.tif")
        counts = dict(region_pixels=int(inside.sum()), valid=0, fire=0, pixel_m=pixel_m)
        try:
            for row0 in range(0, height, strip_rows):
                rows = min(strip_rows, height - row0)
                strip = Window(window.col_off, window.row_off + row0, width, rows)
                bounds = scl_src.window_bounds(strip)
                usable = (~np.isin(read_on(scl_file, bounds, rows, width), exclude)) & inside[row0:row0 + rows]
                if not usable.any():
                    continue
                arrays = {}
                for name, src in sources.items():
                    dn = read_on(src, bounds, rows, width)
                    arrays[name] = reflectance(dn[usable], calibration[BAND_FILES[name]], shift.get(name, 0.0))
                features = scene_matrix(bundle.get("features") or FEATURES, **arrays)
                proba = np.concatenate([model.predict_proba(features[i:i + chunk])[:, column]
                                        for i in range(0, len(features), chunk)])
                fire_strip, probability_strip = fire[row0:row0 + rows], probability[row0:row0 + rows]
                fire_strip[usable] = (proba >= threshold).astype("uint8")
                probability_strip[usable] = np.round(proba * 100).astype("uint8")
                counts["valid"] += int(usable.sum())
                counts["fire"] += int((proba >= threshold).sum())
        finally:
            for src in sources.values():
                src.close()
            scl_file.close()
        crs = scl_src.crs
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", driver="GTiff", height=height, width=width, count=2, dtype="uint8", crs=crs,
                       transform=transform, nodata=MASKED, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256) as dst:
        dst.write(fire, 1)
        dst.write(probability, 2)
        dst.set_band_description(1, "fire")
        dst.set_band_description(2, "probability")
    counts["seconds"] = round(time.time() - started, 1)
    return counts


def classify_scenes(client, root: str, scenes: list[dict], region, bundle, work_dir, out_uri, *, write_client=None,
                    tag: str = "", days=None, limit: int | None = None, threshold: float = 0.5, shift=None,
                    exclude=EXCLUDE_SCL, overwrite: bool = False, local: bool = False, pixel_m: int | None = None, log=print):
    """Clasifica las escenas una a una. Cada resultado se escribe en work_dir, se sube a out_uri (una carpeta gs://)
    con write_client y se borra de work_dir. Una escena que ya está en out_uri se salta, salvo que overwrite sea True;
    entonces se clasifica de nuevo y se reemplaza. days limita las fechas, limit el número de escenas y exclude
    es la lista de clases SCL que quedan sin clasificar. Con local los archivos de cada escena se descargan a work_dir
    y se leen del disco, y se borran después de la escena. Devuelve una tabla con los resultados."""
    import pandas as pd
    from google.api_core.exceptions import PreconditionFailed
    _refuse_lags(bundle)      # falla antes de listar y bajar nada
    archive = SceneArchive(client, root)
    write_client = write_client or client
    out_bucket, out_prefix = split_gcs_root(out_uri)
    existing = {Path(b.name).name for b in client.list_blobs(out_bucket, prefix=f"{out_prefix}/") if b.name.endswith(".tif")}
    chosen = [s for s in scenes if not days or s["day"] in set(days)]
    chosen = sorted(chosen, key=lambda s: (s["day"], s["tile"], s["product"]))[:limit or None]
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_files = local
    rows = []
    for number, scene in enumerate(chosen, 1):
        name = f"rf_{tag + '_' if tag else ''}{scene['day']}_{scene['tile']}_{scene['product'].removesuffix('.SAFE')}.tif"
        existed = name in existing
        if existed and not overwrite:
            log(f"{number}/{len(chosen)} {scene['day']} {scene['tile']}: ya existe")
            rows.append(dict(day=scene["day"], tile=scene["tile"], file=name, status="exists"))
            continue
        local_path = work_dir / name
        if local_files:
            folder = work_dir / "escena" / scene["product"]
            try:
                archive.download(scene, folder)
                result = classify_scene(str(folder), archive.calibration(scene), region, bundle, local_path,
                                        threshold=threshold, shift=shift, exclude=exclude, pixel_m=pixel_m)
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        else:
            # El token de acceso dura una hora: se renueva en cada escena para que una corrida larga no se caiga
            with archive.read_env():
                result = classify_scene(archive.path(scene), archive.calibration(scene), region, bundle, local_path,
                                        threshold=threshold, shift=shift, exclude=exclude, pixel_m=pixel_m)
        if result is None:
            log(f"{number}/{len(chosen)} {scene['day']} {scene['tile']}: no toca la region")
            rows.append(dict(day=scene["day"], tile=scene["tile"], file=name, status="outside"))
            continue
        blob = write_client.bucket(out_bucket).blob(f"{out_prefix}/{name}")
        try:
            blob.upload_from_filename(str(local_path), content_type="image/tiff", timeout=600,
                                      **({} if overwrite else {"if_generation_match": 0}))
        except PreconditionFailed:
            log(f"{number}/{len(chosen)} {scene['day']} {scene['tile']}: ya existe")
            rows.append(dict(day=scene["day"], tile=scene["tile"], file=name, status="exists"))
            local_path.unlink()
            continue
        local_path.unlink()
        valid = result["valid"]
        log(f"{number}/{len(chosen)} {scene['day']} {scene['tile']}{' (reemplazado)' if existed else ''}: {valid:,} pixeles claros "
            f"({valid / max(result['region_pixels'], 1):.0%} de la region), fuego {result['fire'] / max(valid, 1):.1%}, "
            f"{result['seconds']} s")
        rows.append(dict(day=scene["day"], tile=scene["tile"], file=name, status="overwritten" if existed else "done",
                         region_pixels=result["region_pixels"], clear_pixels=valid,
                         fire_pixels=result["fire"], seconds=result["seconds"]))
    return pd.DataFrame(rows)


def classify_downloaded(folder, calibration, region, bundle, work_dir, out_uri, name, *, write_client, threshold=0.5,
                        shift=None, exclude=EXCLUDE_SCL, overwrite=False, pixel_m=None):
    """Clasifica una escena que ya está en folder (los archivos de la escena en disco) y sube el resultado a out_uri/name.
    Devuelve un dict con el estado done, overwritten, exists u outside, y los conteos."""
    from google.api_core.exceptions import PreconditionFailed
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_path = work_dir / name
    result = classify_scene(str(folder), calibration, region, bundle, local_path, threshold=threshold, shift=shift,
                            exclude=exclude, pixel_m=pixel_m)
    if result is None:
        return dict(file=name, status="outside")
    bucket, prefix = split_gcs_root(out_uri)
    blob = write_client.bucket(bucket).blob(f"{prefix}/{name}")
    try:
        blob.upload_from_filename(str(local_path), content_type="image/tiff", timeout=600,
                                  **({} if overwrite else {"if_generation_match": 0}))
    except PreconditionFailed:
        return dict(file=name, status="exists")
    finally:
        local_path.unlink(missing_ok=True)
    return dict(file=name, status="done", region_pixels=result["region_pixels"], clear_pixels=result["valid"],
                fire_pixels=result["fire"], seconds=result["seconds"], pixel_m=result["pixel_m"])
