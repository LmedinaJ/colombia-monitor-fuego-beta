"""Prepara el mosaico de una región y un mes: encuentra los tiles, compone los que faltan y recorta la región."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ..months import month_range
from .fetch import fetch_chunks, published_tiles, tile_box
from .region import COMPOSITE_BANDS, build_region_composite
from .regions import tiles_from_archive
from .regional_archive import archived_region, local_matches, region_request, restore_region, save_region


class PrepareError(ValueError):
    """Algo que el usuario puede corregir: sin escenas, sin compuestos, una región sin datos."""


def region_dir(out_dir, region_id, month: str) -> Path:
    start, end = month_range(month)
    return Path(out_dir) / f"region_{region_id}" / f"fire_composite_{start}_{end}"


def reusable(folder: Path, *, region_id, resolution_m, extras, crs, tiles) -> bool:
    """True cuando el archivo de la región en folder se hizo con esta configuración a partir de estos tiles."""
    tif, meta = folder / "fire_quality_mosaic.tif", folder / "fire_quality_mosaic.json"
    if not (tif.is_file() and meta.is_file()):
        return False
    try:
        data = json.loads(meta.read_text())
        same_crs = crs is None or _crs_name(data["crs"]) == _crs_name(crs)
        return (data["status"] == "complete" and str(data["region_id"]) == str(region_id)
                and float(data["resolution_m"]) == float(resolution_m)
                and data["bands"] == [*COMPOSITE_BANDS, *extras] and same_crs
                and sorted(data["tiles"]) == sorted(tiles))
    except (ValueError, KeyError, TypeError):
        return False


def _crs_name(crs) -> str:
    import rasterio
    return rasterio.crs.CRS.from_user_input(crs).to_string()


def prepare_region(client, settings, *, geometry, region_id, month: str, wanted=None, resolution_m: float = 20,
                   crs=None, extras=(), build_missing: bool = False, out_dir, keep_chunks: bool = False,
                   reuse: bool = True, published=None, log=print) -> dict:
    """Archivo de la región para el canvas de entrenamiento. geometry es la región en EPSG:4326.
    wanted: tiles que necesita la región; por defecto los límites de los tiles publicados, con huellas de escenas opcionales."""
    import geopandas as gpd
    cfg = settings.mosaic
    start, end = month_range(month)
    if published is None:
        published = published_tiles(client, cfg.output_root, cfg.method, month)
    here = {tile: m for tile, m in published.items() if tile_box(m).intersects(geometry)}
    if wanted is None:
        wanted = sorted(here)
        if not here or build_missing:
            try:
                wanted = sorted(set(wanted) | set(tiles_from_archive(
                    client, settings.gcs.root, geometry, start_day=start, end_day=end)))
            except Exception as exc:
                if not here:
                    raise PrepareError(str(exc)) from exc
                log(f"Aviso: no se pudo consultar el archivo de adquisiciones ({type(exc).__name__}); "
                    "se usan los mosaicos de teselas disponibles.")
    log(f"Teselas que intersectan la región ({len(wanted)}): {' '.join(wanted)}")

    missing = sorted(set(wanted) - set(published))
    folder = region_dir(out_dir, region_id, month)
    if missing and build_missing:
        from .batch import run_month
        log(f"Faltan {len(missing)} teselas en GCS, se componen ahora: {' '.join(missing)}")
        run_month(client, settings, month, tiles=missing, log=log)
        published = published_tiles(client, cfg.output_root, cfg.method, month)
        here = {tile: m for tile, m in published.items() if tile_box(m).intersects(geometry)}
        missing = sorted(set(wanted) - set(published))
    if missing:
        log(f"Aviso: sin compuesto en GCS para {' '.join(missing)}; la región quedará con huecos.")
    if not here:
        raise PrepareError("No hay compuestos mensuales para esta región y mes.")
    log(f"Compuestos usados ({len(here)}): {' '.join(sorted(here))}")

    series = gpd.GeoSeries([geometry], crs=4326)
    use_crs = crs or series.estimate_utm_crs()
    request = region_request(geometry, region_id=region_id, month=month, method=cfg.method,
                             resolution_m=resolution_m, extras=extras, crs=use_crs, manifests=here)
    archived = None
    try:
        archived = archived_region(client, cfg.output_root, request)
    except Exception as exc:
        log(f"Aviso: consulta del mosaico regional GCS falló ({type(exc).__name__}); se intentará preparar o reutilizar la copia local.")

    def finish(metadata, *, reused, reuse_source=None, storage=None):
        result = dict(path=str(folder / "fire_quality_mosaic.tif"),
                      metadata=str(folder / "fire_quality_mosaic.json"), valid_pixels=metadata["valid_pixels"],
                      shape=tuple(metadata["shape"]), seconds=0.0 if reused else metadata["seconds"],
                      reused=reused, reuse_source=reuse_source, tiles=sorted(here), missing=missing)
        if storage is not None:
            result.update(gcs_status=storage["gcs_status"], gcs_manifest=storage["gcs_manifest"])
        else:
            try:
                result.update(save_region(client, settings, request, folder, log=log))
            except Exception as exc:
                result.update(gcs_status="failed", gcs_error=type(exc).__name__)
                log(f"Aviso: no se pudo guardar el mosaico regional en GCS ({type(exc).__name__}); "
                    "el mosaico local se conserva.")
        return result

    if reuse:
        metadata = local_matches(folder, request)
        if metadata:
            log("El mosaico de la región ya está preparado con estos parámetros.")
            return finish(metadata, reused=True, reuse_source="local", storage=archived)
        if archived is not None:
            try:
                metadata = restore_region(client, archived, folder, attempts=settings.gcs.attempts, log=log)
            except Exception as exc:
                log(f"Aviso: no se pudo restaurar el mosaico regional ({type(exc).__name__}); se preparará de nuevo.")
            else:
                return finish(metadata, reused=True, reuse_source="gcs", storage=archived)

    chunk_dir = Path(cfg.work_dir) / "region_chunks" / month
    chunks = fetch_chunks(client, cfg.output_root, here, chunk_dir, workers=cfg.download_workers)
    try:
        result = build_region_composite(
            chunks, series.to_crs(use_crs).iloc[0], use_crs, out_dir=folder, month=month,
            region_id=int(region_id) if str(region_id).isdigit() else region_id, resolution_m=resolution_m,
            extras=extras, workers=cfg.workers or min(64, os.cpu_count() or 1), tiles=sorted(here), log=log)
    finally:
        if not keep_chunks:
            shutil.rmtree(chunk_dir, ignore_errors=True)
    metadata_path = Path(result["metadata"])
    metadata = json.loads(metadata_path.read_text())
    metadata["regional_request"] = request
    partial = metadata_path.with_suffix(".partial.json")
    partial.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    partial.replace(metadata_path)
    return finish(metadata, reused=False)
