"""Cuadrícula de vista previa con el original y el enmascarado con SCL para las escenas descargadas."""
from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

SCL_EXCLUDE = (0, 1, 3, 8, 9, 10)
VIS_MIN, VIS_MAX = 0.05, 0.40
NEEDED = ("B11", "B08", "B04", "SCL")


def scl_clear_mask(scl):
    import numpy as np
    return ~np.isin(scl, SCL_EXCLUDE)


def load_inputs(row: dict, client=None) -> dict:
    """Archivos de bandas del registro local; si no, del manifiesto en GCS."""
    local = row.get("local_record_file")
    if local and Path(local).is_file():
        record = json.loads(Path(local).read_text())
        same_product = str(record.get("product_id", "")).removesuffix(".SAFE") == \
            str(row.get("source_product_id", record.get("product_id", ""))).removesuffix(".SAFE")
        if same_product and all(Path(record["bands"][band]["file"]).is_file() for band in NEEDED):
            return record
    if client is None or not row.get("gcs_manifest"):
        raise ValueError("No hay bandas locales ni manifiesto GCS para la vista SCL.")
    parts = urlsplit(row["gcs_manifest"])
    manifest = json.loads(client.bucket(parts.netloc).blob(parts.path.lstrip("/")).download_as_bytes(timeout=60))
    if manifest.get("status") != "complete":
        raise ValueError("La escena GCS no está completa.")
    generations = {entry["object"]: entry["generation"] for entry in manifest["files"]}
    return dict(
        calibration=manifest["calibration"], mask_band=manifest.get("data_mask_band"),
        bands={band: dict(bucket=parts.netloc, object=manifest["bands"][band]["object"],
                          channel=manifest["bands"][band]["channel"],
                          generation=generations[manifest["bands"][band]["object"]])
               for band in NEEDED})


def read_preview(record: dict, client, max_side: int):
    """RGB (B11, B08, B04), máscara válida y máscara conservada por SCL en una malla pequeña."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT

    with ExitStack() as stack, rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        def open_band(band):
            entry = record["bands"][band]
            if "file" in entry:
                return stack.enter_context(rasterio.open(entry["file"]))
            if client is None:
                raise ValueError("La vista remota requiere un cliente GCS autenticado.")
            blob = client.bucket(entry["bucket"]).blob(entry["object"], generation=int(entry["generation"]))

            def opener(path, mode="rb"):
                if str(path) != "band.tif" or mode not in ("r", "rb"):
                    raise FileNotFoundError("Sin archivos auxiliares.")
                return blob.open("rb", chunk_size=256 * 1024, timeout=60)
            return stack.enter_context(rasterio.open("band.tif", opener=opener))

        reference = open_band("B08")
        factor = min(1, max_side / max(reference.width, reference.height))
        width, height = max(1, round(reference.width * factor)), max(1, round(reference.height * factor))
        transform = from_bounds(*reference.bounds, width, height)
        valid = np.ones((height, width), dtype=bool)
        rgb = np.empty((height, width, 3), dtype="float32")
        scl = None
        for index, band in enumerate(NEEDED):
            src = reference if band == "B08" else open_band(band)
            vrt = stack.enter_context(WarpedVRT(
                src, crs=reference.crs, transform=transform, width=width, height=height,
                src_nodata=0 if band == "SCL" or record.get("mask_band") is None else src.nodata,
                nodata=float("nan"), dtype="float32",
                resampling=Resampling.nearest if band == "SCL" else Resampling.bilinear))
            values = vrt.read(record["bands"][band]["channel"], masked=True).filled(np.nan)
            valid &= np.isfinite(values)
            if band == "SCL":
                scl = values
                valid &= values != 0
            else:
                calibration = record["calibration"][band]
                rgb[:, :, index] = values * float(calibration["scale"]) + float(calibration["offset"])
    valid &= np.isfinite(rgb).all(axis=2)
    retained = valid & scl_clear_mask(scl)
    rgb = np.nan_to_num(np.clip((rgb - VIS_MIN) / (VIS_MAX - VIS_MIN), 0, 1), nan=0)
    return rgb, valid, retained


def plot_grid(rows: list, output: Path, *, client=None, show: bool = True, max_side: int = 1000, log=None):
    """Una fila por escena: original a la izquierda, enmascarado con SCL a la derecha."""
    import matplotlib.pyplot as plt
    import numpy as np

    eligible = [row for row in rows if row["status"] in ("ok", "already_in_gcs")]
    if not eligible:
        return None
    figure, axes = plt.subplots(len(eligible), 2, figsize=(13, 6 * len(eligible)), squeeze=False)
    try:
        for index, row in enumerate(eligible):
            product = row.get("source_product_id") or row.get("reference_product", "")
            for axis in axes[index]:
                axis.set_facecolor("#20252a")
                axis.set_xticks([])
                axis.set_yticks([])
            axes[index, 0].set_ylabel(f"{row.get('mgrs_tile') or ''} · {row.get('acquisition', '')[:10]}"
                                      f" · {product[:3]}\n{row['source']}")
            if index == 0:
                axes[index, 0].set_title("Original · B11 / B08 / B04")
                axes[index, 1].set_title("Máscara SCL aplicada · nubes, cirros y sombras excluidos")
            try:
                rgb, valid, retained = read_preview(load_inputs(row, client), client, max_side)
                for axis, alpha in zip(axes[index], (valid, retained)):
                    axis.imshow(np.dstack([rgb, alpha.astype(float)]), interpolation="nearest")
                row.update(scl_preview_status="ok", scl_preview_excluded_classes=json.dumps(SCL_EXCLUDE))
                if log:
                    log("scl_preview_completed", product_id=product, source=row["source"])
            except Exception as exc:
                row.update(scl_preview_status="failed", scl_preview_error=type(exc).__name__)
                for axis in axes[index]:
                    axis.text(.5, .5, "Vista no disponible; consulte el log", ha="center",
                              va="center", transform=axis.transAxes)
                if log:
                    log("scl_preview_failed", product_id=product, error_type=type(exc).__name__)
        figure.suptitle("Adquisiciones individuales · reflectancia 0.05–0.40 · gris = píxeles excluidos/sin datos")
        figure.tight_layout(rect=(0, 0, 1, .97))
        output = Path(output)
        figure.savefig(output, dpi=140, bbox_inches="tight")
        if show:
            plt.show()
    finally:
        plt.close(figure)
    return str(output)
