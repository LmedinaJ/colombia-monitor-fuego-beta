"""Usa el canvas de entrenamiento con Folium ya existente con un mosaico mensual local, sin configurar GEE."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def canvas_core():
    """El ZIP incluye el módulo del canvas; el desarrollo usa el archivo del paquete."""
    bundled = Path(__file__).resolve().parents[1] / "_canvas_core.py"
    original = Path(__file__).resolve().parents[4] / "src/core/Sentinel2_pipeline_test.py"
    source = bundled if bundled.is_file() else original
    if not source.is_file():
        raise FileNotFoundError("Falta el canvas en el paquete; extraiga la versión completa de s2_gcs_pipeline.zip.")
    name = "s2gcs._canvas_core"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def local_workflow(regions, root, *, id_field="id_monitor", name_field="nombre", drive_root=None):
    """Reutiliza las muestras, el catálogo de modelos y el clasificador del notebook sobre un mosaico entregado explícitamente."""
    core = canvas_core()

    class LocalWorkflow(core.NotebookWorkflow):
        def _training_composite(self, parameters, *, source="earth-search", mosaic_path=None):
            if mosaic_path is None:
                raise ValueError("Prepare el mosaico antes de abrir el mapa.")
            path = Path(mosaic_path)
            metadata_path = path.with_suffix(".json")
            if not path.is_file() or not metadata_path.is_file():
                raise FileNotFoundError("El mosaico necesita su GeoTIFF y JSON de metadatos.")
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("status") != "complete":
                raise ValueError("El mosaico todavía no está completo.")
            if str(metadata.get("region_id")) != str(parameters["region_id"]):
                raise ValueError("El mosaico corresponde a otra región.")
            # Los mosaicos mensuales usan un fin exclusivo; PipelineConfig usa un fin inclusivo.
            last = (date.fromisoformat(parameters["end_date"]) - timedelta(days=1)).isoformat()
            if (metadata.get("start_date") != parameters["start_date"] or
                    metadata.get("end_date") not in (parameters["end_date"], last)):
                raise ValueError("El mosaico corresponde a otro período.")
            params = {"vis": {"bands": ["swir1", "nir", "red"], "min": 0.03, "max": 0.4}, **parameters}
            config = core.PipelineConfig(
                shapefile=self.regions_path, regions_zip=self.regions_path,
                region_id=parameters["region_id"], region_id_field=id_field, region_name_field=name_field,
                start_date=parameters["start_date"], end_date=last,
                source=metadata.get("source", source), data_dir=self.results_dir,
                download_images=False, workflow_parameters=params,
            )
            return config, core.FireCompositeResult(path, metadata_path, metadata.get("valid_pixels", 0), 0)

    workflow = LocalWorkflow(root)
    workflow.regions_path = workflow.vectors_dir / "panel_regions.geojson"
    workflow.regions_path.write_text(regions.to_crs(4326).to_json(), encoding="utf-8")
    if drive_root is not None:
        workflow.use_drive(drive_root, mount=False)
    return workflow
