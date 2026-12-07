"""Panel para elegir una región y un mes entre los datos disponibles, preparar el mosaico y abrir el canvas de entrenamiento."""
from __future__ import annotations

import copy
import re
import warnings
import time
from contextlib import contextmanager
from threading import Event, Thread
from html import escape
from pathlib import Path

from ..months import month_range
from .bands import EXTRA_BANDS
from .catalog import Catalog, composite_months
from .prepare import PrepareError, prepare_region, region_dir, reusable
from .regions import pick_region
from .storage import DEFAULT_GEE_FOLDER

RESOLUTIONS = (10, 20, 30, 40, 60)


def _duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    return f"{minutes} min {seconds:02d} s"


@contextmanager
def _preparation_clock(widget):
    """Mantiene visible el tiempo transcurrido incluso mientras se descarga o comprime, sin registros en consola."""
    started = time.perf_counter()
    stopped = Event()

    def update():
        widget.value = "Tiempo de preparación: " + _duration(time.perf_counter() - started)

    def tick():
        while not stopped.wait(1):
            update()

    update()
    worker = Thread(target=tick, name="mosaic-preparation-clock", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()
        update()


class PanelModel:
    """El estado y las acciones del panel, sin widgets."""

    def __init__(self, settings, client, regions, *, workflow=None, parameters=None, rf_parameters=None,
                 source: str = "earth-search", out_dir="/content/mosaic_work/regions", id_field="id_monitor",
                 name_field="nombre", drive_root=None, gee_folder=DEFAULT_GEE_FOLDER, gee_project=None):
        self.settings, self.client, self.regions = settings, client, regions
        self.workflow, self.parameters, self.rf_parameters = workflow, parameters, rf_parameters
        self.source, self.out_dir = source, out_dir
        self.id_field, self.name_field = id_field, name_field
        self.catalog = Catalog(client, settings, source)
        self.training = None
        self.drive_root, self.gee_folder = drive_root, gee_folder
        self.gee_project = gee_project or settings.gcs.project

    def refresh(self, log=print):
        self.catalog.refresh(log)

    def region_options(self) -> list:
        frame = self.regions.sort_values(self.id_field)
        def plain(value):
            return value.item() if hasattr(value, "item") else value
        return [(f"{plain(row[self.id_field])} · {row[self.name_field]}", plain(row[self.id_field]))
                for _, row in frame.iterrows()]

    def region(self, region_id):
        return pick_region(self.regions, region_id, self.id_field, self.name_field)

    def status(self, region_id, month: str, resolution_m: float = 20, extras=(), crs=None) -> dict:
        """Lo que está listo para una región y un mes, para el texto del panel."""
        geometry, name, _ = self.region(region_id)
        out = dict(region=name, month=month, tiles=[], missing=[], local="none", error=None)
        try:
            out["tiles"] = self.catalog.tiles_for(geometry, month)
        except ValueError as exc:
            out["error"] = str(exc)
            return out
        built = self.catalog.composites.get(month, set())
        out["missing"] = sorted(set(out["tiles"]) - built)
        folder = region_dir(self.out_dir, region_id, month)
        ready = sorted(set(out["tiles"]) & built)
        if reusable(folder, region_id=region_id, resolution_m=resolution_m, extras=tuple(extras), crs=crs or None,
                    tiles=ready):
            out["local"] = "ready"
        elif (folder / "fire_quality_mosaic.tif").is_file():
            out["local"] = "stale"
        out["path"] = str(folder / "fire_quality_mosaic.tif")
        return out

    def describe(self, status: dict) -> str:
        if status["error"]:
            return status["error"]
        if not status["tiles"]:
            return f"{status['region']}: ninguna tesela disponible cubre la región en {status['month']}."
        built = len(status["tiles"]) - len(status["missing"])
        text = (f"{status['region']} · {len(status['tiles'])} teselas · compuestas {built}/{len(status['tiles'])}")
        if status["missing"]:
            text += f" (faltan {' '.join(status['missing'])})"
        text += {"ready": " · mosaico local listo", "stale": " · mosaico local desactualizado",
                 "none": " · mosaico local sin preparar"}[status["local"]]
        return text

    def prepare(self, region_id, month: str, *, resolution_m: float = 20, extras=(), crs=None,
                build_missing: bool = True, log=print) -> dict:
        geometry, name, _ = self.region(region_id)
        log(f"Región {region_id}: {name} · {month}")
        wanted = self.catalog.tiles_for(geometry, month)
        if not wanted:
            raise PrepareError("Ninguna tesela disponible cubre la región en ese mes.")
        # Los manifiestos de entrada se guardan en caché, así que la reutilización regional local/GCS no relee
        # repetidamente todas las entradas mensuales. Actualizar datos invalida sus versiones.
        published = self.catalog.tile_manifests(month)
        result = prepare_region(self.client, self.settings, geometry=geometry, region_id=region_id, month=month,
                                wanted=wanted, resolution_m=resolution_m, crs=crs or None, extras=tuple(extras),
                                build_missing=build_missing, out_dir=self.out_dir, published=published, log=log)
        if build_missing and set(wanted) - set(published):
            self.catalog._tile_manifests.pop(month, None)
        cfg = self.settings.mosaic
        self.catalog.composites = composite_months(self.client, cfg.output_root, cfg.method)
        return result

    def canvas_parameters(self, region_id, month: str) -> dict:
        start, end = month_range(month)
        params = copy.deepcopy(self.parameters or {})
        params.update(region_id=int(region_id) if str(region_id).isdigit() else region_id,
                      start_date=start, end_date=end)
        return params

    def open_canvas(self, region_id, month: str, path):
        if self.workflow is None:
            from .canvas import local_workflow
            self.workflow = local_workflow(self.regions, Path(self.out_dir) / "_training",
                                           id_field=self.id_field, name_field=self.name_field, drive_root=self.drive_root)
        elif self.drive_root and getattr(self.workflow, "archive_dir", None) != Path(self.drive_root):
            self.workflow.use_drive(self.drive_root, mount=False)
        publication = {}
        if self.drive_root:
            from .storage import ResultPublisher
            start, end = month_range(month)
            publisher = ResultPublisher(self.client, self.settings.mosaic.output_root, self.drive_root,
                                        region_id=region_id, start_date=start, end_date=end, source=self.source,
                                        chunk_mib=self.settings.gcs.chunk_mib)
            publication = dict(publish_handler=publisher, publish_options=dict(
                drive_root=str(self.drive_root), gee_folder=self.gee_folder, gee_project=self.gee_project))
        self.training = self.workflow.training_canvas(
            self.canvas_parameters(region_id, month), source=self.source, mosaic_path=str(path),
            rf_parameters=self.rf_parameters, **publication)
        return self.training


def build_panel(model: PanelModel):
    """Dos acciones: actualizar el catálogo, o preparar la selección actual y abrir su mapa."""
    import ipywidgets as w
    from IPython.display import clear_output
    from rasterio.errors import NotGeoreferencedWarning

    wide = w.Layout(width="520px")
    region = w.Dropdown(options=model.region_options(), description="Región", layout=wide)
    year = w.Dropdown(options=[], description="Año", layout=w.Layout(width="200px"))
    month = w.Dropdown(options=[], description="Mes", layout=wide)
    resolution = w.Dropdown(options=RESOLUTIONS, value=20, description="Resolución (m)", layout=w.Layout(width="260px"))
    extras = w.SelectMultiple(options=list(EXTRA_BANDS), value=[], rows=len(EXTRA_BANDS), description="Bandas extra",
                              layout=w.Layout(width="260px"))
    crs = w.Text(placeholder="vacío = UTM de la región", description="CRS", layout=wide)
    build_missing = w.Checkbox(value=True, description="Componer en GCS las teselas que falten", indent=False)
    refresh = w.Button(description="Actualizar datos", icon="refresh")
    open_map = w.Button(description="Preparar y abrir mapa", icon="map", button_style="success",
                        layout=w.Layout(width="230px"))
    status = w.HTML()
    activity = w.HTML()
    timing = w.HTML()
    progress = w.IntProgress(value=0, min=0, max=100, layout=w.Layout(display="none"))
    stage = w.Output()
    # Conserva los mensajes de diagnóstico para revisarlos sin imprimir cientos de líneas de ventanas.
    lines = []
    busy = False
    controls = (region, year, month, resolution, extras, crs, build_missing, refresh, open_map)

    def say(message):
        text = str(message)
        lines.append(text)
        windows = re.search(r"ventanas (\d+)/(\d+)", text)
        if windows:
            done, total = map(int, windows.groups())
            progress.value = int(100 * done / max(1, total))
            activity.value = f"Preparando mosaico… {progress.value}%"
        elif text.startswith(("Aviso:", "Error:")):
            activity.value = escape(text)
        elif text.startswith("Faltan "):
            activity.value = "Preparando las teselas mensuales que faltan…"
        elif text.startswith(("Compuestos usados", "Cuadrícula")):
            activity.value = "Preparando el mosaico de la región…"
        elif text.startswith("Restaurando mosaico regional"):
            activity.value = "Descargando el mosaico regional ya preparado desde GCS…"
        elif text.startswith("Guardando mosaico regional"):
            activity.value = "Guardando el mosaico regional en GCS…"

    def set_busy(value):
        nonlocal busy
        busy = value
        for control in controls:
            control.disabled = value
        if not value:
            open_map.disabled = not month.value or region.value is None

    def update_status(*_):
        if busy:
            return
        open_map.disabled = not month.value or region.value is None
        if open_map.disabled:
            status.value = "Elija región y mes."
            return
        try:
            info = model.status(region.value, month.value, resolution.value, tuple(extras.value), crs.value.strip() or None)
            status.value = escape(model.describe(info))
            open_map.disabled = bool(info["error"] or not info["tiles"])
        except Exception as exc:
            status.value = f"<span style='color:#b00'>{escape(str(exc))}</span>"
            open_map.disabled = True

    def choose(dropdown, options):
        before = dropdown.value
        values = [item[1] if isinstance(item, tuple) else item for item in options]
        dropdown.options = options
        if values:
            dropdown.value = before if before in values else values[0]

    def update_months(*_):
        choices = model.catalog.months_of(year.value) if year.value else []
        choose(month, [(model.catalog.label(m), m) for m in choices])
        update_status()

    def reload_catalog():
        choose(year, model.catalog.years())
        update_months()

    def on_refresh(_):
        if busy:
            return
        set_busy(True)
        activity.value = "Actualizando datos…"
        try:
            model.refresh(say)
            reload_catalog()
            activity.value = "Datos actualizados."
        except Exception as exc:
            activity.value = f"<span style='color:#b00'>{escape(str(exc))}</span>"
        finally:
            set_busy(False)
            update_status()

    def on_open(_):
        if busy or not month.value or region.value is None:
            return
        # Captura cada opción de preparación; nunca reabre una ruta vieja de una selección anterior.
        selected_region, selected_month = region.value, month.value
        options = dict(resolution_m=resolution.value, extras=tuple(extras.value), crs=crs.value.strip() or None,
                       build_missing=build_missing.value, log=say)
        set_busy(True)
        progress.value = 0
        progress.bar_style = "info"
        progress.layout.display = ""
        activity.value = "Preparando mosaico… Se reutiliza el archivo existente si coincide con la selección."
        stage.clear_output()
        try:
            with _preparation_clock(timing), warnings.catch_warnings():
                # La máscara de la región entrega una transformación explícita para rasterizar; se mantiene fuera del panel esta
                # advertencia ruidosa de máscara temporal, sin ocultar las advertencias del ráster de entrada.
                warnings.filterwarnings("ignore", category=NotGeoreferencedWarning, module=r"rasterio\.features")
                result = model.prepare(selected_region, selected_month, **options)
            if result.get("reuse_source") == "gcs":
                timing.value = timing.value.replace("Tiempo de preparación:", "Restaurado desde GCS · tiempo:")
            elif result.get("reused"):
                timing.value = timing.value.replace("Tiempo de preparación:", "Mosaico reutilizado · comprobación:")
            activity.value = "Mosaico listo. Abriendo mapa…"
            # Los constructores del canvas emiten diagnósticos opcionales; se capturan en memoria, no en la celda.
            import contextlib
            import io
            diagnostics = io.StringIO()
            try:
                with contextlib.redirect_stdout(diagnostics):
                    training = model.open_canvas(selected_region, selected_month, result["path"])
            finally:
                lines.extend(diagnostics.getvalue().splitlines())
            with stage:
                clear_output(wait=True)
                training.show()
            progress.value = 100
            progress.bar_style = "success"
            activity.value = "Mapa listo. Puede dibujar muestras y clasificar."
            if result.get("gcs_status") == "failed":
                activity.value += " El mosaico está solo en Colab: falló su guardado en GCS."
            elif result.get("gcs_status") == "ok":
                activity.value += " Mosaico guardado en GCS."
            if result.get("missing"):
                activity.value += " Faltan datos para: " + escape(" ".join(result["missing"]))
        except Exception as exc:
            progress.bar_style = "danger"
            activity.value = f"<span style='color:#b00'>No se pudo abrir el mapa: {escape(str(exc))}</span>"
            lines.append(f"{type(exc).__name__}: {exc}")
        finally:
            set_busy(False)
            update_status()

    year.observe(update_months, names="value")
    for control in (region, month, resolution, extras, crs):
        control.observe(update_status, names="value")
    refresh.on_click(on_refresh)
    open_map.on_click(on_open)
    reload_catalog()

    panel = w.VBox([w.HTML("<b>Mosaico mensual y clasificación de fuego</b>"), region, w.HBox([year, month]),
                    w.HBox([resolution, extras]), crs, build_missing, status,
                    w.HBox([refresh, open_map]), activity, timing, progress, stage])
    panel.model = model
    panel.lines = lines
    panel.controls = dict(region=region, year=year, month=month, resolution=resolution, extras=extras, crs=crs,
                          build_missing=build_missing, refresh=refresh, open_map=open_map,
                          status=status, activity=activity, timing=timing, progress=progress, stage=stage)
    return panel


def open_panel(settings, client, regions, **kwargs):
    """Construye el panel y lo muestra. kwargs van a PanelModel (workflow, parameters, rf_parameters, source, out_dir)."""
    from IPython.display import display
    model = PanelModel(settings, client, regions, **kwargs)
    print("Leyendo el archivo de GCS (puede tardar un momento)…", flush=True)
    model.refresh()
    panel = build_panel(model)
    display(panel)
    return panel
