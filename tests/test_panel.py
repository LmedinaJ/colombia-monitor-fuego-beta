import contextlib
import dataclasses
import io
import sys
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import support
from s2gcs import gcs
from s2gcs.config import load_settings, validate
from s2gcs.download import SceneFiles
from test_masks import HAS_RASTERIO, make_scene
from test_mosaic import source as _unused  # noqa: F401  (keeps helper imports together)

try:
    import geopandas as gpd
    from shapely.geometry import box
    HAS_GEO = True
except ImportError:
    HAS_GEO = False
HAS_WIDGETS = importlib.util.find_spec("ipywidgets") is not None
needs = unittest.skipUnless(HAS_RASTERIO and HAS_GEO, "requiere rasterio y geopandas")

FOOTPRINT = {"type": "Polygon", "coordinates": [[[-75.1, 5.3], [-74.9, 5.3], [-74.9, 5.5], [-75.1, 5.5], [-75.1, 5.3]]]}
FAR = {"type": "Polygon", "coordinates": [[[-70, 1], [-69, 1], [-69, 2], [-70, 2], [-70, 1]]]}
PRODUCTS = [("S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850.SAFE", "2026-01-05T15:41:35Z", FOOTPRINT),
            ("S2B_MSIL2A_20260110T153629_N0511_R068_T17NRG_20260110T205850.SAFE", "2026-01-10T15:41:35Z", FOOTPRINT),
            ("S2C_MSIL2A_20251220T145731_N0511_R039_T19NAA_20251220T174110.SAFE", "2025-12-20T15:02:22Z", FAR)]


class FakeWorkflow:
    regions_path = None

    def __init__(self):
        self.calls = []

    def training_canvas(self, parameters, **kwargs):
        self.calls.append((parameters, kwargs))
        shown = []
        self.shown = shown
        return SimpleNamespace(show=lambda: shown.append(True))


class PanelBase(unittest.TestCase):
    def setUp(self):
        from s2gcs.mosaic.batch import run_month
        self.dir = Path(tempfile.mkdtemp())
        self.client = support.FakeClient()
        settings = validate(load_settings(support.ROOT / "config" / "config.toml"))
        self.settings = dataclasses.replace(
            settings, gcs=dataclasses.replace(settings.gcs, root=support.GCS_ROOT, upload_workers=2, chunk_mib=1, attempts=2),
            mosaic=dataclasses.replace(settings.mosaic, output_root="gs://bucket/out/MONTHLY", work_dir=str(self.dir / "work"),
                                       window=512, workers=2))
        scene = make_scene(self.dir / "scene")
        files = SceneFiles(folder=self.dir / "scene", calibration=scene.calibration,
                           paths={band: (path, 1) for band, path in scene.files.items()})
        for product, stamp, footprint in PRODUCTS:
            gcs.upload_scene(self.client, support.GCS_ROOT, files, product_id=product, acquisition=stamp,
                             geometry=footprint, source="earth-search", workers=2, chunk_mib=1, attempts=2)
        self.regions = gpd.GeoDataFrame({"id_monitor": [7, 8], "nombre": ["Cerca", "Lejos"]},
                                        geometry=[box(-75.001, 5.418, -74.988, 5.431), box(-69.8, 1.2, -69.2, 1.8)], crs=4326)
        self.workflow = FakeWorkflow()
        self.run_month = lambda: run_month(self.client, self.settings, "2026-01", log=lambda *a: None)

    def model(self, **kwargs):
        from s2gcs.mosaic.panel import PanelModel
        options = dict(workflow=self.workflow, parameters={"project": "p", "region_id": 1, "bands": ["B11"]},
                       rf_parameters={"n_estimators": 5}, out_dir=self.dir / "regions")
        options.update(kwargs)
        model = PanelModel(self.settings, self.client, self.regions, **options)
        model.refresh(lambda *a: None)
        return model

@needs
class PanelModelTests(PanelBase):
    def test_available_data(self):
        model = self.model()
        self.assertEqual(model.catalog.years(), ["2026", "2025"])
        self.assertEqual(model.catalog.months(), ["2026-01", "2025-12"])
        self.assertEqual(model.catalog.months_of("2025"), ["2025-12"])
        self.assertEqual(model.catalog.archive_months()["2026-01"], (2, {"17NRG"}))
        self.assertEqual(model.catalog.composites, {})
        self.assertIn("2 escenas en 1 teselas · 0 compuestas", model.catalog.label("2026-01"))
        self.assertEqual(model.region_options(), [("7 · Cerca", 7), ("8 · Lejos", 8)])

    def test_composites_show_up_after_they_are_built(self):
        self.run_month()
        model = self.model()
        self.assertEqual(model.catalog.composites, {"2026-01": {"17NRG"}})
        self.assertIn("1 compuestas", model.catalog.label("2026-01"))

    def test_status_before_and_after_preparing(self):
        model = self.model()
        status = model.status(7, "2026-01")
        self.assertEqual((status["tiles"], status["missing"], status["local"]), (["17NRG"], ["17NRG"], "none"))
        self.assertIn("faltan 17NRG", model.describe(status))
        self.assertEqual(model.status(8, "2026-01")["tiles"], [])
        self.assertIn("ninguna tesela", model.describe(model.status(8, "2026-01")))
        result = model.prepare(7, "2026-01", log=lambda *a: None)
        self.assertFalse(result["reused"])
        status = model.status(7, "2026-01")
        self.assertEqual((status["missing"], status["local"]), ([], "ready"))
        self.assertIn("mosaico local listo", model.describe(status))
        self.assertEqual(model.status(7, "2026-01", resolution_m=40)["local"], "stale")

    def test_the_footprints_are_read_once_per_month(self):
        model = self.model()
        reads = []
        real = self.client.bucket("bucket").get_blob
        self.client.bucket("bucket").get_blob = lambda name, **kw: (reads.append(name), real(name, **kw))[1]
        for _ in range(3):
            model.status(7, "2026-01")
        self.assertEqual(len(reads), 1)
        model.refresh(lambda *a: None)
        model.status(7, "2026-01")
        self.assertEqual(len(reads), 2)

    def test_monthly_tiles_work_without_the_acquisition_archive(self):
        self.run_month()
        objects = self.client.bucket("bucket").objects
        for name in list(objects):
            if name.startswith("base/path/"):
                del objects[name]
        model = self.model()
        self.assertEqual(model.catalog.scenes, [])
        self.assertEqual(model.catalog.months(), ["2026-01"])
        self.assertEqual(model.catalog.label("2026-01"), "2026-01 · 1 compuestas")
        self.assertEqual(model.status(7, "2026-01")["tiles"], ["17NRG"])
        result = model.prepare(7, "2026-01", log=lambda *_: None)
        self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(result["gcs_status"], "ok")
        self.assertFalse(any(name.startswith("base/path/") for name in objects))

    def test_unavailable_acquisition_inventory_does_not_block_monthly_tiles(self):
        self.run_month()
        with patch("s2gcs.mosaic.catalog.complete_scenes", side_effect=PermissionError("not available")):
            model = self.model()
        self.assertEqual(model.catalog.scenes, [])
        self.assertEqual(model.status(7, "2026-01")["tiles"], ["17NRG"])

    def test_prepare_reuses_the_file_and_rebuilds_when_settings_change(self):
        model = self.model()
        first = model.prepare(7, "2026-01", log=lambda *a: None)
        with patch("s2gcs.mosaic.prepare.fetch_chunks") as fetch, \
                patch("s2gcs.mosaic.prepare.build_region_composite") as build:
            again = model.prepare(7, "2026-01", log=lambda *a: None)
        fetch.assert_not_called()
        build.assert_not_called()
        self.assertTrue(again["reused"])
        self.assertEqual(again["path"], first["path"])
        other = model.prepare(7, "2026-01", resolution_m=40, log=lambda *a: None)
        self.assertFalse(other["reused"])
        self.assertEqual(json.loads(Path(other["metadata"]).read_text())["resolution_m"], 40)

    def test_prepare_without_composites_and_without_building(self):
        from s2gcs.mosaic.prepare import PrepareError
        model = self.model()
        with self.assertRaises(PrepareError):
            model.prepare(7, "2026-01", build_missing=False, log=lambda *a: None)
        with self.assertRaises(PrepareError):
            model.prepare(8, "2026-01", log=lambda *a: None)

    def test_canvas_gets_the_region_and_the_month(self):
        model = self.model()
        result = model.prepare(7, "2026-01", log=lambda *a: None)
        training = model.open_canvas(7, "2026-01", result["path"])
        parameters, kwargs = self.workflow.calls[0]
        self.assertEqual((parameters["region_id"], parameters["start_date"], parameters["end_date"]), (7, "2026-01-01", "2026-02-01"))
        self.assertEqual(parameters["project"], "p")
        self.assertEqual((kwargs["mosaic_path"], kwargs["source"], kwargs["rf_parameters"]),
                         (result["path"], "earth-search", {"n_estimators": 5}))
        self.assertTrue(callable(training.show))

    def test_standalone_canvas_uses_the_local_workflow(self):
        model = self.model(workflow=None)
        fake = FakeWorkflow()
        with patch("s2gcs.mosaic.canvas.local_workflow", return_value=fake) as create:
            model.open_canvas(7, "2026-01", "a.tif")
            model.open_canvas(7, "2026-01", "a.tif")
        self.assertEqual(create.call_count, 1)
        self.assertEqual(len(fake.calls), 2)


@needs
@unittest.skipUnless(HAS_WIDGETS, "ipywidgets no está instalado")
class PanelWidgetTests(PanelBase):
    def panel(self, **kwargs):
        from s2gcs.mosaic.panel import build_panel
        return build_panel(self.model(**kwargs))

    def text(self, panel):
        return "\n".join(panel.lines)

    def test_choices_follow_the_available_data(self):
        panel = self.panel()
        c = panel.controls
        self.assertEqual(list(c["year"].options), ["2026", "2025"])
        self.assertEqual(c["month"].value, "2026-01")
        c["year"].value = "2025"
        self.assertEqual([value for _, value in c["month"].options], ["2025-12"])
        self.assertIn("ninguna tesela", c["status"].value)
        self.assertTrue(c["open_map"].disabled)
        c["year"].value = "2026"
        c["region"].value = 7
        self.assertIn("faltan 17NRG", c["status"].value)
        self.assertFalse(c["open_map"].disabled)

    def test_one_button_prepares_opens_and_reuses(self):
        panel = self.panel()
        c = panel.controls
        self.assertNotIn("prepare", c)
        self.assertNotIn("canvas", c)
        self.assertNotIn("auto_open", c)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            c["open_map"].click()
        self.assertNotIn("ventanas", output.getvalue())
        self.assertNotIn("GCS:", output.getvalue())
        self.assertIn("mosaico local listo", c["status"].value)
        self.assertIn("Mapa listo", c["activity"].value)
        self.assertIn("Tiempo de preparación:", c["timing"].value)
        self.assertEqual(c["progress"].value, 100)
        self.assertEqual(len(self.workflow.calls), 1)
        self.assertTrue(self.workflow.shown)
        path = self.workflow.calls[0][1]["mosaic_path"]
        before = Path(path).stat().st_mtime_ns
        c["open_map"].click()
        self.assertEqual(len(self.workflow.calls), 2)
        self.assertEqual(Path(path).stat().st_mtime_ns, before)
        self.assertIn("Mosaico reutilizado", c["timing"].value)

    def test_changed_settings_prepare_the_current_selection(self):
        panel = self.panel()
        c = panel.controls
        c["open_map"].click()
        c["resolution"].value = 40
        c["extras"].value = ("blue",)
        c["crs"].value = "EPSG:32618"
        c["open_map"].click()
        metadata = json.loads(Path(self.workflow.calls[-1][1]["mosaic_path"]).with_suffix(".json").read_text())
        self.assertEqual(metadata["resolution_m"], 40)
        self.assertIn("blue", metadata["bands"])
        self.assertEqual(metadata["crs"], "EPSG:32618")

    def test_errors_are_visible_and_controls_recover(self):
        panel = self.panel()
        c = panel.controls
        with patch.object(panel.model, "prepare", side_effect=RuntimeError("test failure")):
            c["open_map"].click()
        self.assertIn("test failure", c["activity"].value)
        self.assertFalse(self.workflow.calls)
        self.assertFalse(c["open_map"].disabled)
        self.assertFalse(c["refresh"].disabled)
        self.assertFalse(c["region"].disabled)
        self.assertEqual(c["progress"].bar_style, "danger")
        self.assertIn("Tiempo de preparación:", c["timing"].value)

    def test_controls_are_disabled_while_preparing_and_warning_is_quiet(self):
        import warnings
        from rasterio.errors import NotGeoreferencedWarning
        panel = self.panel()
        c = panel.controls
        real = panel.model.prepare
        def prepare(*args, **kwargs):
            self.assertTrue(c["open_map"].disabled)
            self.assertTrue(c["region"].disabled)
            warnings.warn_explicit("Dataset has no geotransform", NotGeoreferencedWarning,
                                   filename="rasterio/features.py", lineno=381, module="rasterio.features")
            return real(*args, **kwargs)
        with patch.object(panel.model, "prepare", side_effect=prepare), warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            c["open_map"].click()
        self.assertFalse(any(isinstance(w.message, NotGeoreferencedWarning) for w in seen))
        self.assertTrue(self.workflow.shown)

    def test_refresh_picks_up_new_composites(self):
        panel = self.panel()
        c = panel.controls
        self.assertIn("0 compuestas", dict((v, l) for l, v in c["month"].options)["2026-01"])
        self.run_month()
        c["refresh"].click()
        self.assertIn("1 compuestas", dict((v, l) for l, v in c["month"].options)["2026-01"])

    def test_open_map_uses_completed_tiles_without_individual_scenes(self):
        self.run_month()
        objects = self.client.bucket("bucket").objects
        for name in list(objects):
            if name.startswith("base/path/"):
                del objects[name]
        panel = self.panel()
        c = panel.controls
        self.assertFalse(c["open_map"].disabled)
        self.assertEqual(c["month"].value, "2026-01")
        c["open_map"].click()
        self.assertIn("Mapa listo", c["activity"].value)
        self.assertTrue(self.workflow.shown)


@needs
class StandaloneCanvasTests(PanelBase):
    def test_real_canvas_renders_without_notebook_setup_and_classifies(self):
        import rasterio
        import sklearn.ensemble  # Se importa fuera del trabajo cronometrado en segundo plano en un entorno de prueba en frío.
        from rasterio.warp import transform
        model = self.model(workflow=None, parameters=None, rf_parameters={
            "n_estimators": 2, "min_samples_per_class": 2, "n_jobs": 1},
            drive_root=self.dir / "drive", gee_project="test-project",
            gee_folder="projects/test-project/assets/fire/classifications")
        result = model.prepare(7, "2026-01", log=lambda *_: None)
        callbacks = {}
        output = SimpleNamespace(register_callback=lambda name, callback: callbacks.update({name: callback}),
                                 enable_custom_widget_manager=lambda: None)
        with patch.dict(sys.modules, {"google.colab": SimpleNamespace(output=output)}):
            training = model.open_canvas(7, "2026-01", result["path"])
        self.assertTrue(training.in_colab)
        self.assertEqual(training.config.end_date, "2026-01-31")
        self.assertEqual(json.loads(Path(result["metadata"]).read_text())["end_date"], "2026-02-01")
        self.assertTrue(training.html_path.is_file())
        self.assertTrue(any(name.endswith(".tile") for name in callbacks))
        self.assertIn("L.Control.Draw", training.html_path.read_text())
        html = training.html_path.read_text()
        self.assertIn('type="color" class="rf-color-nonfire"', html)
        self.assertIn('type="color" class="rf-color-fire"', html)
        self.assertIn("Guardar resultado en Drive y GEE", html)
        bounds = self.regions.loc[self.regions.id_monitor == 7].total_bounds
        self.assertTrue(np.allclose(training.map.location, [(bounds[1]+bounds[3])/2, (bounds[0]+bounds[2])/2]))
        self.assertTrue(np.allclose(training.region_bounds, [[bounds[1],bounds[0]],[bounds[3],bounds[2]]]))
        if shutil.which("node"):
            checked = subprocess.run(["node", str(Path(__file__).with_name("region_view_check.js")),
                                      str(training.html_path)], capture_output=True, text=True, timeout=10)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            checked = subprocess.run(["node", str(Path(__file__).with_name("sample_colors_check.js")),
                                      str(training.html_path)], capture_output=True, text=True, timeout=10)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            checked = subprocess.run(["node", str(Path(__file__).with_name("publish_check.js")),
                                      str(training.html_path)], capture_output=True, text=True, timeout=10)
            self.assertEqual(checked.returncode, 0, checked.stderr)
        with rasterio.open(result["path"]) as src:
            pixels = np.argwhere(~src.read(1, masked=True).mask)[:20]
            xy = [src.xy(int(row), int(col)) for row, col in pixels]
            lon, lat = transform(src.crs, "EPSG:4326", [x for x,y in xy], [y for x,y in xy])
        features = [dict(type="Feature", geometry=dict(type="Point", coordinates=[x, y]),
                         properties=dict(class_id=int(i >= 10))) for i,(x,y) in enumerate(zip(lon,lat))]
        saved = training.save_samples(dict(type="FeatureCollection", features=features), 1)
        self.assertTrue((self.dir / "drive/samples" / saved["filename"]).is_file())
        answer = training.start_classification("", "new", 1, saved["filename"])
        self.assertEqual(answer["state"], "running")
        training.job_thread.join(30)
        self.assertFalse(training.job_thread.is_alive())
        self.assertEqual(training.job["state"], "done", training.job)
        self.assertTrue(training.classification.path.is_file())
        self.assertTrue(training.classification.model_path.is_file())
        self.assertTrue((self.dir / "drive/classification" / training.classification.path.name).is_file())
        self.assertTrue((self.dir / "drive/models" / training.classification.model_path.name).is_file())
        self.assertEqual(training.start_publish("unknown", {})["state"], "error")
        from test_result_storage import FakeEarthEngine
        ee = FakeEarthEngine()
        with patch.dict(sys.modules, {"ee": ee}):
            published = training.start_publish(training.job["result_id"], model.training.publish_options)
        self.assertEqual(published["state"], "running")
        training.publish_thread.join(10)
        self.assertFalse(training.publish_thread.is_alive())
        self.assertEqual(training.publish_status()["state"], "submitted")
        self.assertEqual(training.start_classification()["state"], "error")
        ee.complete()
        final = training.publish_status()
        self.assertEqual(final["state"], "done", final)
        self.assertTrue(Path(final["drive_files"]["path"]).is_file())
        self.assertTrue(Path(final["record_path"]).is_file())

    def test_mosaic_identity_and_dates_are_checked(self):
        model = self.model(workflow=None)
        result = model.prepare(7, "2026-01", log=lambda *_: None)
        from s2gcs.mosaic.canvas import local_workflow
        workflow = local_workflow(self.regions, self.dir / "training")
        for region, month in ((8, "2026-01"), (7, "2026-02")):
            with self.subTest(region=region, month=month), self.assertRaises(ValueError):
                workflow._training_composite(model.canvas_parameters(region, month), mosaic_path=result["path"])


class PreparationClockTests(unittest.TestCase):
    def test_elapsed_time_updates_and_thread_stops_on_error(self):
        from threading import Event, enumerate as threads
        from s2gcs.mosaic.panel import _preparation_clock
        changed = Event()
        class Widget:
            values = []

            @property
            def value(self):
                return self.values[-1]

            @value.setter
            def value(self, value):
                self.values.append(value)
                if len(self.values) > 1:
                    changed.set()

        widget = Widget()
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with _preparation_clock(widget):
                self.assertTrue(changed.wait(3), "Elapsed time did not update during preparation")
                raise RuntimeError("stop")
        self.assertGreaterEqual(len(widget.values), 3)
        self.assertIn("Tiempo de preparación:", widget.value)
        self.assertFalse(any(thread.name == "mosaic-preparation-clock" for thread in threads()))


class PanelStorageCliTests(unittest.TestCase):
    def test_default_destination_uses_existing_colombia_campaign(self):
        import panel as cli
        from s2gcs.mosaic.storage import DEFAULT_GEE_FOLDER
        self.assertEqual(DEFAULT_GEE_FOLDER,
                         "projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/"
                         "LIBRARY_CLASSIFICATIONS/REGIONAL")
        with patch("IPython.get_ipython", return_value=SimpleNamespace(user_ns={})), \
                patch.object(cli, "show_panel", return_value="panel") as show:
            cli.main(["--no-install"])
            self.assertEqual(show.call_args.kwargs["gee_folder"], DEFAULT_GEE_FOLDER)

    def test_notebook_storage_settings_and_cli_overrides(self):
        import panel as cli
        names = dict(DRIVE_ROOT="/drive/FuegoMonitor", GEE_PROJECT="gee-project",
                     GEE_ASSET_FOLDER="projects/gee-project/assets/fire")
        for flags, expected in (([], names), (["--drive-root", "/drive/other", "--gee-project", "other-project",
                                              "--gee-folder", "projects/other-project/assets/fire"],
                                             dict(DRIVE_ROOT="/drive/other", GEE_PROJECT="other-project",
                                                  GEE_ASSET_FOLDER="projects/other-project/assets/fire"))):
            with self.subTest(flags=flags), patch("IPython.get_ipython", return_value=SimpleNamespace(user_ns=names)), \
                    patch.object(cli, "show_panel", return_value="panel") as show:
                self.assertEqual(cli.main(["--no-install", *flags]), "panel")
                self.assertEqual(show.call_args.kwargs["drive_root"], expected["DRIVE_ROOT"])
                self.assertEqual(show.call_args.kwargs["gee_project"], expected["GEE_PROJECT"])
                self.assertEqual(show.call_args.kwargs["gee_folder"], expected["GEE_ASSET_FOLDER"])


if __name__ == "__main__":
    unittest.main()
