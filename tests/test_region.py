import contextlib
import io
import json
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import support
import region_mosaic
from test_masks import HAS_RASTERIO, make_scene
from s2gcs.mosaic.bands import DEFAULT_BANDS, EXTRA_BANDS, out_bands
from test_mosaic import PublishTests, source

try:
    import geopandas as gpd
    from shapely.geometry import box
    HAS_GEO = True
except ImportError:
    HAS_GEO = False

needs = unittest.skipUnless(HAS_RASTERIO and HAS_GEO, "requiere rasterio y geopandas")
# una escena sintética cubre lon -75.0 a -74.99 y lat 5.41 a 5.43 aproximadamente
AREA = None


def area_polygon():
    return box(-75.001, 5.418, -74.988, 5.431)


def write_zip_shapefile(folder, frame, name="regiones"):
    shp_dir = Path(folder) / f"shp_{name}"
    shp_dir.mkdir(parents=True, exist_ok=True)
    frame.to_file(shp_dir / f"{name}.shp")
    archive = Path(folder) / f"{name}.zip"
    with ZipFile(archive, "w") as z:
        for part in shp_dir.iterdir():
            z.write(part, f"Regiones/{part.name}")
    return archive


@needs
class RegionVectorTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        regions = gpd.GeoDataFrame({"id_monitor": [1, 2], "nombre": ["Norte", "Sur"]},
                                   geometry=[box(-75.0, 5.40, -74.98, 5.44), box(-70, 1, -69, 2)], crs=4326)
        self.zip = write_zip_shapefile(self.dir, regions.to_crs(9377))
        index = gpd.GeoDataFrame({"Name": ["18NYG", "18NYH", "19NAA"]}, geometry=[
            box(-75.2, 5.3, -74.9, 5.5), box(-75.2, 5.5, -74.9, 5.9), box(-70.5, 0.5, -68, 2.5)], crs=4326)
        self.index = write_zip_shapefile(self.dir, index, "tiles")

    def test_regions_are_read_in_4326_and_picked_by_id(self):
        from s2gcs.mosaic.regions import pick_region, read_regions
        regions = read_regions(self.zip)
        self.assertEqual(str(regions.crs), "EPSG:4326")
        geometry, name, _ = pick_region(regions, "2")
        self.assertEqual(name, "Sur")
        self.assertAlmostEqual(geometry.area, 1.0, 2)
        with self.assertRaises(ValueError):
            pick_region(regions, 99)

    def test_regions_without_an_id_column_get_one(self):
        from s2gcs.mosaic.regions import read_regions
        frame = gpd.GeoDataFrame({"LEVEL_3": ["A", "B"]}, geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)], crs=4326)
        path = self.dir / "r.geojson"
        frame.to_file(path, driver="GeoJSON")
        regions = read_regions(path)
        self.assertEqual(regions["id_monitor"].tolist(), [1, 2])
        self.assertEqual(regions["nombre"].tolist(), ["A", "B"])

    def test_tiles_of_a_region(self):
        from s2gcs.mosaic.regions import pick_region, read_regions, tiles_for_region
        geometry, _, _ = pick_region(read_regions(self.zip), 1)
        self.assertEqual(tiles_for_region(geometry, self.index), ["18NYG"])
        geometry, _, _ = pick_region(read_regions(self.zip), 2)
        self.assertEqual(tiles_for_region(geometry, self.index), ["19NAA"])

    def test_vector_sources(self):
        from s2gcs.mosaic.regions import fetch_vector
        self.assertEqual(fetch_vector(str(self.zip), self.dir), self.zip)
        with self.assertRaises(FileNotFoundError):
            fetch_vector("not-a-file", self.dir)


@needs
class RegionCompositeTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def chunks(self, name, nir, swir2, scl=None, day="2026-01-10", tile="18NYG", bands=DEFAULT_BANDS):
        from s2gcs.mosaic.tile import compose_tile
        scene = source(self.dir / f"scene_{name}", f"{day}T15:00:00Z", nir=nir, swir2=swir2, scl=scl)
        compose_tile([scene], self.dir / f"chunks_{name}", tile=tile, month="2026-01", method="minnbr",
                     mask_classes=[8, 9], window=512, workers=1, bands=bands, log=lambda *a: None)

    def build(self, folders, **kwargs):
        from s2gcs.mosaic.region import build_region_composite, chunk_files
        chunks = {}
        for folder in folders:
            chunks.update(chunk_files(self.dir / folder))
        series = gpd.GeoSeries([area_polygon()], crs=4326)
        crs = series.estimate_utm_crs()
        options = dict(out_dir=self.dir / "out", month="2026-01", region_id=7, resolution_m=20, workers=2,
                       log=lambda *a: None)
        options.update(kwargs)
        return build_region_composite(chunks, series.to_crs(crs).iloc[0], crs, **options)

    def test_layout_values_and_metadata(self):
        import rasterio
        self.chunks("a", nir=4000, swir2=1000)
        result = self.build(["chunks_a"], extras=("blue",))
        with rasterio.open(result["path"]) as src:
            names = list(src.descriptions)
            self.assertEqual(names, ["red", "nir", "swir1", "swir2", "NDVI", "NBR", "nbr", "month", "time",
                                     "scene_index", "blue"])
            self.assertEqual((src.dtypes[0], src.crs.is_projected, abs(src.res[0])), ("float32", True, 20.0))
            data = src.read()
        valid = ~np.isnan(data[0])
        self.assertGreater(valid.mean(), 0.3)
        self.assertLess(valid.mean(), 1.0)                        # parte del área está fuera de la escena
        pick = lambda name: data[names.index(name)][valid]
        self.assertTrue(np.allclose(pick("red"), 0.15))
        self.assertTrue(np.allclose(pick("nir"), 0.4))
        self.assertTrue(np.allclose(pick("swir2"), 0.1))
        self.assertTrue(np.allclose(pick("NBR"), 0.6, atol=1e-5))
        self.assertTrue(np.allclose(pick("NDVI"), (0.4 - 0.15) / (0.4 + 0.15), atol=1e-5))
        self.assertTrue(np.allclose(pick("nbr"), np.trunc(-1000 * (0.6 + 1))))
        self.assertTrue(np.all(pick("month") == 1))
        self.assertTrue(np.all(pick("time") == (np.datetime64("2026-01-10") - np.datetime64("1970-01-01")).astype(int)))
        self.assertTrue(np.isnan(pick("scene_index")).all())
        meta = json.loads(Path(result["metadata"]).read_text())
        self.assertEqual((meta["status"], meta["region_id"], meta["start_date"], meta["end_date"], meta["source"]),
                         ("complete", 7, "2026-01-01", "2026-02-01", "earth-search"))
        self.assertEqual(meta["workflow_parameters"]["download_bands"], ["red", "nir", "swir16", "swir22", "blue"])
        self.assertEqual(meta["valid_pixels"], int(valid.sum()))

    def test_nothing_outside_the_region(self):
        import rasterio
        self.chunks("a", nir=4000, swir2=1000)
        from s2gcs.mosaic.region import build_region_composite, chunk_files
        small = gpd.GeoSeries([box(-74.9995, 5.415, -74.9985, 5.420)], crs=4326)
        crs = small.estimate_utm_crs()
        result = build_region_composite(chunk_files(self.dir / "chunks_a"), small.to_crs(crs).iloc[0], crs,
                                        out_dir=self.dir / "small", month="2026-01", region_id=1, log=lambda *a: None)
        with rasterio.open(result["path"]) as src:
            self.assertLessEqual(src.width * src.height, 20 * 20)
        self.assertGreater(result["valid_pixels"], 0)

    def test_the_most_burned_tile_wins_where_tiles_overlap(self):
        import rasterio
        self.chunks("a", nir=4000, swir2=1000, day="2026-01-04", tile="18NYG")
        self.chunks("b", nir=1000, swir2=3000, day="2026-01-20", tile="18NYH")
        for order in (["chunks_a", "chunks_b"], ["chunks_b", "chunks_a"]):
            result = self.build(order)
            with rasterio.open(result["path"]) as src:
                data = src.read()
            valid = ~np.isnan(data[0])
            self.assertTrue(np.allclose(data[1][valid], 0.1))    # nir del tile quemado
            self.assertTrue(np.all(data[8][valid] == (np.datetime64("2026-01-20") - np.datetime64("1970-01-01")).astype(int)))

    def test_pixels_of_one_observation_are_not_mixed(self):
        import rasterio
        scl = np.full((60, 60), 4, dtype="uint8")
        scl[:30] = 9                                                  # el norte es nube en el tile quemado
        self.chunks("a", nir=4000, swir2=1000, day="2026-01-04", tile="18NYG")
        self.chunks("b", nir=1000, swir2=3000, day="2026-01-20", tile="18NYH", scl=scl)
        result = self.build(["chunks_a", "chunks_b"])
        with rasterio.open(result["path"]) as src:
            data = src.read()
        valid = ~np.isnan(data[0])
        times = np.unique(data[8][valid])
        self.assertEqual(len(times), 2)
        for t in times:
            pixels = valid & (data[8] == t)
            self.assertEqual(len(np.unique(np.round(data[1][pixels], 4))), 1)   # un nir por observación

    def test_every_extra_band_can_be_added(self):
        import rasterio
        self.chunks("a", nir=4000, swir2=1000)
        result = self.build(["chunks_a"], extras=EXTRA_BANDS)
        with rasterio.open(result["path"]) as src:
            self.assertEqual(list(src.descriptions[-len(EXTRA_BANDS):]), list(EXTRA_BANDS))
            data = src.read()
        meta = json.loads(Path(result["metadata"]).read_text())
        self.assertEqual(meta["workflow_parameters"]["download_bands"][-1], "nir08")
        self.assertTrue(np.nanmax(data[-1]) > 0)

    def test_tiles_built_without_a_band_cannot_give_it(self):
        self.chunks("core", nir=4000, swir2=1000, bands=("blue", "green", "red", "nir", "swir1", "swir2"))
        self.assertTrue(self.build(["chunks_core"], extras=("blue",))["valid_pixels"] > 0)
        with self.assertRaisesRegex(ValueError, "mosaic.bands"):
            self.build(["chunks_core"], extras=("rededge1",))

    def test_errors(self):
        self.chunks("a", nir=4000, swir2=1000)
        with self.assertRaises(ValueError):
            self.build([], extras=())
        with self.assertRaises(ValueError):
            self.build(["chunks_a"], extras=("coastal",))
        from s2gcs.mosaic.region import build_region_composite, chunk_files
        far = gpd.GeoSeries([box(-70, 1, -69.99, 1.01)], crs=4326)
        crs = far.estimate_utm_crs()
        with self.assertRaises(ValueError):
            build_region_composite(chunk_files(self.dir / "chunks_a"), far.to_crs(crs).iloc[0], crs,
                                   out_dir=self.dir / "far", month="2026-01", region_id=1, log=lambda *a: None)
        self.assertFalse(list((self.dir / "far").glob("*.work.tif")))


@needs
class RegionFromGcsTests(unittest.TestCase):
    run_month = PublishTests.run_month
    chunk_objects = PublishTests.chunk_objects
    PRODUCT_B = PublishTests.PRODUCT_B

    def setUp(self):
        PublishTests.setUp(self)
        self.run_month()
        frame = gpd.GeoDataFrame({"id_monitor": [7], "nombre": ["Prueba"]}, geometry=[area_polygon()], crs=4326)
        self.regions = self.dir / "regions.geojson"
        frame.to_file(self.regions, driver="GeoJSON")
        index = gpd.GeoDataFrame({"Name": ["17NRG", "17NRH"]}, geometry=[box(-75.1, 5.3, -74.9, 5.5),
                                                                          box(-75.1, 5.5, -74.9, 5.9)], crs=4326)
        self.index = self.dir / "tiles.geojson"
        index.to_file(self.index, driver="GeoJSON")

    def test_published_tiles_and_chunks(self):
        from s2gcs.mosaic.fetch import fetch_chunks, published_tiles, tile_box
        found = published_tiles(self.client, "gs://bucket/out/MONTHLY", "minnbr", "2026-01")
        self.assertEqual(list(found), ["17NRG"])
        self.assertTrue(tile_box(found["17NRG"]).intersects(area_polygon()))
        self.assertEqual(published_tiles(self.client, "gs://bucket/out/MONTHLY", "minnbr", "2026-02"), {})
        chunks = fetch_chunks(self.client, "gs://bucket/out/MONTHLY", found, self.dir / "dl", workers=2)
        self.assertEqual(list(chunks), ["17141807"])
        self.assertEqual(sorted(chunks["17141807"]), sorted(out_bands(DEFAULT_BANDS)))
        self.assertTrue(all(path.exists() for path in chunks["17141807"].values()))

    def prepare_cached(self, **changes):
        from s2gcs.mosaic.prepare import prepare_region
        options = dict(geometry=area_polygon(), region_id=7, month="2026-01", wanted=["17NRG"],
                       out_dir=self.dir / "cached_regions", log=lambda *_: None)
        options.update(changes)
        return prepare_region(self.client, self.settings, **options)

    def test_regional_mosaic_is_archived_and_restored_without_tile_processing(self):
        first = self.prepare_cached()
        self.assertEqual(first["gcs_status"], "ok")
        self.assertIn("/MINNBR/2026_01/REGIONS/region_7/20m/", first["gcs_manifest"])
        original = Path(first["path"]).read_bytes()
        bucket = self.client.bucket("bucket")
        prefix = first["gcs_manifest"].removeprefix("gs://bucket/").rsplit("/", 1)[0]
        objects = {name: blob for name, blob in bucket.objects.items() if name.startswith(prefix + "/")}
        self.assertEqual(len(objects), 3)
        manifest = json.loads(objects[prefix + "/manifest.json"].content)
        self.assertEqual(manifest["product_type"], "regional_mosaic")
        self.assertEqual(objects[prefix + "/manifest.json"].metadata["sha256"],
                         hashlib.sha256(objects[prefix + "/manifest.json"].content).hexdigest())
        shutil.rmtree(Path(first["path"]).parent)
        with patch("s2gcs.mosaic.prepare.fetch_chunks") as fetch, \
                patch("s2gcs.mosaic.prepare.build_region_composite") as build:
            restored = self.prepare_cached()
        fetch.assert_not_called()
        build.assert_not_called()
        self.assertEqual(restored["reuse_source"], "gcs")
        self.assertEqual(Path(restored["path"]).read_bytes(), original)
        self.assertEqual(restored["gcs_manifest"], first["gcs_manifest"])

    def test_failed_regional_upload_keeps_local_and_retries_without_rebuilding(self):
        bucket = self.client.bucket("bucket")
        def fail_manifest(name, phase):
            if "/REGIONS/" in name and name.endswith("/manifest.json") and phase == "before":
                raise RuntimeError("upload failed")
        bucket.hooks.append(fail_manifest)
        first = self.prepare_cached()
        self.assertEqual(first["gcs_status"], "failed")
        self.assertTrue(Path(first["path"]).is_file())
        self.assertFalse(any("/REGIONS/" in name and name.endswith("/manifest.json") for name in bucket.objects))
        bucket.hooks.clear()
        with patch("s2gcs.mosaic.prepare.fetch_chunks") as fetch, \
                patch("s2gcs.mosaic.prepare.build_region_composite") as build:
            again = self.prepare_cached()
        fetch.assert_not_called()
        build.assert_not_called()
        self.assertEqual(again["reuse_source"], "local")
        self.assertEqual(again["gcs_status"], "ok")

    def test_regional_version_changes_with_settings_geometry_or_inputs(self):
        from s2gcs.mosaic.fetch import published_tiles
        from s2gcs.mosaic.regional_archive import region_request, request_key
        manifests = published_tiles(self.client, self.settings.mosaic.output_root, "minnbr", "2026-01")
        options = dict(region_id=7, month="2026-01", method="minnbr", resolution_m=20,
                       extras=(), crs="EPSG:32618", manifests=manifests)
        original = request_key(region_request(area_polygon(), **options))
        changed = json.loads(json.dumps(manifests))
        changed["17NRG"]["created_utc"] = "different input version"
        for change in (dict(resolution_m=40), dict(extras=("blue",)), dict(crs="EPSG:9377"), dict(manifests=changed)):
            with self.subTest(change=list(change)):
                self.assertNotEqual(request_key(region_request(area_polygon(), **{**options, **change})), original)
        self.assertNotEqual(request_key(region_request(area_polygon().buffer(0.0001), **options)), original)
        self.assertEqual(request_key(region_request(area_polygon().reverse(), **options)), original)

    def test_changed_tile_manifest_creates_new_regional_archive(self):
        first = self.prepare_cached()
        bucket = self.client.bucket("bucket")
        name = "out/MONTHLY/MINNBR/2026_01/_month_tiles/manifest_17NRG.json"
        manifest = json.loads(bucket.objects[name].content)
        manifest["created_utc"] = "new tile version"
        content = json.dumps(manifest).encode()
        blob = bucket.blob(name)
        blob.metadata = {"sha256": hashlib.sha256(content).hexdigest()}
        blob.upload_from_string(content)
        second = self.prepare_cached()
        self.assertFalse(second["reused"])
        self.assertNotEqual(first["gcs_manifest"], second["gcs_manifest"])
        for result in (first, second):
            self.assertIn(result["gcs_manifest"].removeprefix("gs://bucket/"), bucket.objects)

    def test_corrupted_regional_archive_is_not_restored(self):
        first = self.prepare_cached()
        bucket = self.client.bucket("bucket")
        prefix = first["gcs_manifest"].removeprefix("gs://bucket/").rsplit("/", 1)[0]
        bucket.objects[prefix + "/fire_quality_mosaic.tif"].metadata = {"sha256": "damaged"}
        shutil.rmtree(Path(first["path"]).parent)
        second = self.prepare_cached()
        self.assertFalse(second["reused"])
        self.assertEqual(second["gcs_status"], "failed")
        self.assertTrue(Path(second["path"]).is_file())
        self.assertEqual(bucket.objects[prefix + "/fire_quality_mosaic.tif"].metadata["sha256"], "damaged")

    def test_command_line_end_to_end(self):
        import rasterio
        flags = ["--month", "2026-01", "--region-id", "7", "--regions", str(self.regions), "--tiles-index", str(self.index),
                 "--out-dir", str(self.dir / "regions"), "--work-dir", str(self.dir / "w"),
                 "--output-root", "gs://bucket/out/MONTHLY", "--no-install", "--workers", "2"]
        with patch("s2gcs.gcs.authenticate", return_value=self.client), contextlib.redirect_stdout(io.StringIO()) as out:
            result = region_mosaic.main(flags)
        path = Path(self.dir / "regions" / "region_7" / "fire_composite_2026-01-01_2026-02-01" / "fire_quality_mosaic.tif")
        self.assertEqual(Path(result["path"]), path)
        self.assertIn(f'MOSAIC_PATH = "{path}"', out.getvalue())
        with rasterio.open(path) as src:
            self.assertEqual(src.descriptions[:4], ("red", "nir", "swir1", "swir2"))
        self.assertFalse((self.dir / "w" / "region_chunks" / "2026-01").exists())

    def test_tiles_come_from_the_archive_when_scenes_keep_their_footprint(self):
        from s2gcs.mosaic.regions import tiles_from_archive
        near = {"type": "Polygon", "coordinates": [[[-75.1, 5.3], [-74.9, 5.3], [-74.9, 5.5], [-75.1, 5.5], [-75.1, 5.3]]]}
        far = {"type": "Polygon", "coordinates": [[[-70, 1], [-69, 1], [-69, 2], [-70, 2], [-70, 1]]]}
        scene = make_scene(self.dir / "fp")
        from s2gcs import gcs
        from s2gcs.download import SceneFiles
        files = SceneFiles(folder=self.dir / "fp", calibration=scene.calibration,
                           paths={band: (path, 1) for band, path in scene.files.items()})
        for product, stamp, footprint in (
                ("S2B_MSIL2A_20260105T153629_N0511_R068_T18NYG_20260105T205850.SAFE", "2026-01-05T15:41:35Z", near),
                ("S2B_MSIL2A_20260106T153629_N0511_R068_T18NYH_20260106T205850.SAFE", "2026-01-06T15:41:35Z", near),
                ("S2B_MSIL2A_20260107T153629_N0511_R068_T19NAA_20260107T205850.SAFE", "2026-01-07T15:41:35Z", far)):
            gcs.upload_scene(self.client, support.GCS_ROOT, files, product_id=product, acquisition=stamp,
                             geometry=footprint, source="earth-search", workers=2, chunk_mib=1, attempts=2)
        from s2gcs.mosaic.regions import pick_region, read_regions
        geometry, _, _ = pick_region(read_regions(self.regions), 7)
        tiles = tiles_from_archive(self.client, support.GCS_ROOT, geometry, start_day="2026-01-01", end_day="2026-02-01")
        self.assertEqual(tiles, ["18NYG", "18NYH"])

    def test_monthly_tiles_provide_footprints_without_scene_geometry_or_index(self):
        flags = ["--month", "2026-01", "--region-id", "7", "--regions", str(self.regions),
                 "--out-dir", str(self.dir / "regions"), "--work-dir", str(self.dir / "w"),
                 "--output-root", "gs://bucket/out/MONTHLY", "--gcs-root", support.GCS_ROOT, "--no-install"]
        with patch("s2gcs.gcs.authenticate", return_value=self.client), contextlib.redirect_stdout(io.StringIO()):
            result = region_mosaic.main(flags)
        self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(result["tiles"], ["17NRG"])
        self.assertEqual(result["gcs_status"], "ok")

    def test_the_regions_default_to_the_config(self):
        from s2gcs.config import load_settings
        self.assertRegex(load_settings(support.ROOT / "config" / "config.toml").mosaic.regions, r"^[-\w]{25,}$")

    def test_a_month_without_composites_stops(self):
        flags = ["--month", "2026-02", "--region-id", "7", "--regions", str(self.regions),
                 "--out-dir", str(self.dir / "regions"), "--work-dir", str(self.dir / "w"),
                 "--output-root", "gs://bucket/out/MONTHLY", "--no-install"]
        with patch("s2gcs.gcs.authenticate", return_value=self.client), contextlib.redirect_stderr(io.StringIO()):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    region_mosaic.main(flags)

    def test_missing_tiles_are_composed_on_request(self):
        index = gpd.GeoDataFrame({"Name": ["17NRG"]}, geometry=[box(-75.1, 5.3, -74.9, 5.5)], crs=4326)
        index.to_file(self.index, driver="GeoJSON")
        objects = self.client.bucket("bucket").objects
        for name in [n for n in objects if "/MINNBR/" in n]:
            del objects[name]                                          # aún no hay nada publicado
        flags = ["--month", "2026-01", "--region-id", "7", "--regions", str(self.regions), "--tiles-index", str(self.index),
                 "--out-dir", str(self.dir / "regions"), "--work-dir", str(self.dir / "w"),
                 "--output-root", "gs://bucket/out/MONTHLY", "--gcs-root", support.GCS_ROOT, "--no-install", "--workers", "2",
                 "--build-missing"]
        with patch("s2gcs.gcs.authenticate", return_value=self.client), contextlib.redirect_stdout(io.StringIO()) as out:
            result = region_mosaic.main(flags)
        self.assertIn("se componen ahora", out.getvalue())
        self.assertGreater(result["valid_pixels"], 0)
        self.assertEqual(len(self.chunk_objects()), 12)


if __name__ == "__main__":
    unittest.main()
