import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import support  # noqa: F401

try:
    import folium
    import numpy as np
    import pandas  # noqa: F401
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.geometry import box
    HAVE = True
except ImportError:
    HAVE = False

A = "rf_r01_scl013810_2025-02-06_18NWF_S2B_X.tif"
B = "rf_r01_scl013810_2025-02-13_18NWF_S2A_Y.tif"


def write_result(folder, name, patches):
    fire = np.zeros((100, 100), dtype="uint8")
    for r0, c0 in patches:
        fire[r0:r0 + 10, c0:c0 + 10] = 1
    fire[:, 90:] = 255                                       # franja enmascarada
    with rasterio.open(Path(folder) / name, "w", driver="GTiff", height=100, width=100, count=2, dtype="uint8",
                       crs="EPSG:32618", transform=from_origin(500000, 210000, 20, 20), nodata=255) as dst:
        dst.write(fire, 1)
        dst.write(fire, 2)


def region():
    to_ll = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    (west, south), (east, north) = to_ll.transform(500000, 208000), to_ll.transform(502000, 210000)
    return box(west, south, east, north)


@unittest.skipUnless(HAVE, "requiere folium, rasterio y pandas")
class FireMapTests(unittest.TestCase):
    def test_layers_hectares_and_first_detection(self):
        from s2gcs.fire_map import fire_layers
        with tempfile.TemporaryDirectory() as tmp:
            write_result(tmp, A, [(10, 10)])
            write_result(tmp, B, [(10, 10), (50, 50)])
            layers = fire_layers([Path(tmp) / B, Path(tmp) / A], region(), max_side=400)
        self.assertEqual([s["day"] for s in layers["scenes"]], ["2025-02-06", "2025-02-13"])
        self.assertEqual([s["fire_ha"] for s in layers["scenes"]], [4.0, 8.0])        # 100 px of 20 m
        first = layers["first"]
        days = sorted(set(np.unique(first)) - {0})
        self.assertEqual(len(days), 2)
        self.assertEqual(days[1] - days[0], 7)                    # el segundo parche aparece una semana después
        self.assertTrue(layers["anywhere"].any())
        self.assertLess(layers["anywhere"].mean(), 0.2)           # solo los parches, no todo el mapa
        self.assertLess(layers["scenes"][0]["mask"].sum(), layers["scenes"][1]["mask"].sum())

    def test_map_has_the_layers(self):
        from s2gcs.fire_map import fire_map
        with tempfile.TemporaryDirectory() as tmp:
            write_result(tmp, A, [(10, 10)])
            write_result(tmp, B, [(50, 50)])
            fmap, table = fire_map([Path(tmp) / A, Path(tmp) / B], region(), max_side=300)
        overlays = [c for c in fmap._children.values() if isinstance(c, folium.raster_layers.ImageOverlay)]
        self.assertEqual(len(overlays), 4)                       # cualquier fecha, primera fecha, dos escenas
        self.assertEqual(table["fire_ha"].tolist(), [4.0, 4.0])
        self.assertIn("Primera detección", fmap.get_root().render())

    def test_a_coarse_map_keeps_small_fires(self):
        from s2gcs.fire_map import fire_layers
        with tempfile.TemporaryDirectory() as tmp:
            write_result(tmp, A, [(10, 10)])
            layers = fire_layers([Path(tmp) / A], region(), max_side=20)      # 100 m por píxel del mapa, origen de 20 m
        self.assertTrue(layers["anywhere"].any())

    def test_map_without_fire_still_builds(self):
        from s2gcs.fire_map import fire_map
        with tempfile.TemporaryDirectory() as tmp:
            write_result(tmp, A, [])
            fmap, table = fire_map([Path(tmp) / A], region(), max_side=200)
        self.assertEqual(table["fire_ha"].tolist(), [0.0])
        self.assertIsNotNone(fmap)


class OverwriteTests(unittest.TestCase):
    def run_classify(self, client, work, overwrite, counter):
        from s2gcs import daily_classify

        def fake(base, calibration, region, bundle, out_path, **kwargs):
            counter[0] += 1
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(f"version {counter[0]}")
            return dict(region_pixels=10, valid=8, fire=2, seconds=0.0)

        scene = dict(tile="18NWF", day="2025-02-06", source="earth-search", level="L2A", product="S2B_P.SAFE")
        with patch.object(daily_classify, "classify_scene", fake), \
                patch.object(daily_classify.SceneArchive, "read_env", lambda self: nullcontext()), \
                patch.object(daily_classify.SceneArchive, "calibration", lambda self, s: {}):
            return daily_classify.classify_scenes(client, "gs://bucket/base", [scene], None, {}, work,
                                                  "gs://bucket/results/r01_2025-02", tag="r01",
                                                  overwrite=overwrite, log=lambda *a: None)

    @unittest.skipUnless(HAVE, "requiere pandas")
    def test_results_go_to_gcs_and_existing_ones_are_skipped_unless_overwrite(self):
        import support
        client, counter = support.FakeClient(), [0]
        stored = client.bucket("bucket").objects
        key = "results/r01_2025-02/rf_r01_2025-02-06_18NWF_S2B_P.tif"
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_classify(client, tmp, False, counter)
            self.assertEqual(stored[key].content, b"version 1")
            self.assertEqual(list(Path(tmp).glob("*.tif")), [])           # la copia local se borra
            second = self.run_classify(client, tmp, False, counter)
            kept = stored[key].content
            third = self.run_classify(client, tmp, True, counter)
            replaced = stored[key].content
        self.assertEqual((first["status"][0], second["status"][0], third["status"][0]), ("done", "exists", "overwritten"))
        self.assertEqual(counter[0], 2)                                    # la segunda corrida no clasificó de nuevo
        self.assertEqual((kept, replaced), (b"version 1", b"version 2"))

    @unittest.skipUnless(HAVE, "requiere pandas")
    def test_local_reading_downloads_the_scene_and_deletes_it_after(self):
        import support
        from s2gcs import daily_classify
        client, seen = support.FakeClient(), {}

        def fake(base, calibration, region, bundle, out_path, **kwargs):
            seen["base"] = base
            seen["files"] = sorted(p.name for p in Path(base).iterdir())
            Path(out_path).write_text("x")
            return dict(region_pixels=10, valid=8, fire=2, seconds=0.0)

        def download(self, scene, folder, **kwargs):
            folder = Path(folder)
            folder.mkdir(parents=True)
            (folder / "SCL.tif").write_text("x")
            return folder

        scene = dict(tile="18NWF", day="2025-02-06", source="earth-search", level="L2A", product="S2B_P.SAFE")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(daily_classify, "classify_scene", fake), \
                patch.object(daily_classify.SceneArchive, "download", download), \
                patch.object(daily_classify.SceneArchive, "calibration", lambda self, s: {}):
            result = daily_classify.classify_scenes(client, "gs://bucket/base", [scene], None, {}, tmp,
                                                    "gs://bucket/results", tag="r01", local=True, log=lambda *a: None)
            self.assertEqual(result["status"][0], "done")
            self.assertEqual(seen["files"], ["SCL.tif"])
            self.assertTrue(seen["base"].endswith("S2B_P.SAFE"))
            self.assertFalse(Path(seen["base"]).exists())                     # la escena descargada se borra

    @unittest.skipUnless(HAVE, "requiere pandas")
    def test_result_files_by_tag(self):
        from s2gcs.rf_export import result_files
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("rf_r01_scl013810_2025-02-06_18NWF_a.tif", "rf_r01_scl01810_2025-02-06_18NWF_a.tif", "x.tif"):
                (Path(tmp) / name).write_bytes(b"x")
            self.assertEqual(len(result_files(tmp)), 2)
            self.assertEqual(len(result_files(tmp, tag="r01_scl013810")), 1)


if __name__ == "__main__":
    unittest.main()
