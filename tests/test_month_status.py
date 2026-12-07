import unittest
from unittest import mock

from s2gcs import region_scenes as rs


def scene(tile, complete=True):
    return dict(tile=tile, day="2025-02-01", source="s", level="l", product="p", complete=complete)


class MonthStatusTests(unittest.TestCase):
    def status(self, scenes, footprints, hit, expected=frozenset()):
        """expected: tiles de la capa de la malla que tocan la región; vacío = la capa no está disponible."""
        with mock.patch.object(rs, "month_scenes", return_value=scenes), \
             mock.patch.object(rs, "tile_footprints", return_value=footprints), \
             mock.patch.object(rs, "region_tiles", return_value=set(expected)), \
             mock.patch.object(rs, "overlapping_tiles", return_value=hit):
            return rs.month_status(None, "gs://b/root", object(), "2025-02")

    def test_nothing_in_gcs_gives_the_download_dates(self):
        result = self.status([], {}, set())
        self.assertEqual(result["scenes"], [])
        self.assertIn("--start-date 2025-02-01 --end-date 2025-03-01", result["message"])

    def test_tiles_of_the_month_that_do_not_touch_the_region(self):
        result = self.status([scene("18NVG")], {"18NVG": object()}, set())
        self.assertEqual(result["scenes"], [])
        self.assertIn("ninguno toca la región", result["message"])

    def test_incomplete_scenes_are_reported_and_not_used(self):
        result = self.status([scene("18NVG", False)], {"18NVG": object()}, {"18NVG"})
        self.assertEqual(result["scenes"], [])
        self.assertIn("incompletas", result["message"])

    def test_complete_scenes_are_returned(self):
        result = self.status([scene("18NVG"), scene("18NVG", False)], {"18NVG": object()}, {"18NVG"})
        self.assertEqual(len(result["scenes"]), 1)
        self.assertEqual(result["counts"], dict(all=2, touching=2, incomplete=1))
        self.assertIn("1 más están incompletas", result["message"])

    def test_the_grid_tells_which_tiles_of_the_region_have_no_scenes(self):
        result = self.status([scene("18NVG")], {"18NVG": object()}, set(), expected={"18NVG", "18NWG"})
        self.assertEqual(len(result["scenes"]), 1)
        self.assertEqual(result["missing"], ["18NWG"])
        self.assertIn("Sin escenas completas en los tiles 18NWG", result["message"])

    def test_the_layer_given_is_the_one_used(self):
        with mock.patch.object(rs, "month_scenes", return_value=[]), \
             mock.patch.object(rs, "region_tiles", return_value={"X"}) as tiles:
            rs.month_status(None, "gs://b/root", "region", "2025-02", layer={"X": object()})
        self.assertEqual(tiles.call_args.args[1].keys(), {"X"})

    def test_with_the_grid_tiles_without_manifest_still_count(self):
        result = self.status([scene("18NVG")], {}, set(), expected={"18NVG"})     # sin leer huellas, la malla lo sabe
        self.assertEqual(len(result["scenes"]), 1)
        self.assertEqual(result["missing"], [])


class DownloadPlanTests(unittest.TestCase):
    def plan(self, **status):
        return rs.download_plan(None, "gs://b/root", object(), "2025-12", status, tiles=status.pop("tiles", None))

    def test_downloads_the_missing_tiles_first(self):
        plan = self.plan(missing=["18NWG"], expected={"18NVG", "18NWG"}, hit={"18NVG", "18NWG"})
        self.assertEqual(plan["tiles"], ["18NWG"])
        self.assertIn("--start-date 2025-12-01 --end-date 2026-01-01 --tiles 18NWG", plan["args"])

    def test_if_none_is_missing_it_takes_all_the_tiles_of_the_region(self):
        self.assertEqual(self.plan(missing=[], expected={"18NVG", "18NWG"})["tiles"], ["18NVG", "18NWG"])

    def test_without_tiles_it_says_so_and_has_no_command(self):
        plan = self.plan()
        self.assertEqual((plan["tiles"], plan["args"]), ([], ""))

    def test_explicit_tiles_win(self):
        plan = rs.download_plan(None, "gs://b/root", object(), "2025-12", dict(missing=["A"]), tiles=["Z"])
        self.assertEqual(plan["tiles"], ["Z"])


class CatalogueGapTests(unittest.TestCase):
    @staticmethod
    def found(*items):
        from types import SimpleNamespace
        return lambda source, start, end, tiles: [
            SimpleNamespace(tile=tile, acquisition=f"{day}T15:07:09Z", key=f"{sat}_MSIL2A_{day.replace('-', '')}")
            for tile, day, sat in items]

    def gap(self, stored, *items):
        with mock.patch.object(rs, "month_scenes", return_value=stored):
            return rs.catalogue_gap(None, "gs://b/root", "2025-04", ["18NVG", "18NWG"], search=self.found(*items))

    @staticmethod
    def stored(tile, day, sat, complete=True):
        return dict(tile=tile, day=day, source="s", level="l", product=f"{sat}_MSIL2A_x", complete=complete)

    def test_counts_what_is_missing_and_where(self):
        result = self.gap(
            [self.stored("18NVG", "2025-04-01", "S2A"), self.stored("18NVG", "2025-04-06", "S2B", False)],
            ("18NVG", "2025-04-01", "S2A"), ("18NVG", "2025-04-06", "S2B"), ("18NVG", "2025-04-11", "S2A"),
            ("18NWG", "2025-04-01", "S2A"))
        self.assertEqual((result["catalogue"], result["in_gcs"], result["missing"]), (4, 1, 3))
        self.assertEqual((result["absent"], result["incomplete"]), (2, 1))
        self.assertEqual(result["tiles_missing"], ["18NVG", "18NWG"])
        self.assertIn("faltan: 3 (2 sin descargar, 1 incompletas)", result["text"])
        self.assertIn("18NVG: faltan 2 de 3", result["text"])

    def test_nothing_missing(self):
        result = self.gap([self.stored("18NVG", "2025-04-01", "S2A")], ("18NVG", "2025-04-01", "S2A"))
        self.assertEqual((result["missing"], result["tiles_missing"]), (0, []))

    def test_the_satellite_and_the_day_must_match(self):
        result = self.gap([self.stored("18NVG", "2025-04-01", "S2A")], ("18NVG", "2025-04-01", "S2B"))
        self.assertEqual(result["missing"], 1)

    def test_a_catalogue_without_scenes_says_so(self):
        result = self.gap([])
        self.assertEqual(result["missing"], 0)
        self.assertIn("no tiene escenas", result["text"])


class TileLayerTests(unittest.TestCase):
    def test_the_packaged_grid_has_the_167_tiles_of_colombia(self):
        layer = rs.tile_layer()
        names = set(rs.Path(rs.__file__).resolve().parent.parent.joinpath("config", "colombia_tiles.txt").read_text().split())
        self.assertEqual(set(layer), names)
        self.assertEqual(len(layer), 167)

    def test_region_tiles_are_the_ones_that_share_area(self):
        from shapely.geometry import box
        layer = {"A": box(0, 0, 1, 1), "B": box(1, 0, 2, 1), "C": box(5, 5, 6, 6)}
        self.assertEqual(rs.region_tiles(box(0.5, 0.2, 1.5, 0.8), layer), {"A", "B"})


class TargetPickerTests(unittest.TestCase):
    def test_load_and_require(self):
        import tempfile
        import geopandas as gpd
        from shapely.geometry import box as rectangle
        import matplotlib
        matplotlib.use("Agg")
        from s2gcs import target_picker
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/regiones.geojson"
            gpd.GeoDataFrame({"region": [1, 2], "region_nam": ["Uno", "Dos"]},
                             geometry=[rectangle(0, 0, 1, 1), rectangle(2, 2, 3, 3)], crs=4326).to_file(path, driver="GeoJSON")
            picker = target_picker.TargetPicker(None, "gs://b/root", path)
            with self.assertRaisesRegex(ValueError, "Cargar"):
                picker.require()
            picker.region.value, picker.year.value, picker.month.value = 2, 2025, 4
            fake = dict(scenes=[], message="sin escenas", footprints={}, hit=set(), counts={})
            with mock.patch.object(target_picker, "month_status", return_value=fake):
                picker.load()
            region_id, month, geometry, name, status, scenes = picker.require()
        self.assertEqual((region_id, month, name, scenes), (2, "2025-04", "Dos", []))


if __name__ == "__main__":
    unittest.main()


class ResolveTilesTests(unittest.TestCase):
    def test_none_todos_and_list(self):
        from s2gcs.region_scenes import resolve_tiles
        layer = {"18NWL": 1, "18NXL": 2, "19NGC": 3}
        status = {"expected": {"18NXL"}, "hit": set()}
        self.assertEqual(resolve_tiles(None, status, layer), ["18NXL"])
        self.assertEqual(resolve_tiles("todos", status, layer), ["18NWL", "18NXL", "19NGC"])
        self.assertEqual(resolve_tiles(["19NGC", "18NWL"], status, layer), ["18NWL", "19NGC"])
