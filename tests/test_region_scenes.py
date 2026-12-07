import unittest

import support
from s2gcs.audit import EXPECTED_FILES
from s2gcs.region_scenes import count_by_day, download_gcs_file, month_scenes
from s2gcs.samples import samples_of_region

BASE = "base/path"


def put_scene(client, tile, day, product, files=EXPECTED_FILES):
    for name in files:
        client.bucket("bucket").blob(f"{BASE}/{tile}/{day}/earth-search/L2A/{product}/{name}").upload_from_string(b"x")


class MonthScenesTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        put_scene(self.client, "18NYG", "2026-01-05", "A")
        put_scene(self.client, "18NYG", "2026-01-10", "B", files=["B02.tif"])
        put_scene(self.client, "18NYG", "2026-02-01", "C")
        put_scene(self.client, "19NEC", "2026-01-05", "D")

    def test_only_the_month_and_flags_incomplete(self):
        scenes = month_scenes(self.client, support.GCS_ROOT, "2026-01", tiles=["18NYG", "19NEC"])
        self.assertEqual([(s["tile"], s["day"], s["complete"]) for s in scenes],
                         [("18NYG", "2026-01-05", True), ("18NYG", "2026-01-10", False), ("19NEC", "2026-01-05", True)])

    def test_count_by_day(self):
        scenes = month_scenes(self.client, support.GCS_ROOT, "2026-01", tiles=["18NYG", "19NEC"])
        scenes = [s for s in scenes if s["complete"]]
        self.assertEqual(count_by_day(scenes), [dict(day="2026-01-05", scenes=2, tiles=2)])


class DownloadTests(unittest.TestCase):
    def test_downloads_the_file_and_fails_clearly_when_it_is_missing(self):
        import tempfile
        client = support.FakeClient()
        blob = client.bucket("bucket").blob("a/b/regiones.geojson")
        blob.upload_from_string(b'{"type": "FeatureCollection"}')
        with tempfile.TemporaryDirectory() as tmp:
            path = download_gcs_file(client, "gs://bucket/a/b/regiones.geojson", f"{tmp}/regions")
            self.assertEqual(path.name, "regiones.geojson")
            self.assertEqual(path.read_bytes(), b'{"type": "FeatureCollection"}')
            with self.assertRaises(FileNotFoundError):
                download_gcs_file(client, "gs://bucket/a/b/falta.geojson", tmp)


class SamplesOfRegionTests(unittest.TestCase):
    def test_filters_by_region_number(self):
        rows = [dict(file="a", region_id="01"), dict(file="b", region_id="03"), dict(file="c")]
        self.assertEqual([r["file"] for r in samples_of_region(rows, 1)], ["a"])
        self.assertEqual([r["file"] for r in samples_of_region(rows, "3")], ["b"])


if __name__ == "__main__":
    unittest.main()
