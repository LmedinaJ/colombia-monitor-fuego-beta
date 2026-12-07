import tempfile
import unittest
from pathlib import Path

import support
from s2gcs import audit, gcs

ROOT = support.GCS_ROOT
BASE = "base/path"


def add(client, tile, day, source, product, names, size=100):
    bucket = client.bucket("bucket")
    for name in names:
        key = f"{BASE}/{tile}/{day}/{source}/L2A/{product}/{name}"
        blob = bucket.blob(key)
        blob.size = size
        bucket.objects[key] = blob


COMPLETE = sorted(audit.EXPECTED_FILES)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        add(self.client, "17NRG", "2026-01-05", "earth-search", "A", COMPLETE)
        add(self.client, "17NRH", "2026-01-05", "earth-search", "B", COMPLETE)
        add(self.client, "18NUG", "2026-01-07", "earth-search", "C", COMPLETE, size=200)
        add(self.client, "18NUG", "2026-02-01", "earth-search", "D", COMPLETE)
        add(self.client, "19NDE", "2026-01-06", "earth-search", "E", [n for n in COMPLETE if n != "manifest.json"])
        add(self.client, "19NDE", "2026-01-08", "earth-search", "F", COMPLETE + ["B02.partial.tif"])
        bucket = self.client.bucket("bucket")
        for key in (f"{BASE}/_logs/run1/download_log.jsonl", f"{BASE}/17NRG/2026-01-05/", f"{BASE}/stray.txt"):
            bucket.objects[key] = bucket.blob(key)

    def summary(self, **filters):
        scenes, outside = audit.scan(self.client, ROOT, progress=False, **filters)
        return audit.summarize(scenes, outside)

    def test_counts_and_sizes(self):
        summary = self.summary()
        self.assertEqual(summary["scenes"], 6)
        self.assertEqual(summary["tiles"], 4)
        self.assertEqual(summary["outside"], 2)
        self.assertEqual(summary["bytes"], 14 * 100 * 2 + 14 * 200 + 14 * 100 + 13 * 100 + 15 * 100)
        self.assertEqual(summary["per_count"], {14: 4, 13: 1, 15: 1})
        self.assertEqual(summary["min_bytes"], 13 * 100)
        self.assertEqual(summary["max_bytes"], 14 * 200)

    def test_logs_are_not_scenes(self):
        scenes, _ = audit.scan(self.client, ROOT, progress=False)
        self.assertTrue(all(key[0] != "_logs" for key in scenes))

    def test_problems(self):
        problems = dict((key[4], issue) for key, issue in self.summary()["problems"])
        self.assertEqual(problems, {"E": "faltan: manifest.json", "F": "sobran: B02.partial.tif"})

    def test_months_and_days(self):
        summary = self.summary()
        january = summary["months"]["2026-01"]
        self.assertEqual((january["scenes"], len(january["days"]), len(january["tiles"])), (5, 4, 4))
        self.assertEqual(january["problems"], 2)
        self.assertEqual(summary["months"]["2026-02"]["scenes"], 1)
        self.assertEqual(summary["days"]["2026-01-05"]["scenes"], 2)
        self.assertEqual(audit.missing_days("2026-01", january["days"])[:3], ["2026-01-01", "2026-01-02", "2026-01-03"])
        self.assertEqual(len(audit.missing_days("2026-01", january["days"])), 27)

    def test_date_filter(self):
        summary = self.summary(start_day="2026-01-06", end_day="2026-02-01")
        self.assertEqual(summary["scenes"], 3)
        self.assertEqual(list(summary["months"]), ["2026-01"])

    def test_report_text(self):
        text = audit.format_report(self.summary(), ROOT, show_days=True)
        for expected in ("Escenas: 6", "14 archivos: 4 escenas", "13 archivos: 1 escenas  <-- revisar",
                         "faltan: manifest.json", "2026-01", "Días sin escenas", "2026-01-06", "2026-01-08"):
            self.assertIn(expected, text)
        self.assertNotIn("2026-01-05 ", text)

    def test_all_days_lists_clean_days_too(self):
        text = audit.format_report(self.summary(), ROOT, all_days=True)
        self.assertIn("2026-01-05 ", text)

    def test_empty_archive(self):
        text = audit.format_report(audit.summarize({}), ROOT)
        self.assertIn("Escenas: 0", text)

    def test_matches_a_real_upload(self):
        client = support.FakeClient()
        files = support.make_scene_files(Path(tempfile.mkdtemp()) / "scene")
        gcs.upload_scene(client, ROOT, files, product_id=support.PRODUCT, acquisition=support.ACQUISITION,
                         geometry=None, source="earth-search", workers=2, chunk_mib=1, attempts=2,
                         describe=support.fake_describe)
        scenes, outside = audit.scan(client, ROOT, progress=False)
        summary = audit.summarize(scenes, outside)
        self.assertEqual((summary["scenes"], summary["files"], summary["problems"]), (1, 14, []))
        self.assertEqual(summary["months"]["2026-01"]["days"], {"2026-01-05"})


if __name__ == "__main__":
    unittest.main()


class CompareCatalogTests(unittest.TestCase):
    ROOT = "gs://bucket/base"

    def scene(self, product, day):
        from types import SimpleNamespace
        return SimpleNamespace(product_id=product, acquisition=f"{day}T15:00:00Z", source="earth-search")

    def stored(self, product, tile, day, names):
        return {(tile, day, "earth-search", "L2A", product): {name: 10 for name in names}}

    def test_missing_incomplete_complete_and_extra(self):
        from s2gcs.audit import EXPECTED_FILES, compare_catalog, format_comparison
        a, b, c, d = ("S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850",
                      "S2B_MSIL2A_20260106T153629_N0511_R068_T17NRG_20260106T205850",
                      "S2B_MSIL2A_20260107T153629_N0511_R068_T17NRG_20260107T205850",
                      "S2B_MSIL2A_20260108T153629_N0511_R068_T17NRG_20260108T205850")
        stored = {}
        stored.update(self.stored(a, "17NRG", "2026-01-05", EXPECTED_FILES))
        stored.update(self.stored(b, "17NRG", "2026-01-06", ["B01.tif"]))
        stored.update(self.stored(d, "17NRG", "2026-01-08", EXPECTED_FILES))
        catalog = [self.scene(a + ".SAFE", "2026-01-05"), self.scene(b, "2026-01-06"), self.scene(c, "2026-01-07")]
        result = compare_catalog(stored, catalog, self.ROOT)
        self.assertEqual((result["catalog"], result["complete"]), (3, 1))
        self.assertEqual(result["missing"], [("17NRG", "2026-01-07", "earth-search", c)])
        self.assertEqual([row[3] for row in result["incomplete"]], [b])
        self.assertEqual(result["extra"], [("17NRG", "2026-01-08", "earth-search", d)])
        self.assertIn("faltan: 1", format_comparison(result))

    def test_everything_present(self):
        from s2gcs.audit import EXPECTED_FILES, compare_catalog, format_comparison
        a = "S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850"
        result = compare_catalog(self.stored(a, "17NRG", "2026-01-05", EXPECTED_FILES),
                                 [self.scene(a, "2026-01-05")], self.ROOT)
        self.assertIn("ya está completo", format_comparison(result))


class VerifyTests(unittest.TestCase):
    def setUp(self):
        import test_gcs
        self.client = support.FakeClient()
        self.dir = Path(tempfile.mkdtemp())
        test_gcs.upload(self.client, support.make_scene_files(self.dir / "scene"))
        self.prefix = "base/path/17NRG/2026-01-05/earth-search/L2A/" + support.PRODUCT.removesuffix(".SAFE")
        self.key = ("17NRG", "2026-01-05", "earth-search", "L2A", support.PRODUCT.removesuffix(".SAFE"))
        self.objects = self.client.bucket("bucket").objects

    def problems(self):
        return audit.verify_scenes(self.client, ROOT, [self.key], progress=False)

    def test_a_good_upload_has_no_problems(self):
        self.assertEqual(self.problems(), [])
        self.assertIn("coinciden", audit.format_verification([], 1))

    def test_wrong_size(self):
        self.objects[f"{self.prefix}/B04.tif"].size += 1
        self.assertIn("B04.tif tamaño", self.problems()[0][1])

    def test_replaced_file(self):
        self.objects[f"{self.prefix}/B04.tif"].generation += 100
        self.assertIn("cambió", self.problems()[0][1])

    def test_wrong_hash(self):
        self.objects[f"{self.prefix}/B04.tif"].metadata = {"sha256": "0" * 64}
        self.assertIn("sha256", self.problems()[0][1])

    def test_missing_file(self):
        del self.objects[f"{self.prefix}/B04.tif"]
        self.assertIn("B04.tif no existe", self.problems()[0][1])

    def test_altered_manifest(self):
        self.objects[f"{self.prefix}/manifest.json"].content += b" "
        self.assertEqual(self.problems()[0][1], "manifest alterado o incompleto")

    def test_no_manifest(self):
        del self.objects[f"{self.prefix}/manifest.json"]
        self.assertEqual(self.problems()[0][1], "sin manifest")
