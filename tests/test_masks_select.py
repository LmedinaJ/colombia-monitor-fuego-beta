import unittest

import support
import test_audit
from s2gcs.masks import select

ROOT = support.GCS_ROOT


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        client = self.client
        complete = sorted(test_audit.audit.EXPECTED_FILES)
        add = test_audit.add
        add(client, "17NRG", "2026-01-05", "earth-search", "A", complete)
        add(client, "17NRG", "2026-01-10", "earth-search", "B", complete)
        add(client, "18NUG", "2026-01-07", "earth-search", "C", complete)
        add(client, "19NDE", "2026-01-06", "earth-search", "D", [n for n in complete if n != "manifest.json"])
        add(client, "19NDE", "2026-02-01", "earth-search", "E", complete)
        add(client, "19NDE", "2026-02-02", "planetary-computer", "F", complete)

    def scenes(self, **kwargs):
        return select.complete_scenes(self.client, ROOT, **kwargs)

    def test_only_complete_scenes_oldest_first(self):
        scenes = self.scenes()
        self.assertEqual([s["product"] for s in scenes], ["A", "C", "B", "E", "F"])
        self.assertEqual(scenes[0]["manifest"], "gs://bucket/base/path/17NRG/2026-01-05/earth-search/L2A/A/manifest.json")

    def test_filters(self):
        self.assertEqual([s["product"] for s in self.scenes(tiles=["17NRG"])], ["A", "B"])
        self.assertEqual([s["product"] for s in self.scenes(tiles=["17NRG", "19NDE"])], ["A", "B", "E", "F"])
        self.assertEqual([s["product"] for s in self.scenes(start_day="2026-01-06", end_day="2026-02-01")], ["C", "B"])
        self.assertEqual([s["product"] for s in self.scenes(source="planetary-computer")], ["F"])
        self.assertEqual(self.scenes(tiles=["18NXX"]), [])

    def test_random_is_repeatable_with_a_seed(self):
        scenes = self.scenes()
        first, seed = select.choose(scenes, random_count=3, seed=7)
        again, _ = select.choose(scenes, random_count=3, seed=7)
        other, _ = select.choose(scenes, random_count=3, seed=8)
        self.assertEqual((first, seed), (again, 7))
        self.assertEqual(len(first), 3)
        self.assertEqual(first, sorted(first, key=lambda s: (s["day"], s["tile"], s["product"])))
        self.assertEqual(len(other), 3)

    def test_random_without_a_seed_returns_the_seed_used(self):
        picked, seed = select.choose(self.scenes(), random_count=2)
        self.assertIsInstance(seed, int)
        again, _ = select.choose(self.scenes(), random_count=2, seed=seed)
        self.assertEqual(picked, again)

    def test_more_than_available_returns_all(self):
        picked, _ = select.choose(self.scenes(), random_count=50, seed=1)
        self.assertEqual(len(picked), 5)

    def test_limit_and_all(self):
        scenes = self.scenes()
        self.assertEqual([s["product"] for s in select.choose(scenes, limit=2)[0]], ["A", "C"])
        self.assertEqual(len(select.choose(scenes)[0]), 5)

    def test_description(self):
        text = select.describe(tiles=["19NEC"], random_count=3, limit=None, seed=42, start_day="2026-01-01",
                               end_day=None, available=30, picked=3)
        for expected in ("3 de 30", "19NEC", "semilla 42", "2026-01-01"):
            self.assertIn(expected, text)

    def test_tile_listing_reads_only_that_folder(self):
        listed = []
        original = self.client.list_blobs
        self.client.list_blobs = lambda bucket, prefix="", **kw: (listed.append(prefix), original(bucket, prefix=prefix))[1]
        self.scenes(tiles=["18NUG"])
        self.assertEqual(listed, ["base/path/18NUG/"])


if __name__ == "__main__":
    unittest.main()
