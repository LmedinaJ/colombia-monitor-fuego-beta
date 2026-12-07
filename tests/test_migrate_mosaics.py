import hashlib
import json
import unittest
from unittest.mock import patch

import support
from s2gcs.mosaic.bands import DEFAULT_BANDS, out_bands
from s2gcs.mosaic.migrate import migrate_tiles
from s2gcs.mosaic.publish import tile_state

OUT_BANDS = out_bands(DEFAULT_BANDS)


class CopyBucket(support.FakeBucket):
    def __init__(self, name):
        super().__init__(name)
        self.copy_calls = []
        self.fail_name = None

    def copy_blob(self, blob, destination, new_name, **kwargs):
        self.copy_calls.append((blob.name, new_name, kwargs))
        if new_name == self.fail_name:
            raise ConnectionError("copy interrupted")
        if kwargs["if_source_generation_match"] != blob.generation:
            raise support.PreconditionFailed("source changed")
        target = destination.blob(new_name)
        target.metadata = dict(blob.metadata)
        target.upload_from_string(blob.content, if_generation_match=kwargs["if_generation_match"])
        target.crc32c = blob.crc32c
        return target


class CopyClient(support.FakeClient):
    def bucket(self, name):
        return self.buckets.setdefault(name, CopyBucket(name))


class MosaicMigrationTests(unittest.TestCase):
    def setUp(self):
        self.client = CopyClient()
        self.bucket = self.client.bucket("bucket")
        self.old = "old/MONTHLY_PIPELINE/MINNBR/2026_01/CHUNKS"
        self.new = "LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/2026_01/_month_tiles"
        self.manifest_name = self.old + "/manifest_18NYN.json"
        files, bands = [], {}
        for band in OUT_BANDS:
            name = f"{self.old}/image_colombia_fire_sentinel2_minnbr_{band}_2026_01_18142514.tif"
            content = band.encode()
            blob = self.bucket.blob(name)
            blob.metadata = {"sha256": hashlib.sha256(content).hexdigest()}
            blob.upload_from_string(content)
            blob.crc32c = "crc-" + band
            files.append(dict(object=name, generation=str(blob.generation), bytes=blob.size,
                              sha256=blob.metadata["sha256"]))
            bands[band] = dict(object=name)
        self.manifest = dict(schema_version=1, status="complete", product_type="monthly_tile_composite",
                             country="colombia", sensor="sentinel2", method="minnbr", month="2026-01",
                             mask_classes=[8, 9], tile="18NYN", files=files, bands=bands,
                             scenes=[dict(product_id="product", manifest="gs://bucket/acquisition/manifest.json")],
                             grid=dict(crs="EPSG:4326"), value_scale=dict(bands=0.0001))
        self.write_manifest()
        self.originals = {name: (blob.content, blob.generation, dict(blob.metadata))
                          for name, blob in self.bucket.objects.items()}

    def write_manifest(self):
        content = json.dumps(self.manifest, sort_keys=True).encode()
        blob = self.bucket.blob(self.manifest_name)
        blob.metadata = {"sha256": hashlib.sha256(content).hexdigest()}
        blob.upload_from_string(content)

    def run_copy(self, **kwargs):
        options = dict(month="2026-01", apply=True, log=lambda *_: None)
        options.update(kwargs)
        return migrate_tiles(self.client, "gs://bucket/" + self.old, "gs://bucket/" + self.new, **options)

    def test_copy_rewrites_paths_generations_and_preserves_sources(self):
        report = self.run_copy()
        self.assertEqual((report["copied"], report["completed_tiles"]), (len(OUT_BANDS), 1))
        for name, original in self.originals.items():
            blob = self.bucket.objects[name]
            self.assertEqual((blob.content, blob.generation, blob.metadata), original)
        target_name = self.new + "/manifest_18NYN.json"
        target = self.bucket.objects[target_name]
        self.assertEqual(self.bucket.order[-1], target_name)
        self.assertEqual(target.metadata["sha256"], hashlib.sha256(target.content).hexdigest())
        manifest = json.loads(target.content)
        self.assertEqual(manifest["scenes"], self.manifest["scenes"])
        self.assertEqual(manifest["grid"], self.manifest["grid"])
        for before, after in zip(self.manifest["files"], manifest["files"]):
            self.assertTrue(after["object"].startswith(self.new + "/"))
            self.assertNotEqual(after["generation"], before["generation"])
            self.assertEqual(after["sha256"], before["sha256"])
        inventory = {name: blob for name, blob in self.bucket.objects.items() if name.startswith(self.new + "/")}
        self.assertEqual(tile_state(inventory, self.new, "18NYN", method="minnbr", mask_classes=[8, 9],
                                    products=["product"]), "done")
        for _, _, options in self.bucket.copy_calls:
            self.assertEqual(options["if_generation_match"], 0)
            self.assertEqual(options["source_generation"], options["if_source_generation_match"])
        generations = {name: blob.generation for name, blob in inventory.items()}
        again = self.run_copy()
        self.assertEqual((again["copied"], again["reused"]), (0, len(OUT_BANDS)))
        self.assertEqual(generations, {name: self.bucket.objects[name].generation for name in inventory})

    def test_preview_does_not_copy_or_write(self):
        report = self.run_copy(apply=False)
        self.assertEqual(report["raster_files"], len(OUT_BANDS))
        self.assertEqual(self.bucket.copy_calls, [])
        self.assertEqual(set(self.originals), set(self.bucket.objects))

    def test_failed_copy_does_not_publish_and_retry_reuses_completed_copies(self):
        self.bucket.fail_name = self.new + "/" + self.manifest["files"][0]["object"].rsplit("/", 1)[1]
        with self.assertRaises(ConnectionError):
            self.run_copy()
        self.assertNotIn(self.new + "/manifest_18NYN.json", self.bucket.objects)
        self.bucket.fail_name = None
        report = self.run_copy()
        self.assertEqual(report["completed_tiles"], 1)
        self.assertGreater(report["reused"], 0)

    def test_conflicting_destination_is_never_overwritten(self):
        target = self.new + "/" + self.manifest["files"][0]["object"].rsplit("/", 1)[1]
        self.bucket.blob(target).upload_from_string(b"different")
        before = self.bucket.objects[target].generation
        with self.assertRaises(ValueError):
            self.run_copy()
        self.assertEqual(self.bucket.objects[target].content, b"different")
        self.assertEqual(self.bucket.objects[target].generation, before)
        self.assertNotIn(self.new + "/manifest_18NYN.json", self.bucket.objects)

    def test_conflicting_destination_manifest_is_never_overwritten(self):
        name = self.new + "/manifest_18NYN.json"
        self.bucket.blob(name).upload_from_string(b"different manifest")
        with self.assertRaises(ValueError):
            self.run_copy()
        self.assertEqual(self.bucket.objects[name].content, b"different manifest")

    def test_changed_source_is_rejected_before_copy(self):
        name = self.manifest["files"][0]["object"]
        self.bucket.objects[name].generation += 1
        with self.assertRaisesRegex(ValueError, "generación"):
            self.run_copy()
        self.assertEqual(self.bucket.copy_calls, [])

    def test_manifest_cannot_copy_objects_outside_source(self):
        self.manifest["files"][0]["object"] = "outside/file.tif"
        self.manifest["bands"][OUT_BANDS[0]]["object"] = "outside/file.tif"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "fuera"):
            self.run_copy()
        self.assertEqual(self.bucket.copy_calls, [])

    def test_bad_manifest_hash_and_overlapping_paths_are_rejected(self):
        self.bucket.objects[self.manifest_name].metadata = {"sha256": "wrong"}
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.run_copy()
        for destination in (self.old, self.old + "/nested", "old"):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                migrate_tiles(self.client, "gs://bucket/" + self.old, "gs://bucket/" + destination,
                              month="2026-01", log=lambda *_: None)
        self.assertEqual(self.bucket.copy_calls, [])


class MigrationCliTests(unittest.TestCase):
    def test_january_command_uses_exact_old_and_new_locations(self):
        import migrate_mosaics as cli
        client = support.FakeClient()
        for flags in ([], ["--apply"]):
            with self.subTest(flags=flags), patch("s2gcs.deps.ensure_gcs_client"), \
                    patch("s2gcs.gcs.authenticate", return_value=client) as auth, \
                    patch("s2gcs.mosaic.migrate.migrate_tiles", return_value={}) as migrate:
                cli.main(["--month", "2026-01", *flags])
                self.assertEqual(migrate.call_args.args[1],
                                 "gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/MONITOR_01/"
                                 "LIBRARY_IMAGES/SENTINEL2/MONTHLY_PIPELINE/MINNBR/2026_01/CHUNKS")
                self.assertEqual(migrate.call_args.args[2],
                                 "gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/"
                                 "LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/2026_01/_month_tiles")
                self.assertEqual(migrate.call_args.kwargs["apply"], bool(flags))
                self.assertEqual(auth.call_args.kwargs["read_only"], not bool(flags))


if __name__ == "__main__":
    unittest.main()
