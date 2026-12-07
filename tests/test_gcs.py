import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import support
from google.api_core.exceptions import Forbidden
from s2gcs import gcs

LEGACY = support.ROOT.parent / "sentinelhub_one_scene_test.py"


needs_legacy = unittest.skipUnless(LEGACY.exists(), "el script original no está junto a esta carpeta")


def load_legacy():
    spec = importlib.util.spec_from_file_location("legacy_script", LEGACY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upload(client, files, **overrides):
    options = dict(product_id=support.PRODUCT, acquisition=support.ACQUISITION, geometry={"type": "Polygon"},
                   source="earth-search", workers=4, chunk_mib=1, attempts=3, describe=support.fake_describe)
    options.update(overrides)
    return gcs.upload_scene(client, support.GCS_ROOT, files, **options)


class LocationTests(unittest.TestCase):
    def test_layout(self):
        bucket, key = gcs.scene_location(support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")
        self.assertEqual(bucket, "bucket")
        self.assertEqual(key, "base/path/17NRG/2026-01-05/earth-search/L2A/" + support.PRODUCT.removesuffix(".SAFE"))

    @needs_legacy
    def test_same_paths_as_the_original_script(self):
        legacy = load_legacy()
        cases = [(support.PRODUCT, support.ACQUISITION),
                 ("S2C_MSIL2A_20260118T145731_N0511_R039_T19NEC_20260118T174110.SAFE", "2026-01-18T15:02:22.066000Z"),
                 ("S2A_MSIL2A_20260103T150941_N0511_R082_T19NCG_20260103T194114", "2026-01-03T23:59:59+00:00")]
        for root in (support.GCS_ROOT, "gs://bucket", "gs://mapbiomas-fire/a/b/c/"):
            for product, acquisition in cases:
                with self.subTest(root=root, product=product):
                    self.assertEqual(gcs.scene_location(root, product, acquisition, "earth-search"),
                                     legacy.gcs_scene_location(root, product, acquisition, "earth-search"))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            gcs.scene_location(support.GCS_ROOT, "no-tile-here", support.ACQUISITION, "earth-search")
        with self.assertRaises(ValueError):
            gcs.scene_location(support.GCS_ROOT, support.PRODUCT, "2026-01-05T10:00:00", "earth-search")
        with self.assertRaises(ValueError):
            gcs.scene_location(support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "Bad Source")


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        self.bucket = self.client.bucket("bucket")
        self.files = support.make_scene_files(Path(tempfile.mkdtemp()) / "scene")
        _, self.prefix = gcs.scene_location(support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")
        sleep = patch("s2gcs.gcs.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def stored(self):
        return gcs.stored_scene(self.client, support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")

    def test_manifest_is_last_and_scene_is_complete(self):
        metrics = upload(self.client, self.files)
        self.assertEqual(self.bucket.order[-1], f"{self.prefix}/manifest.json")
        self.assertEqual(len(self.bucket.order), 14)
        self.assertEqual(metrics["gcs_status"], "ok")
        self.assertEqual(metrics["gcs_uploaded_objects"], 14)
        self.assertEqual(metrics["gcs_reused_objects"], 0)
        self.assertEqual(metrics["gcs_uploaded_raster_bytes"], sum(100 * n for n in range(1, 14)))
        self.assertEqual(self.stored()["status"], "already_in_gcs")

    @needs_legacy
    def test_original_script_accepts_the_manifest(self):
        upload(self.client, self.files)
        legacy = load_legacy()
        found = legacy.stored_gcs_scene(self.client, support.GCS_ROOT, support.PRODUCT,
                                        support.ACQUISITION, "earth-search")
        self.assertIsNotNone(found)

    def test_manifest_content(self):
        upload(self.client, self.files)
        manifest = json.loads(self.bucket.objects[f"{self.prefix}/manifest.json"].content)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["level"], "L2A")
        self.assertIs(manifest["cloud_mask_applied"], False)
        self.assertEqual(sorted(manifest["bands"]), sorted(support.BANDS))
        self.assertEqual([entry["object"] for entry in manifest["files"]],
                         [f"{self.prefix}/{band}.tif" for band in sorted(support.BANDS)])

    def test_rerun_reuses_everything(self):
        upload(self.client, self.files)
        count = len(self.bucket.order)
        metrics = upload(self.client, self.files)
        self.assertEqual(metrics["gcs_uploaded_objects"], 0)
        self.assertEqual(metrics["gcs_reused_objects"], 14)
        self.assertEqual(len(self.bucket.order), count)

    def test_interrupted_run_resumes(self):
        def stop_at_b08(name, phase):
            if name.endswith("/B08.tif") and phase == "before":
                raise Forbidden("denied")
        self.bucket.hooks.append(stop_at_b08)
        with self.assertRaises(Forbidden):
            upload(self.client, self.files, workers=1)
        self.assertNotIn(f"{self.prefix}/manifest.json", self.bucket.objects)
        self.assertIsNone(self.stored())
        self.bucket.hooks.clear()
        done = len(self.bucket.objects)
        metrics = upload(self.client, self.files)
        self.assertEqual(metrics["gcs_reused_objects"], done)
        self.assertEqual(self.stored()["status"], "already_in_gcs")

    def test_connection_drop_is_retried(self):
        failures = []

        def drop_once(name, phase):
            if name.endswith("/B04.tif") and phase == "before" and not failures:
                failures.append(name)
                raise ConnectionError("reset")
        self.bucket.hooks.append(drop_once)
        upload(self.client, self.files)
        self.assertEqual(len(failures), 1)
        self.assertEqual(self.stored()["status"], "already_in_gcs")

    def test_lost_reply_is_recognised(self):
        dropped = []

        def lose_reply(name, phase):
            if name.endswith("/B03.tif") and phase == "after" and not dropped:
                dropped.append(name)
                raise ConnectionError("reply lost")
        self.bucket.hooks.append(lose_reply)
        metrics = upload(self.client, self.files)
        self.assertEqual(len(dropped), 1)
        self.assertGreaterEqual(metrics["gcs_reused_objects"], 1)
        self.assertEqual(self.stored()["status"], "already_in_gcs")

    def test_gives_up_after_the_attempts(self):
        def always(name, phase):
            if name.endswith("/B02.tif") and phase == "before":
                raise ConnectionError("down")
        self.bucket.hooks.append(always)
        with self.assertRaises(ConnectionError):
            upload(self.client, self.files, attempts=2)
        self.assertNotIn(f"{self.prefix}/manifest.json", self.bucket.objects)

    def test_other_content_is_never_replaced(self):
        upload(self.client, self.files)
        (self.files.folder / "B05.tif").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            upload(self.client, self.files)

    def test_object_published_during_the_upload(self):
        # Otro proceso crea B06 después del listado.
        racing = []

        def create_first(name, phase):
            if name.endswith("/B06.tif") and phase == "before" and not racing:
                racing.append(name)
                path = self.files.paths["B06"][0]
                other = self.bucket.blob(name)
                other.metadata = {"sha256": gcs.file_sha256(path)}
                other.content = path.read_bytes()
                other.size, other.generation = len(other.content), 7
                self.bucket.objects[name] = other
        self.bucket.hooks.append(create_first)
        metrics = upload(self.client, self.files)
        self.assertEqual(metrics["gcs_reused_objects"], 1)
        self.assertEqual(self.stored()["status"], "already_in_gcs")

    def test_incomplete_scene_is_refused(self):
        del self.files.paths["B09"]
        with self.assertRaises(ValueError):
            upload(self.client, self.files)
        self.assertEqual(self.bucket.objects, {})

    def test_large_files_use_chunks_and_small_ones_do_not(self):
        sizes = {}
        original = self.bucket.blob

        def spy(name, chunk_size=None):
            sizes[name.rsplit("/", 1)[-1]] = chunk_size
            return original(name, chunk_size)
        self.bucket.blob = spy
        (self.files.folder / "B02.tif").write_bytes(b"x" * (2 * 1024 * 1024))
        upload(self.client, self.files, chunk_mib=1)
        self.assertEqual(sizes["B02.tif"], 1024 * 1024)
        self.assertIsNone(sizes["B01.tif"])
        self.assertIsNone(sizes["manifest.json"])


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.client = support.FakeClient()
        self.files = support.make_scene_files(Path(tempfile.mkdtemp()) / "scene")
        upload(self.client, self.files)

    def test_tampered_object_is_not_complete(self):
        bucket = self.client.bucket("bucket")
        name = next(name for name in bucket.objects if name.endswith("B07.tif"))
        bucket.objects[name].size += 1
        self.assertIsNone(gcs.stored_scene(self.client, support.GCS_ROOT, support.PRODUCT,
                                           support.ACQUISITION, "earth-search"))

    def test_missing_object_is_not_complete(self):
        bucket = self.client.bucket("bucket")
        del bucket.objects[next(name for name in bucket.objects if name.endswith("SCL.tif"))]
        self.assertIsNone(gcs.stored_scene(self.client, support.GCS_ROOT, support.PRODUCT,
                                           support.ACQUISITION, "earth-search"))

    def test_other_source_is_not_complete(self):
        self.assertIsNone(gcs.stored_scene(self.client, support.GCS_ROOT, support.PRODUCT,
                                           support.ACQUISITION, "planetary-computer"))

    def test_find_archived(self):
        other = "S2C_MSIL2A_20260118T145731_N0511_R039_T19NEC_20260118T174110.SAFE"
        found = gcs.find_archived(self.client, support.GCS_ROOT, [
            (support.PRODUCT, support.ACQUISITION, "earth-search"),
            (other, "2026-01-18T15:02:22Z", "earth-search")])
        self.assertEqual(list(found), [(support.PRODUCT, "earth-search")])


class AuthenticateTests(unittest.TestCase):
    """El inicio de sesión de Colab necesita el kernel del notebook: un proceso lanzado en segundo plano no debe llamarlo."""

    def colab(self):
        login = MagicMock()
        module = types.ModuleType("google.colab")
        module.auth = types.SimpleNamespace(authenticate_user=login)
        return login, patch.dict(sys.modules, {"google.colab": module})

    def run_authenticate(self, in_notebook):
        login, colab = self.colab()
        with colab, patch.object(gcs, "_in_notebook", return_value=in_notebook), \
                patch("google.auth.default", return_value=(object(), "detected")) as default, \
                patch("google.cloud.storage.Client") as client:
            result = gcs.authenticate("my-project")
        return login, default, client, result

    def test_a_notebook_signs_in_first(self):
        login, default, client, result = self.run_authenticate(True)
        login.assert_called_once()
        self.assertIs(result, client.return_value)
        self.assertEqual(client.call_args.kwargs["project"], "my-project")

    def test_a_background_process_uses_the_credentials_that_are_there(self):
        login, default, client, result = self.run_authenticate(False)
        login.assert_not_called()
        default.assert_called_once()
        self.assertIs(result, client.return_value)

    def test_missing_credentials_explain_what_to_do(self):
        from google.auth.exceptions import DefaultCredentialsError
        login, colab = self.colab()
        with colab, patch.object(gcs, "_in_notebook", return_value=False), \
                patch("google.auth.default", side_effect=DefaultCredentialsError("none")):
            with self.assertRaisesRegex(RuntimeError, "authenticate_user"):
                gcs.authenticate("my-project")

    def test_a_plain_python_process_is_not_a_notebook(self):
        self.assertFalse(gcs._in_notebook())


if __name__ == "__main__":
    unittest.main()
