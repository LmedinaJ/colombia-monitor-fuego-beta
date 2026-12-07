import dataclasses
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support
from s2gcs import gcs
from s2gcs.config import ConfigError, MaskConfig, load_settings, validate
from s2gcs.masks import cloudsen12, omnicloudmask, scl
from s2gcs.masks.inputs import SceneBands, Window10, iter_blocks
from s2gcs.masks.outputs import clear_from_classes
from s2gcs.stac import SPECTRAL_BANDS

HAS_RASTERIO = importlib.util.find_spec("rasterio") is not None
SIZE = 120
RESOLUTION = {"B01": 60, "B09": 60, "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20, "SCL": 20}


def make_scene(folder, value_of=None, scl_values=None, nodata_box=None):
    """Escena sintética: cada banda vale número_de_banda * 100, SCL una malla dada."""
    import rasterio
    from rasterio.transform import from_origin
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for number, band in enumerate(support.BANDS, 1):
        res = RESOLUTION.get(band, 10)
        size = SIZE * 10 // res
        data = np.full((size, size), (value_of or (lambda b, n: n * 100))(band, number), dtype="uint16")
        if band == "SCL":
            data = np.full((size, size), 4, dtype="uint8") if scl_values is None else scl_values
        if nodata_box and band != "SCL":
            step = res // 10
            r0, r1, c0, c1 = nodata_box
            data[r0 // step:r1 // step, c0 // step:c1 // step] = 0
        path = folder / f"{band}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1, dtype=data.dtype,
                           crs="EPSG:32618", transform=from_origin(500000, 600000, res, res), nodata=0) as dst:
            dst.write(data, 1)
        files[band] = str(path)
    calibration = {band: {"scale": 0.0001, "offset": 0.0} for band in support.BANDS[:-1]}
    return SceneBands(files, calibration, "S2X_TEST_T18NYG")


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class InputTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_blocks_cover_the_window_once(self):
        window = Window10(60, 30, 250, 130)
        seen = np.zeros((320, 200), dtype=int)
        for core, expanded in iter_blocks(window, block=60, halo=12):
            seen[core.row:core.row + core.height, core.col:core.col + core.width] += 1
            self.assertLessEqual(expanded.row, core.row)
            self.assertGreaterEqual(expanded.row + expanded.height, core.row + core.height)
            self.assertGreaterEqual(expanded.row, window.row)
            self.assertGreaterEqual(expanded.col, window.col)
            self.assertLessEqual(expanded.row + expanded.height, window.row + window.height)
            self.assertLessEqual(expanded.col + expanded.width, window.col + window.width)
        self.assertTrue((seen[60:310, 30:160] == 1).all())
        self.assertEqual(int(seen.sum()), 250 * 130)

    def test_coarse_bands_are_repeated_at_10_m(self):
        scene = make_scene(self.dir)
        window = Window10(12, 24, 36, 48)
        for band, number in (("B05", 5), ("B01", 1), ("B02", 2)):
            dn = scene.read_dn(band, window, "nearest")
            self.assertEqual(dn.shape, (36, 48))
            self.assertTrue((dn == number * 100).all(), band)

    def test_20_m_pixels_are_a_2x2_block(self):
        scene = make_scene(self.dir, value_of=lambda band, n: n)
        import rasterio
        with rasterio.open(scene.files["B05"], "r+") as dst:
            data = dst.read(1)
            data[:] = np.arange(data.size, dtype="uint16").reshape(data.shape) % 5000 + 1
            dst.write(data, 1)
        dn = scene.read_dn("B05", Window10(0, 0, 8, 8), "nearest")
        source = rasterio.open(scene.files["B05"]).read(1)[:4, :4]
        self.assertTrue((dn == np.kron(source, np.ones((2, 2), dtype="uint16"))).all())

    def test_misaligned_window_is_refused(self):
        scene = make_scene(self.dir)
        with self.assertRaises(ValueError):
            scene.read_dn("B01", Window10(3, 0, 12, 12))

    def test_reflectance_scale_offset_and_validity(self):
        scene = make_scene(self.dir, nodata_box=(0, 20, 0, 20))
        scene.calibration["B04"] = {"scale": 0.0001, "offset": -0.1}
        refl, valid = scene.reflectance(("B02", "B04"), Window10(0, 0, 120, 120))
        self.assertAlmostEqual(float(refl[0, 60, 60]), 0.02, places=6)
        self.assertEqual(float(refl[1, 60, 60]), 0.0)
        self.assertFalse(valid[:20, :20].any())
        self.assertTrue(valid[20:, 20:].all())
        self.assertEqual(refl.dtype, np.float32)

    def test_band_order_follows_the_request(self):
        scene = make_scene(self.dir)
        refl, _ = scene.reflectance(SPECTRAL_BANDS, Window10(0, 0, 60, 60))
        expected = [support.BANDS.index(band) + 1 for band in SPECTRAL_BANDS]
        self.assertEqual([round(float(refl[i, 0, 0]) * 10000 / 100) for i in range(12)], expected)

    def test_from_record(self):
        scene = make_scene(self.dir)
        record = self.dir / "scene_inputs.json"
        record.write_text(json.dumps(dict(product_id="P", calibration=scene.calibration,
                                          bands={b: dict(file=str(p), channel=1) for b, p in scene.files.items()})))
        loaded = SceneBands.from_record(record)
        self.assertEqual((loaded.height, loaded.width, loaded.product_id), (120, 120, "P"))


class SclTests(unittest.TestCase):
    def test_clear_mask(self):
        values = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype="uint8")
        mask = scl.clear_mask(values, [0, 1, 3, 8, 9, 10])
        self.assertEqual(mask.tolist(), [[255, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 1]])


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class ModelInputTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.scene = make_scene(self.dir / "scene", nodata_box=(0, 12, 0, 12))

    def test_cloudsen12_receives_twelve_bands_in_model_order(self):
        seen = {}

        class Model:
            bands = list(SPECTRAL_BANDS)

            def predict(self, array):
                seen["shape"], seen["dtype"] = array.shape, array.dtype
                seen["first_pixel"] = [round(float(v) * 10000 / 100) for v in array[:, 30, 30]]
                return np.ones(array.shape[1:], dtype="uint8")

        classes = cloudsen12.classify(Model(), self.scene, Window10(0, 0, 60, 60), "nearest")
        self.assertEqual(seen["shape"], (12, 60, 60))
        self.assertEqual(seen["dtype"], np.float32)
        self.assertEqual(seen["first_pixel"], [support.BANDS.index(b) + 1 for b in SPECTRAL_BANDS])
        self.assertTrue((classes[:12, :12] == 255).all())
        self.assertTrue((classes[12:, 12:] == 1).all())

    def test_cloudsen12_blocks_match_one_pass(self):
        class Model:
            bands = list(SPECTRAL_BANDS)

            def predict(self, array):
                return (array[7] > 0.0).astype("uint8") + (array[3] > 0.0).astype("uint8")

        window = Window10(0, 0, 120, 120)
        whole = cloudsen12.classify(Model(), self.scene, window, "nearest")
        blocked = np.zeros_like(whole)

        def write(core, array):
            blocked[core.row:core.row + core.height, core.col:core.col + core.width] = array
        cloudsen12.run(Model(), self.scene, window, block=36, halo=12, resampling="nearest", write=write)
        self.assertTrue((whole == blocked).all())

    def test_cloudsen12_rejects_a_model_with_other_bands(self):
        class Wrong:
            bands = ["B02", "B03"]

        fake = types.SimpleNamespace(load_model_by_name=lambda *a, **k: Wrong())
        package = types.ModuleType("cloudsen12_models")
        package.cloudsen12 = fake
        with patch.dict(sys.modules, {"cloudsen12_models": package, "cloudsen12_models.cloudsen12": fake}):
            with self.assertRaises(ValueError):
                cloudsen12.load_model(str(self.dir), "cpu")

    def test_omnicloudmask_receives_red_green_nir(self):
        seen = {}

        def predict(**kwargs):
            seen.update(kwargs)
            return np.zeros((1, 60, 60), dtype="uint8")

        classes = omnicloudmask.classify(
            self.scene, Window10(0, 0, 60, 60), nir="B8A", resampling="bilinear", patch=1000, overlap=300,
            version=4.0, weights_dir="w", device="cpu", predict=predict)
        stack = seen["input_array"]
        self.assertEqual(stack.shape, (3, 60, 60))
        numbers = [support.BANDS.index(b) + 1 for b in ("B04", "B03", "B8A")]
        self.assertEqual([round(float(stack[i, 30, 30]) / 100) for i in range(3)], numbers)
        self.assertEqual((seen["no_data_value"], seen["model_version"], seen["patch_size"]), (0, 4.0, 1000))
        self.assertTrue((classes[:12, :12] == 255).all())
        self.assertTrue((classes[12:, 12:] == 0).all())

    def test_omnicloudmask_nir_choice(self):
        self.assertEqual(omnicloudmask.bands_for("B08"), ("B04", "B03", "B08"))
        self.assertEqual(omnicloudmask.bands_for("B8A"), ("B04", "B03", "B8A"))

    def test_omnicloudmask_rejects_bad_output(self):
        with self.assertRaises(ValueError):
            omnicloudmask.classify(self.scene, Window10(0, 0, 60, 60), nir="B8A", resampling="nearest", patch=1000,
                                   overlap=300, version=4.0, weights_dir="w", device="cpu",
                                   predict=lambda **kw: np.full((1, 60, 60), 7, dtype="uint8"))


class BlendWindowTests(unittest.TestCase):
    def test_window_starts(self):
        starts, size = cloudsen12.window_starts(10980, 510, 330)
        self.assertEqual((starts[0], starts[-1] + size, size), (0, 10980, 510))
        self.assertTrue(all(b - a <= 330 for a, b in zip(starts, starts[1:])))
        self.assertEqual(cloudsen12.window_starts(300, 510, 330), ([0], 300))
        self.assertEqual(cloudsen12.window_starts(1020, 510, 510), ([0, 510], 510))
        self.assertEqual(cloudsen12.window_starts(1008, 510, 330), ([0, 330, 498], 510))

    def test_weights(self):
        weights = cloudsen12.blend_weights(60, 90, ramp=20)
        self.assertEqual(weights.shape, (60, 90))
        self.assertEqual(float(weights[30, 45]), 1.0)
        self.assertAlmostEqual(float(weights[0, 45]), 0.05, places=6)
        self.assertTrue((weights == weights[::-1, ::-1]).all())
        self.assertTrue((weights[0] <= weights[1]).all())


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class BlendRunTests(unittest.TestCase):
    def setUp(self):
        import rasterio
        self.dir = Path(tempfile.mkdtemp())
        self.scene = make_scene(self.dir / "scene", nodata_box=(0, 12, 0, 12))
        rng = np.random.default_rng(3)
        for band in ("B04", "B08"):
            with rasterio.open(self.scene.files[band], "r+") as dst:
                data = rng.integers(1, 6000, size=(dst.height, dst.width)).astype("uint16")
                data[:12, :12] = 0
                dst.write(data, 1)

    @staticmethod
    def scores(reflectance):
        """Puntajes independientes de la ventana: clase a partir de dos bandas, una caliente."""
        classes = (reflectance[7] > 0.3).astype(int) + 2 * (reflectance[3] > 0.45).astype(int)
        out = np.zeros((4,) + classes.shape, dtype="float32")
        np.put_along_axis(out, classes[None], 1.0, axis=0)
        return out

    def run_blended(self, window, size, stride):
        out = np.full((window.height, window.width), 7, dtype="uint8")
        seen = np.zeros(out.shape, dtype=int)

        def write(piece, classes):
            r, c = piece.row - window.row, piece.col - window.col
            out[r:r + piece.height, c:c + piece.width] = classes
            seen[r:r + piece.height, c:c + piece.width] += 1
        cloudsen12.run_blended(self.scores, self.scene, window, size=size, stride=stride,
                               resampling="nearest", write=write)
        return out, seen

    def test_same_as_a_single_pass_when_windows_agree(self):
        window = Window10(0, 0, 120, 120)
        expected = np.argmax(self.scores(self.scene.reflectance(SPECTRAL_BANDS, window)[0]), axis=0).astype("uint8")
        expected[:12, :12] = 255
        for size, stride in ((36, 18), (36, 36), (60, 24), (120, 120), (240, 60)):
            with self.subTest(size=size, stride=stride):
                out, seen = self.run_blended(window, size, stride)
                self.assertTrue((out == expected).all())
                self.assertTrue((seen == 1).all())

    def test_a_crop_keeps_its_own_origin(self):
        window = Window10(30, 60, 60, 54)
        out, seen = self.run_blended(window, 36, 18)
        whole = np.argmax(self.scores(self.scene.reflectance(SPECTRAL_BANDS, window)[0]), axis=0)
        self.assertTrue((out == whole).all())
        self.assertTrue((seen == 1).all())

    def test_misaligned_sizes_are_refused(self):
        with self.assertRaises(ValueError):
            self.run_blended(Window10(0, 0, 120, 120), 35, 18)
        with self.assertRaises(ValueError):
            self.run_blended(Window10(0, 0, 120, 120), 36, 42)


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class SclProfileTests(unittest.TestCase):
    def setUp(self):
        from s2gcs.masks import runner
        self.runner = runner
        self.dir = Path(tempfile.mkdtemp())
        layer = np.zeros((60, 60), dtype="uint8")
        layer[:, :] = 4
        layer[:6, :] = 8      # nube media
        layer[6:12, :] = 10   # cirrus
        layer[12:15, :] = 3   # shadow
        layer[15:18, :] = 0   # no data
        self.scene = make_scene(self.dir / "scene", scl_values=layer)

    def run_profiles(self, profiles):
        cfg = dataclasses.replace(MaskConfig(), scl_profiles=profiles, device="cpu")
        return self.runner.run_scene(self.scene, cfg, self.dir / "out", methods=["scl"], log=lambda *a: None)

    def test_each_profile_has_its_own_file_and_counts(self):
        summary = self.run_profiles({"default": [0, 1, 3, 8, 9, 10], "clouds": [8, 9], "cirrus": [10]})
        methods = summary["methods"]
        self.assertEqual(set(methods), {"scl_default", "scl_clouds", "scl_cirrus"})
        valid = 120 * 120 - 3 * 240           # 3 filas sin datos de 20 m
        for name in methods:
            self.assertEqual(methods[name]["valid_pixels"], valid)
        for name in ("default", "clouds", "cirrus"):
            self.assertEqual(Path(methods["scl_" + name]["files"]["clear"]).name, f"scl_{name}_clear_mask_10m.tif")
        row = 240                              # una fila de 20 m a 10 m
        self.assertEqual(valid - methods["scl_clouds"]["retained_pixels"], 6 * row)
        self.assertEqual(valid - methods["scl_cirrus"]["retained_pixels"], 6 * row)
        self.assertEqual(valid - methods["scl_default"]["retained_pixels"], 15 * row)

    def test_class_shares(self):
        summary = self.run_profiles({"default": [0, 1, 3, 8, 9, 10]})
        shares = summary["methods"]["scl_default"]["class_pct"]
        self.assertAlmostEqual(sum(shares.values()), 100.0, places=1)
        self.assertAlmostEqual(shares[4], (60 - 18) / 60 * 100, places=2)
        self.assertAlmostEqual(shares[8], 10.0, places=2)
        self.assertAlmostEqual(shares[0], 5.0, places=2)

    def test_the_layer_is_read_once(self):
        calls = []
        original = self.scene.read_dn
        self.scene.read_dn = lambda band, *a, **k: (calls.append(band), original(band, *a, **k))[1]
        self.run_profiles({"a": [8], "b": [9], "c": [10]})
        self.assertEqual(calls, ["SCL"])

    def test_profiles_from_the_command_line(self):
        from s2gcs.config import parse_scl_profiles
        self.assertEqual(parse_scl_profiles(["clouds=8,9", "cirrus=10"]), {"clouds": [8, 9], "cirrus": [10]})
        with self.assertRaises(ConfigError):
            parse_scl_profiles(["clouds=a,b"])


class ClearTests(unittest.TestCase):
    def test_clear_from_classes(self):
        classes = np.array([0, 1, 2, 3, 255], dtype="uint8")
        self.assertEqual(clear_from_classes(classes).tolist(), [1, 0, 0, 0, 255])


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class RunnerTests(unittest.TestCase):
    def setUp(self):
        from s2gcs.masks import runner
        self.runner = runner
        self.dir = Path(tempfile.mkdtemp())
        self.scene = make_scene(self.dir / "scene", scl_values=np.tile(np.array([[4, 9]], dtype="uint8"), (60, 30)))
        self.cfg = dataclasses.replace(MaskConfig(), weights_dir=str(self.dir), device="cpu")

    def test_scl_only(self):
        summary = self.runner.run_scene(self.scene, self.cfg, self.dir / "out", methods=["scl"], log=lambda *a: None)
        self.assertEqual(list(summary["methods"]), ["scl_default", "scl_clouds", "scl_clouds_cirrus"])
        result = summary["methods"]["scl_default"]
        self.assertEqual(result["valid_pixels"], 120 * 120)
        self.assertEqual(result["retained_pixels"], 120 * 120 // 2)
        import rasterio
        with rasterio.open(result["files"]["clear"]) as src:
            data = src.read(1)
            self.assertEqual((src.dtypes[0], src.nodata, src.crs.to_epsg()), ("uint8", 255, 32618))
            self.assertEqual(src.transform, self.scene.transform)
        self.assertEqual(data[0, :2].tolist(), [1, 1])
        self.assertEqual(data[0, 2:4].tolist(), [0, 0])
        self.assertTrue((self.dir / "out" / "masks_summary.json").exists())

    def test_models_with_fakes_and_a_crop(self):
        class Model:
            bands = list(SPECTRAL_BANDS)

            def predict(self, array):
                return np.full(array.shape[1:], 2, dtype="uint8")

        def thin_cloud_scores(model, array):
            scores = np.zeros((4,) + array.shape[1:], dtype="float32")
            scores[2] = 1.0
            return scores

        with patch("s2gcs.masks.cloudsen12.load_model", return_value=(Model(), "cpu")), \
                patch("s2gcs.masks.cloudsen12.probabilities", side_effect=thin_cloud_scores), \
                patch("s2gcs.masks.omnicloudmask.classify",
                      side_effect=lambda scene, window, **kw: np.zeros((window.height, window.width), dtype="uint8")):
            window = self.scene.crop(30, 60, 60)
            summary = self.runner.run_scene(self.scene, self.cfg, self.dir / "out", window=window,
                                            methods=["cloudsen12", "omnicloudmask"], log=lambda *a: None)
        cs, om = summary["methods"]["cloudsen12"], summary["methods"]["omnicloudmask"]
        self.assertEqual(cs["class_pixels"]["thin cloud"], 60 * 60)
        self.assertEqual(cs["retained_pixels"], 0)
        self.assertEqual(om["retained_pixels"], 60 * 60)
        import rasterio
        with rasterio.open(cs["files"]["classes"]) as src:
            self.assertEqual((src.width, src.height), (60, 60))
            self.assertEqual(src.transform, self.scene.window_transform(window))
            self.assertEqual(src.tags()["legend"], self.runner.LEGEND_CLASSES)
        self.assertFalse(list((self.dir / "out").glob("*.partial.tif")))

    def test_failed_method_leaves_no_partial_file(self):
        with patch("s2gcs.masks.omnicloudmask.classify", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.runner.run_scene(self.scene, self.cfg, self.dir / "out", methods=["omnicloudmask"],
                                      log=lambda *a: None)
        self.assertEqual(list((self.dir / "out").glob("*.tif")), [])

    def test_figure(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("matplotlib no está instalado")
        matplotlib.use("Agg")
        from s2gcs.masks.report import comparison_figure
        with patch("s2gcs.masks.omnicloudmask.classify",
                   side_effect=lambda scene, window, **kw: np.zeros((window.height, window.width), dtype="uint8")):
            summary = self.runner.run_scene(self.scene, self.cfg, self.dir / "out",
                                            methods=["scl", "omnicloudmask"], log=lambda *a: None)
        png = comparison_figure(self.scene, summary, self.dir / "fig.png", max_side=60)
        self.assertTrue(Path(png).stat().st_size > 1000)


@unittest.skipUnless(HAS_RASTERIO, "rasterio no está instalado")
class ArchiveTests(unittest.TestCase):
    def test_round_trip_through_gcs(self):
        from s2gcs.masks.archive import fetch_scene
        base = Path(tempfile.mkdtemp())
        files = support.make_scene_files(base / "scene")
        client = support.FakeClient()
        gcs.upload_scene(client, support.GCS_ROOT, files, product_id=support.PRODUCT,
                         acquisition=support.ACQUISITION, geometry=None, source="earth-search", workers=2,
                         chunk_mib=1, attempts=2, describe=support.fake_describe)
        _, prefix = gcs.scene_location(support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")
        record = fetch_scene(client, f"gs://bucket/{prefix}/manifest.json", base / "fetched")
        loaded = json.loads(record.read_text())
        self.assertEqual(sorted(loaded["bands"]), sorted(support.BANDS))
        for band, info in loaded["bands"].items():
            self.assertEqual(Path(info["file"]).read_bytes(), (base / "scene" / f"{band}.tif").read_bytes())
        self.assertEqual(loaded["product_id"], support.PRODUCT)
        fetch_scene(client, f"gs://bucket/{prefix}/manifest.json", base / "fetched")

    def test_corrupt_object_is_rejected(self):
        from s2gcs.masks.archive import fetch_scene
        base = Path(tempfile.mkdtemp())
        files = support.make_scene_files(base / "scene")
        client = support.FakeClient()
        gcs.upload_scene(client, support.GCS_ROOT, files, product_id=support.PRODUCT,
                         acquisition=support.ACQUISITION, geometry=None, source="earth-search", workers=2,
                         chunk_mib=1, attempts=2, describe=support.fake_describe)
        _, prefix = gcs.scene_location(support.GCS_ROOT, support.PRODUCT, support.ACQUISITION, "earth-search")
        client.bucket("bucket").objects[f"{prefix}/B04.tif"].content = b"corrupt"
        with self.assertRaises(ValueError):
            fetch_scene(client, f"gs://bucket/{prefix}/manifest.json", base / "fetched")


class MaskConfigTests(unittest.TestCase):
    def test_shipped_values_are_valid(self):
        settings = validate(load_settings(support.ROOT / "config" / "config.toml"))
        self.assertEqual(settings.masks.methods, ["scl", "cloudsen12", "omnicloudmask"])

    def test_invalid_values(self):
        settings = load_settings(support.ROOT / "config" / "config.toml")
        bad = [dict(methods=["fmask"]), dict(device="tpu"), dict(omnicloudmask_nir="B05"),
               dict(cloudsen12_window=1000), dict(cloudsen12_stride=10), dict(cloudsen12_stride=600),
               dict(cloudsen12_resampling="cubic"),
               dict(omnicloudmask_overlap=1000), dict(scl_profiles={"x": [12]}), dict(scl_profiles={}),
               dict(scl_profiles={"Bad Name": [8]}), dict(scl_profiles={"x": []}), dict(scl_profiles={"x": "8,9"})]
        for changes in bad:
            with self.subTest(changes=changes):
                masks = dataclasses.replace(settings.masks, **changes)
                with self.assertRaises(ConfigError):
                    validate(dataclasses.replace(settings, masks=masks))


if __name__ == "__main__":
    unittest.main()
