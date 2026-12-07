import tempfile
import unittest
from pathlib import Path

import support  # noqa: F401
from s2gcs.config import ConfigError, load_settings, override, split_gcs_root, validate
from s2gcs.tiles import normalize_tiles, read_tile_file, resolve_tiles, tile_of

CONFIG = support.ROOT / "config" / "config.toml"


class ConfigTests(unittest.TestCase):
    def write(self, text):
        folder = Path(tempfile.mkdtemp())
        path = folder / "config.toml"
        path.write_text(text)
        return path

    def test_shipped_config_is_valid(self):
        settings = validate(load_settings(CONFIG))
        self.assertEqual(settings.run.scene_workers, 3)
        self.assertEqual(settings.gcs.chunk_mib, 16)
        self.assertEqual(settings.search.sources, ["earth-search"])

    def test_unknown_option_is_rejected(self):
        with self.assertRaises(ConfigError):
            load_settings(self.write("[run]\nscene_worker = 2\n"))

    def test_unknown_section_is_rejected(self):
        with self.assertRaises(ConfigError):
            load_settings(self.write("[runs]\nscene_workers = 2\n"))

    def test_wrong_type_is_rejected(self):
        settings = load_settings(self.write('[run]\nscene_workers = "3"\n'))
        with self.assertRaises(ConfigError):
            validate(settings)

    def test_bool_is_not_an_int(self):
        settings = load_settings(self.write("[run]\nscene_workers = true\n"))
        with self.assertRaises(ConfigError):
            validate(settings)

    def test_ranges(self):
        for text in ("[run]\nscene_workers = 9\n", "[download]\nworkers = 0\n", "[gcs]\nchunk_mib = 200\n",
                     "[gcs]\nupload_workers = 17\n", '[search]\nstart_date = "2026-02-01"\nend_date = "2026-01-01"\n',
                     '[search]\nsources = ["sentinelhub"]\n', '[gcs]\nroot = "bucket/path"\n'):
            with self.subTest(text=text):
                with self.assertRaises(ConfigError):
                    validate(load_settings(self.write(text)))

    def test_override_skips_none(self):
        settings = load_settings(CONFIG)
        updated = override(settings, {"run.scene_workers": 2, "gcs.chunk_mib": None})
        self.assertEqual(updated.run.scene_workers, 2)
        self.assertEqual(updated.gcs.chunk_mib, 16)
        self.assertEqual(settings.run.scene_workers, 3)

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            load_settings("/nonexistent/config.toml")

    def test_split_root(self):
        self.assertEqual(split_gcs_root("gs://bucket/a/b/"), ("bucket", "a/b"))
        self.assertEqual(split_gcs_root("gs://bucket"), ("bucket", ""))
        with self.assertRaises(ConfigError):
            split_gcs_root("gs://bucket/a?x=1")


class TileTests(unittest.TestCase):
    def test_default_list(self):
        settings = load_settings(CONFIG)
        tiles = resolve_tiles(settings.search)
        self.assertEqual(len(tiles), 167)
        self.assertIn("19NDE", tiles)

    def test_explicit_tiles_win(self):
        settings = override(load_settings(CONFIG), {"search.tiles": ["t19nde", "19NDE", "18NUG"]})
        self.assertEqual(resolve_tiles(settings.search), ["19NDE", "18NUG"])

    def test_invalid_tile(self):
        with self.assertRaises(ValueError):
            normalize_tiles(["19XXX1"])
        with self.assertRaises(ValueError):
            normalize_tiles([])

    def test_tile_file(self):
        folder = Path(tempfile.mkdtemp())
        path = folder / "tiles.txt"
        path.write_text("19NDE\n18NUG\n")
        self.assertEqual(read_tile_file(path), ["19NDE", "18NUG"])

    def test_tile_of_product(self):
        self.assertEqual(tile_of(support.PRODUCT), "17NRG")
        self.assertEqual(tile_of("S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850"), "17NRG")
        self.assertIsNone(tile_of("not-a-product"))


if __name__ == "__main__":
    unittest.main()
