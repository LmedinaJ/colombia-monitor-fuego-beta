import unittest
from unittest.mock import patch

import support  # noqa: F401
import run
from s2gcs.config import ConfigError


class RunTests(unittest.TestCase):
    def settings(self, *flags):
        return run.settings_from(run.parse_args(list(flags)))

    def test_defaults_come_from_the_file(self):
        settings = self.settings()
        self.assertEqual(settings.run.scene_workers, 3)
        self.assertTrue(settings.gcs.enabled)

    def test_flags_override_the_file(self):
        settings = self.settings("--scene-workers", "2", "--upload-workers", "8", "--chunk-mib", "32",
                                 "--start-date", "2026-03-01", "--end-date", "2026-03-08",
                                 "--no-all-scenes", "--max-scenes", "5", "--no-save-to-gcs", "--plot-scl",
                                 "--tiles", "19NDE", "--no-cleanup")
        self.assertEqual((settings.run.scene_workers, settings.gcs.upload_workers, settings.gcs.chunk_mib),
                         (2, 8, 32))
        self.assertEqual((settings.search.start_date, settings.search.end_date), ("2026-03-01", "2026-03-08"))
        self.assertFalse(settings.run.all_scenes)
        self.assertEqual(settings.run.max_scenes, 5)
        self.assertFalse(settings.gcs.enabled)
        self.assertTrue(settings.preview.enabled)
        self.assertEqual(settings.search.tiles, ["19NDE"])
        self.assertFalse(settings.run.cleanup_after_upload)

    def test_invalid_flag_value(self):
        with self.assertRaises(ConfigError):
            self.settings("--scene-workers", "9")

    def test_main_stops_on_invalid_settings(self):
        with self.assertRaises(SystemExit) as stop:
            run.main(["--scene-workers", "9"])
        self.assertEqual(stop.exception.code, 2)

    def test_main_runs_the_pipeline(self):
        with patch("s2gcs.app.execute", return_value={"ok": True}) as execute, \
                patch("s2gcs.deps.install_dependencies") as install:
            result = run.main(["--scene-workers", "2"])
        self.assertEqual(result, {"ok": True})
        self.assertEqual(execute.call_args.args[0].run.scene_workers, 2)
        install.assert_called_once()


if __name__ == "__main__":
    unittest.main()
