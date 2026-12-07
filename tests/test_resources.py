import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from threading import Event, enumerate as threads
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2gcs.resources import CpuUsage, configure_gdal_cache, gpu_usage, resource_monitor, system_ram


class ResourceTests(unittest.TestCase):
    def test_cpu_uses_interval_deltas_without_double_counting_guests(self):
        samples = ["cpu 100 0 0 100 10 0 0 0 20 0\n",
                   "cpu 150 0 0 140 20 0 0 0 30 0\n",
                   "cpu 225 0 0 165 20 0 0 0 45 0\n"]
        with patch("s2gcs.resources.Path.read_text", side_effect=samples), \
                patch("s2gcs.resources.time.sleep"):
            usage = CpuUsage()
            self.assertEqual(usage(), "CPU sistema 50.0%")
            self.assertEqual(usage(), "CPU sistema 75.0%")

    def test_missing_or_invalid_cpu_counters_do_not_abort(self):
        for data in ("", "cpu0 1 2 3 4", "cpu invalid 2 3 4"):
            with self.subTest(data=data), patch("s2gcs.resources.Path.read_text", return_value=data):
                self.assertIn("no disponible", CpuUsage()())
        with patch("s2gcs.resources.Path.read_text", side_effect=FileNotFoundError()):
            self.assertIn("no disponible", CpuUsage()())
        with patch("s2gcs.resources.Path.read_text", return_value="cpu 100 0 0 100\n"), \
                patch("s2gcs.resources.time.sleep"):
            self.assertIn("midiendo", CpuUsage()())

    def test_gpu_devices_and_unsupported_counters(self):
        output = "0, Tesla T4, 37, 2048, 15360\n1, NVIDIA A100, [N/A], [N/A], [N/A]\n"
        with patch("s2gcs.resources.subprocess.run", return_value=SimpleNamespace(stdout=output)):
            text = gpu_usage("nvidia-smi")
        self.assertIn("GPU 0 Tesla T4: uso 37% · VRAM 2.00/15.00 GiB", text)
        self.assertIn("GPU 1 NVIDIA A100: uso no disponible · VRAM no disponible", text)

    def test_unavailable_gpu_does_not_abort(self):
        with patch("s2gcs.resources.subprocess.run") as run:
            self.assertIn("no disponible", gpu_usage(None))
            run.assert_not_called()
        for failure in (FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 3),
                        subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.subTest(failure=failure), patch("s2gcs.resources.subprocess.run", side_effect=failure):
                self.assertIn("no disponibles", gpu_usage("nvidia-smi"))
        with patch("s2gcs.resources.subprocess.run", return_value=SimpleNamespace(stdout="unexpected output")):
            self.assertIn("no disponibles", gpu_usage("nvidia-smi"))

    def test_ram_uses_available_memory(self):
        with patch("s2gcs.resources.Path.read_text", return_value="MemTotal: 8388608 kB\nMemAvailable: 6291456 kB\n"):
            self.assertEqual(system_ram(), "RAM sistema 2.0/8.0 GiB")
        with patch("s2gcs.resources.Path.read_text", side_effect=FileNotFoundError()):
            self.assertIn("no disponible", system_ram())

    def test_periodic_prints_and_cleanup_when_work_fails(self):
        sampled = Event()

        def gpu(_):
            sampled.set()
            return "GPU: test"

        with patch("s2gcs.resources.shutil.which", return_value=None), \
                patch("s2gcs.resources.CpuUsage", return_value=lambda: "CPU sistema 25.0%"), \
                patch("s2gcs.resources.system_ram", return_value="RAM test"), \
                patch("s2gcs.resources.gpu_usage", side_effect=gpu), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(RuntimeError, "work failed"):
                with resource_monitor(interval=0.01):
                    sampled.clear()
                    self.assertTrue(sampled.wait(2), "periodic resource print did not run")
                    raise RuntimeError("work failed")
        for label in ("inicio", "en curso", "fin"):
            self.assertIn(f"Recursos ({label})", output.getvalue())
        self.assertIn("CPU sistema 25.0% | RAM test | GPU: test", output.getvalue())
        self.assertFalse(any(t.name == "mosaic-resources" for t in threads()))


class GdalCacheTests(unittest.TestCase):
    def sysconf(self, gigabytes):
        return lambda name: 4096 if name == "SC_PAGE_SIZE" else gigabytes * 2 ** 30 // 4096

    def test_a_quarter_of_the_ram_up_to_four_gigabytes(self):
        for gigabytes, expected in ((8, 2048), (12.7, 3250), (176, 16384)):
            with self.subTest(ram=gigabytes):
                with patch.dict("os.environ", clear=False) as env, patch("s2gcs.resources.os.sysconf",
                                                                        side_effect=self.sysconf(gigabytes)):
                    env.pop("GDAL_CACHE_MAX", None)
                    megabytes = configure_gdal_cache()
                    self.assertAlmostEqual(megabytes, expected, delta=2)
                    self.assertEqual(env["GDAL_CACHE_MAX"], str(megabytes))

    def test_a_value_set_by_the_user_is_left_alone(self):
        with patch.dict("os.environ", {"GDAL_CACHE_MAX": "512"}):
            self.assertIsNone(configure_gdal_cache())
            import os
            self.assertEqual(os.environ["GDAL_CACHE_MAX"], "512")

    def test_without_sysconf_nothing_is_set(self):
        with patch.dict("os.environ", clear=False) as env, patch("s2gcs.resources.os.sysconf", side_effect=ValueError):
            env.pop("GDAL_CACHE_MAX", None)
            self.assertIsNone(configure_gdal_cache())
            self.assertNotIn("GDAL_CACHE_MAX", env)


if __name__ == "__main__":
    unittest.main()
