import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import support
from s2gcs import download


class Handler(BaseHTTPRequestHandler):
    plan = {}
    hits = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        name = self.path.lstrip("/")
        count = self.hits[name] = self.hits.get(name, 0) + 1
        steps = self.plan.get(name, [])
        action = steps[count - 1] if count <= len(steps) else "ok"
        body = (name.encode() or b"x") * 500
        if action in (404, 403, 503, 429):
            self.send_response(action)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[:len(body) // 2] if action == "short" else body)


class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Handler.plan, Handler.hits = {}, {}
        self.folder = Path(tempfile.mkdtemp())
        sleep = patch("s2gcs.download.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def fetch(self, name, **kwargs):
        return download.fetch_file(f"{self.url}/{name}", self.folder / name, attempts=3,
                                   check=lambda path: None, **kwargs)

    def test_plain_download(self):
        result = self.fetch("B02.tif")
        self.assertEqual(result["bytes"], len(b"B02.tif") * 500)
        self.assertFalse(result["cached"])
        self.assertTrue((self.folder / "B02.tif").exists())
        self.assertEqual(list(self.folder.glob("*.partial.tif")), [])

    def test_server_errors_are_retried(self):
        Handler.plan = {"B03.tif": [503, 429]}
        self.fetch("B03.tif")
        self.assertEqual(Handler.hits["B03.tif"], 3)

    def test_truncated_body_is_retried(self):
        Handler.plan = {"B04.tif": ["short"]}
        self.fetch("B04.tif")
        self.assertEqual(Handler.hits["B04.tif"], 2)
        self.assertEqual((self.folder / "B04.tif").stat().st_size, len(b"B04.tif") * 500)

    def test_missing_file_is_not_retried(self):
        Handler.plan = {"B05.tif": [404]}
        with self.assertRaises(download.DownloadError):
            self.fetch("B05.tif")
        self.assertEqual(Handler.hits["B05.tif"], 1)
        self.assertFalse((self.folder / "B05.tif").exists())

    def test_gives_up_after_the_attempts(self):
        Handler.plan = {"B06.tif": [503, 503, 503, 503]}
        with self.assertRaises(download.DownloadError):
            self.fetch("B06.tif")
        self.assertEqual(Handler.hits["B06.tif"], 3)
        self.assertEqual(list(self.folder.glob("*.partial.tif")), [])

    def test_invalid_raster_is_not_kept(self):
        def reject(path):
            raise ValueError("invalid")
        with self.assertRaises(ValueError):
            download.fetch_file(f"{self.url}/B07.tif", self.folder / "B07.tif", attempts=3, check=reject)
        self.assertFalse((self.folder / "B07.tif").exists())
        self.assertEqual(list(self.folder.glob("*.partial.tif")), [])

    def test_finished_file_is_reused(self):
        self.fetch("B08.tif")
        result = self.fetch("B08.tif")
        self.assertTrue(result["cached"])
        self.assertEqual(Handler.hits["B08.tif"], 1)

    def test_short_body_without_transport_error(self):
        class Response:
            status_code = 200
            headers = {"Content-Length": "100"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_content(self, size):
                yield b"x" * 50

        class Session:
            def get(self, *args, **kwargs):
                return Response()

        with self.assertRaises(download.DownloadError) as caught:
            download._fetch_once(Session(), "http://x/B01.tif", self.folder / "B01.tif", lambda path: None)
        self.assertTrue(caught.exception.retryable)
        self.assertFalse((self.folder / "B01.tif").exists())

    def test_scene_download(self):
        Handler.plan = {"B11.tif": [503]}
        files, metrics = download.download_scene(
            support.fake_assets(self.url), {"B02": {}}, self.folder / "scene", label="earth-search",
            workers=5, attempts=3, fetch=lambda url, dest, attempts: download.fetch_file(
                url, dest, attempts=attempts, check=lambda path: None))
        self.assertEqual(sorted(files.paths), sorted(support.BANDS))
        self.assertTrue(all(Path(path).exists() for path, _ in files.paths.values()))
        self.assertEqual(metrics["downloaded_layers"], 13)
        self.assertEqual(metrics["output_bytes"], sum(len(f"{band}.tif") * 500 for band in support.BANDS))
        self.assertEqual(metrics["received_bytes"], metrics["output_bytes"])

    def test_scene_download_fails_when_a_band_fails(self):
        Handler.plan = {"B12.tif": [403]}
        with self.assertRaises(download.DownloadError):
            download.download_scene(
                support.fake_assets(self.url), {}, self.folder / "scene", label="earth-search",
                workers=4, attempts=2, fetch=lambda url, dest, attempts: download.fetch_file(
                    url, dest, attempts=attempts, check=lambda path: None))


if __name__ == "__main__":
    unittest.main()
