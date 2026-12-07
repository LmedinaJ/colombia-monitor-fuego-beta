"""Simulaciones compartidas por las pruebas. Al importar este módulo se agrega el paquete a sys.path."""
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from google.api_core.exceptions import PreconditionFailed  # noqa: E402

BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "SCL")
GCS_ROOT = "gs://bucket/base/path"
PRODUCT = "S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850.SAFE"
ACQUISITION = "2026-01-05T15:41:35.708000Z"
_generation = itertools.count(1000)


class FakeBlob:
    def __init__(self, bucket, name, chunk_size=None):
        self.bucket, self.name, self.chunk_size = bucket, name, chunk_size
        self.metadata, self.content, self.size, self.generation = None, None, None, None

    def download_as_bytes(self, **kwargs):
        return self.content

    def download_to_filename(self, filename, **kwargs):
        Path(filename).write_bytes(self.content)

    def delete(self, **kwargs):
        self.bucket.objects.pop(self.name, None)

    def upload_from_filename(self, filename, **kwargs):
        self.upload_from_string(Path(filename).read_bytes(), **kwargs)

    def upload_from_string(self, content, **kwargs):
        match = kwargs.get("if_generation_match")
        self.bucket.hook(self.name, "before")
        existing = self.bucket.objects.get(self.name)
        if match is not None and ((match == 0 and existing is not None)
                                  or (match != 0 and (existing is None or existing.generation != match))):
            raise PreconditionFailed("precondition")
        self.content, self.size, self.generation = content, len(content), next(_generation)
        self.bucket.objects[self.name] = self
        self.bucket.order.append(self.name)
        self.bucket.hook(self.name, "after")


class FakeBucket:
    def __init__(self, name="bucket"):
        self.name, self.objects, self.order = name, {}, []
        self.hooks = []

    def hook(self, name, phase):
        for callback in self.hooks:
            callback(name, phase)

    def blob(self, name, chunk_size=None, generation=None):
        if generation is not None and name in self.objects:
            return self.objects[name]
        return FakeBlob(self, name, chunk_size)

    def get_blob(self, name, **kwargs):
        return self.objects.get(name)

    def list_blobs(self, prefix="", **kwargs):
        return [blob for name, blob in sorted(self.objects.items()) if name.startswith(prefix)]


class FakeClient:
    def __init__(self):
        self.buckets = {}

    def bucket(self, name):
        return self.buckets.setdefault(name, FakeBucket(name))

    def list_blobs(self, bucket_name, prefix="", **kwargs):
        return self.bucket(bucket_name).list_blobs(prefix=prefix)

    def close(self):
        pass


def fake_describe(path):
    return dict(crs="EPSG:32617", transform=[10, 0, 0, 0, -10, 0], shape=[2, 2], count=1,
                dtypes=["uint16"], descriptions=[None], nodata=[0])


def make_scene_files(folder):
    """Trece archivos pequeños en un SceneFiles."""
    from s2gcs.download import SceneFiles
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for number, band in enumerate(BANDS, 1):
        path = folder / f"{band}.tif"
        path.write_bytes(bytes([number]) * (100 * number))
        paths[band] = (path, 1)
    calibration = {band: {"scale": 0.0001, "offset": 0.0} for band in BANDS[:-1]}
    return SceneFiles(folder=folder, paths=paths, calibration=calibration)


def fake_assets(base_url):
    return {band: SimpleNamespace(href=f"{base_url}/{band}.tif") for band in BANDS}
