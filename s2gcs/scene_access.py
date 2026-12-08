"""Cómo se ubican y se leen las escenas del archivo de GCS. Compartido por las verificaciones, vistas previas, recortes y el clasificador."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import split_gcs_root

# Clases SCL excluidas: sin datos, saturado, sombra de nube, nube media, nube alta, cirro
EXCLUDE_SCL = (0, 1, 3, 8, 9, 10)

# Nombres de banda de las muestras minnbr de GEE y el archivo de escena de cada una. nir es B08, como en M1.
BAND_FILES = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08", "swir1": "B11", "swir2": "B12"}


def reflectance(dn, calibration, shift: float = 0.0):
    """Reflectancia x 100 a partir de los valores crudos y la escala y el desplazamiento del manifiesto, nunca menor que 0."""
    value = np.asarray(dn).astype("float32") * float(calibration["scale"]) + float(calibration["offset"])
    return np.maximum(value * 100 + shift, 0)


OFFSET_DN = 700        # el DN del percentil 1 de B04: con el offset de +1000 no baja de ~1000; sin él, la vegetación y el agua quedan muy por debajo
_offset_state: dict = {}


def has_boa_offset(path: str):
    """True si los valores de un archivo de banda todavía traen el offset de +1000 (los píxeles oscuros de B04 no bajan de
    ~1000); False si ya se restó (la vegetación y el agua dan DN de unos cientos); None si no se puede saber. Lee una
    vista reducida del archivo, no la banda completa."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        scale = max(src.width, src.height) / 512
        shape = (max(1, int(src.height / max(scale, 1))), max(1, int(src.width / max(scale, 1))))
        data = src.read(1, out_shape=shape, resampling=Resampling.nearest)
    valid = data[data > 0]
    if valid.size < 1000:
        return None
    return bool(np.percentile(valid, 1) >= OFFSET_DN)


def corrected_calibration(base: str, calibration: dict) -> dict:
    """La calibración del manifiesto con el offset corregido según los datos de la escena: algunas escenas guardan
    offset = -0,1 aunque el archivo ya trae el offset restado, y entonces salen 10 puntos más bajas que en GEE. Si no se
    puede saber, se deja la del manifiesto. base es la carpeta de la escena (ruta GDAL o local)."""
    if base not in _offset_state:
        try:
            _offset_state[base] = has_boa_offset(f"{base}/B04.tif")
        except Exception:
            _offset_state[base] = None
    state = _offset_state[base]
    if state is None:
        return calibration
    fixed = {}
    for band, cal in calibration.items():
        offset = float(cal.get("offset", 0.0))
        fixed[band] = dict(cal, offset=(offset if offset != 0 else -0.1) if state else 0.0)
    return fixed


def quantize(value):
    """Reflectancia x 100 truncada a enteros de 0 a 255, como el byte x0.01 de los mosaicos de M1.
    El entrenamiento usa las bandas así; si no se trunca, el agua (SWIR2 < 1 %) da un NBR distinto de 1."""
    return np.clip(np.floor(np.asarray(value) + 1e-3), 0, 255).astype("float32")


def access_token(client) -> str:
    from google.auth.transport.requests import Request
    credentials = client._credentials
    if not credentials.valid:
        credentials.refresh(Request())
    return credentials.token


class SceneArchive:
    """Rutas, calibración y configuración de GDAL de las escenas bajo una raíz de GCS. Una escena es una fila de month_scenes."""

    def __init__(self, client, root: str):
        self.client = client
        self.bucket, self.base = split_gcs_root(root)
        self._calibration = {}

    def folder(self, scene: dict) -> str:
        """Carpeta de objetos de la escena dentro del bucket."""
        return "/".join(filter(None, (self.base, scene["tile"], scene["day"], scene["source"], scene["level"],
                                      scene["product"])))

    def manifest_url(self, scene: dict) -> str:
        return f"gs://{self.bucket}/{self.folder(scene)}/manifest.json"

    def path(self, scene: dict) -> str:
        """Ruta GDAL de la carpeta de la escena. Agregue /<banda>.tif para abrir una banda."""
        return f"/vsigs/{self.bucket}/{self.folder(scene)}"

    def calibration(self, scene: dict) -> dict:
        """Escala y desplazamiento por archivo de banda, leídos una vez por escena."""
        key = scene["product"]
        if key not in self._calibration:
            blob = self.client.bucket(self.bucket).blob(f"{self.folder(scene)}/manifest.json")
            self._calibration[key] = json.loads(blob.download_as_bytes(timeout=60))["calibration"]
        return self._calibration[key]

    def download(self, scene: dict, folder, *, workers: int = 6, attempts: int = 3) -> Path:
        """Baja a folder los archivos de la escena que usa la clasificación (las seis bandas y SCL) y devuelve la
        carpeta. Sirve para leer de disco, sin que GDAL tenga que entrar a GCS."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        bucket = self.client.bucket(self.bucket)

        def fetch(band):
            name = f"{self.folder(scene)}/{band}.tif"
            for attempt in range(attempts):
                blob = bucket.get_blob(name)
                if blob is None:
                    raise FileNotFoundError(f"Falta gs://{self.bucket}/{name}")
                try:
                    blob.download_to_filename(str(folder / f"{band}.tif"), timeout=600)
                    return
                except Exception:
                    if attempt == attempts - 1:
                        raise
                    time.sleep(2 ** attempt)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fetch, [*BAND_FILES.values(), "SCL"]))
        return folder

    def read_env(self):
        """Entorno de rasterio que deja a GDAL leer los archivos de escena con las credenciales del cliente."""
        import rasterio
        return rasterio.Env(GS_ACCESS_TOKEN=access_token(self.client), GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
