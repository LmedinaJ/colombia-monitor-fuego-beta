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
