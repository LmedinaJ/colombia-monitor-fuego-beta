"""Lo que hay disponible: escenas archivadas y compuestos publicados por mes, y la huella de cada tile."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from ..masks.select import complete_scenes
from .publish import TILE_FOLDER, chunk_location
from .fetch import published_tiles, tile_box

MANIFEST = re.compile(r"/(\d{4})_(\d{2})/" + re.escape(TILE_FOLDER) + r"/manifest_([0-9A-Z]{5})\.json$")


def composite_months(client, output_root: str, method: str) -> dict:
    """{AAAA-MM: conjunto de tiles} con un compuesto publicado. Solo se leen los nombres de los objetos."""
    bucket, prefix = chunk_location(output_root, method, "2000-01")
    root = prefix.rsplit("/", 2)[0] + "/"
    found = {}
    for blob in client.list_blobs(bucket, prefix=root, page_size=1000, timeout=60):
        match = MANIFEST.search(blob.name)
        if match:
            found.setdefault(f"{match.group(1)}-{match.group(2)}", set()).add(match.group(3))
    return found


class Catalog:
    """Meses con escenas o compuestos, y qué tiles necesita una región en cada mes."""

    def __init__(self, client, settings, source: str = "earth-search"):
        self.client, self.settings, self.source = client, settings, source
        self.scenes, self.composites, self._footprints = [], {}, {}
        self._tile_manifests = {}

    def refresh(self, log=print):
        log("Leyendo mosaicos mensuales de teselas en GCS…")
        cfg = self.settings.mosaic
        self.composites = composite_months(self.client, cfg.output_root, cfg.method)
        try:
            self.scenes = complete_scenes(self.client, self.settings.gcs.root, source=self.source)
        except Exception as exc:
            if not self.composites:
                raise
            self.scenes = []
            log(f"Archivo de adquisiciones no disponible ({type(exc).__name__}); se usan los mosaicos existentes.")
        self._footprints = {}
        self._tile_manifests = {}
        log(f"{len(self.scenes):,} escenas completas · {len(self.composites)} meses con compuestos")

    def archive_months(self) -> dict:
        """{AAAA-MM: (escenas, tiles)} de las escenas completas en el archivo."""
        found = {}
        for scene in self.scenes:
            scenes, tiles = found.get(scene["day"][:7], (0, set()))
            found[scene["day"][:7]] = (scenes + 1, tiles | {scene["tile"]})
        return found

    def tile_manifests(self, month):
        """Guarda en caché las versiones de entrada durante esta sesión; actualizar las invalida."""
        if month not in self._tile_manifests:
            cfg = self.settings.mosaic
            self._tile_manifests[month] = published_tiles(self.client, cfg.output_root, cfg.method, month)
        return self._tile_manifests[month]

    def months(self) -> list:
        return sorted(set(self.archive_months()) | set(self.composites), reverse=True)

    def years(self) -> list:
        return sorted({month[:4] for month in self.months()}, reverse=True)

    def months_of(self, year: str) -> list:
        return [month for month in self.months() if month.startswith(year)]

    def label(self, month: str) -> str:
        scenes, tiles = self.archive_months().get(month, (0, set()))
        built = len(self.composites.get(month, ()))
        if not scenes:
            return f"{month} · {built} compuestas"
        return f"{month} · {scenes:,} escenas en {len(tiles)} teselas · {built} compuestas"

    def footprints(self, month: str) -> dict:
        """Prefiere los límites de los tiles mensuales; las huellas de adquisición solo completan los tiles sin construir."""
        if month not in self._footprints:
            from shapely.geometry import shape
            footprints = {tile: tile_box(manifest) for tile, manifest in self.tile_manifests(month).items()}
            first = {}
            for scene in self.scenes:
                if scene["day"].startswith(month) and scene["tile"] not in footprints:
                    first.setdefault(scene["tile"], scene)

            def read(scene):
                parts = urlsplit(scene["manifest"])
                blob = self.client.bucket(parts.netloc).get_blob(parts.path.lstrip("/"))
                geometry = json.loads(blob.download_as_bytes(timeout=60)).get("geometry") if blob else None
                return scene["tile"], shape(geometry) if geometry else None

            with ThreadPoolExecutor(max_workers=8) as pool:
                footprints.update(pool.map(read, first.values()))
            self._footprints[month] = footprints
        return self._footprints[month]

    def tiles_for(self, geometry, month: str) -> list:
        """Tiles del mes que se traslapan con una región (EPSG:4326)."""
        footprints = self.footprints(month)
        hit = [tile for tile, shape_ in sorted(footprints.items())
               if shape_ is not None and shape_.intersects(geometry) and shape_.intersection(geometry).area > 0]
        if footprints and not hit and all(shape_ is None for shape_ in footprints.values()):
            raise ValueError("Las escenas del archivo no guardan su huella; no se puede saber qué teselas necesita la región.")
        return hit
