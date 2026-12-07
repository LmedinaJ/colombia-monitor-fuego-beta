"""Búsqueda en el catálogo Sentinel-2 L2A, emparejamiento de ítems y calibración de bandas."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

from .tiles import COLOMBIA_BOUNDS, tile_of
from .util import parse_time

STAC_URLS = {
    "planetary-computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "earth-search": "https://earth-search.aws.element84.com/v1",
}
COMMON_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "SCL")
SPECTRAL_BANDS = COMMON_BANDS[:-1]
STAC_BANDS = dict(zip(COMMON_BANDS, ("coastal", "blue", "green", "red", "rededge1", "rededge2",
                                     "rededge3", "nir", "nir08", "nir09", "swir16", "swir22", "scl")))
XML_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")


@dataclass
class Scene:
    product_id: str
    acquisition: str
    geometry: dict
    tile: str | None
    source: str
    item: object

    @property
    def key(self) -> str:
        return self.product_id.removesuffix(".SAFE")


def product_uri(item) -> str:
    props = item.properties
    return str(props.get("s2:product_uri") or props.get("s2:product_id") or item.id)


def open_catalog(source: str):
    from pystac_client import Client
    from pystac_client.stac_api_io import StacApiIO
    return Client.open(STAC_URLS[source], stac_io=StacApiIO(timeout=(15, 45), max_retries=3))


def search_interval(start_date: str, end_date: str) -> str:
    start = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    stop = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return f"{start.isoformat()}/{(stop - timedelta(microseconds=1)).isoformat()}"


def _downloadable(item) -> bool:
    """Earth Search mantiene algunos productos en sentinel-2-l2a con enlaces JP2 s3:// que no se pueden obtener por https."""
    blue = item.assets.get("blue")
    return blue is None or not str(blue.href).startswith("s3://")


def search_collections(source: str) -> list[str]:
    return ["sentinel-2-l2a", "sentinel-2-c1-l2a"] if source == "earth-search" else ["sentinel-2-l2a"]


def list_scenes(source: str, start_date: str, end_date: str, tiles, bbox=None) -> list[Scene]:
    """Escenas de los tiles en el intervalo. bbox (oeste, sur, este, norte) acota la búsqueda; por defecto es toda
    Colombia, lo cual es lento para un mes cuando solo se necesitan unos pocos tiles."""
    catalog = open_catalog(source)
    search = catalog.search(collections=search_collections(source), bbox=list(bbox or COLOMBIA_BOUNDS),
                            datetime=search_interval(start_date, end_date), limit=100)
    allowed = set(tiles)
    found = {}
    for item in search.items():
        product = product_uri(item)
        tile = tile_of(product)
        if tile not in allowed:
            continue
        scene = Scene(product_id=product, acquisition=item.properties["datetime"],
                      geometry=item.geometry, tile=tile, source=source, item=item)
        if scene.key in found and (_downloadable(found[scene.key].item) or not _downloadable(item)):
            continue
        found[scene.key] = scene
    return sorted(found.values(), key=lambda scene: (scene.acquisition, scene.product_id))


def find_item(scene: Scene, source: str):
    """Ítem de la misma adquisición en otro catálogo."""
    if scene.source == source:
        return scene.item, "same_product"
    target = parse_time(scene.acquisition)
    span = f"{(target - timedelta(days=1)).isoformat()}/{(target + timedelta(days=1)).isoformat()}"
    items = open_catalog(source).search(collections=search_collections(source), intersects=scene.geometry,
                                        datetime=span, limit=100).items()
    return matching_item(items, scene)


def _item_tile(props: dict) -> str:
    tile = str(props.get("s2:mgrs_tile") or (str(props.get("mgrs:utm_zone", "")).zfill(2)
                                              + str(props.get("mgrs:latitude_band", ""))
                                              + str(props.get("mgrs:grid_square", ""))))
    if len(tile) != 5:
        tile = tile_of(str(props.get("s2:product_uri", ""))) or tile
    return tile


def matching_item(items, scene: Scene):
    if not scene.tile:
        raise ValueError("El producto no tiene tesela MGRS identificable.")
    target = parse_time(scene.acquisition)
    exact, same_acquisition = [], []
    for item in items:
        props = item.properties
        names = {str(props.get(key, "")).removesuffix(".SAFE") for key in ("s2:product_uri", "s2:product_id")}
        if scene.key in names:
            exact.append(item)
            continue
        platform = str(props.get("platform", "")).lower().replace("sentinel-", "s").replace("-", "")
        stamp = props.get("datetime")
        if stamp and _item_tile(props) == scene.tile and platform == scene.key[:3].lower():
            if abs((parse_time(stamp) - target).total_seconds()) <= 2:
                same_acquisition.append(item)
    candidates = exact or same_acquisition
    if not candidates:
        raise LookupError("La misma adquisición no está disponible en este proveedor.")
    candidates.sort(key=lambda item: (str(item.properties.get("s2:generation_time")
                                          or item.properties.get("updated", "")), item.id), reverse=True)
    return candidates[0], "same_product" if exact else "same_acquisition_different_processing"


def band_assets(item, source: str) -> dict:
    assets = {}
    for band in COMMON_BANDS:
        key = band if source == "planetary-computer" else STAC_BANDS[band]
        if key not in item.assets:
            raise ValueError(f"Falta la banda {band} en el producto seleccionado.")
        assets[band] = item.assets[key]
    return assets


def sign_pc_url(url: str, tokens: dict) -> str:
    import requests
    from urllib.parse import urlsplit, urlunsplit
    parts = urlsplit(url)
    if not parts.hostname or not parts.hostname.endswith(".blob.core.windows.net"):
        raise ValueError("El recurso PC no es un Azure Blob compatible.")
    account = parts.hostname.split(".")[0]
    container = parts.path.strip("/").split("/", 1)[0]
    if (account, container) not in tokens:
        endpoint = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{account}/{container}"
        with requests.get(endpoint, timeout=(15, 45)) as response:
            response.raise_for_status()
            tokens[(account, container)] = response.json()["token"]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, tokens[(account, container)], ""))


def _raster_meta(asset) -> dict:
    return (asset.extra_fields.get("raster:bands") or [{}])[0]


def _fill_from_boa_xml(item, source: str, assets: dict, missing: list, tokens: dict) -> int:
    import requests
    metadata_asset = item.assets.get("product-metadata") or item.assets.get("product_metadata")
    if metadata_asset is None:
        raise ValueError("Falta calibración STAC y XML BOA oficial.")
    url = metadata_asset.href
    if source == "planetary-computer":
        url = sign_pc_url(url, tokens)
    with requests.get(url, timeout=60) as response:
        response.raise_for_status()
        content = response.content
    quantification, baseline, offsets = None, None, {}
    for node in ElementTree.fromstring(content).iter():
        name = node.tag.rsplit("}", 1)[-1]
        if name == "BOA_QUANTIFICATION_VALUE":
            quantification = float(node.text)
        elif name == "PROCESSING_BASELINE":
            baseline = float(node.text)
        elif name == "BOA_ADD_OFFSET":
            offsets[int(node.attrib["band_id"])] = float(node.text)
    if not quantification or quantification <= 0:
        raise ValueError("Cuantificación BOA inválida.")
    for band in missing:
        index = XML_BANDS.index(band)
        if index not in offsets and (baseline is None or baseline >= 4):
            raise ValueError(f"Falta BOA_ADD_OFFSET para {band}.")
        assets[band].extra_fields["raster:bands"] = [
            {"scale": 1 / quantification, "offset": offsets.get(index, 0) / quantification}]
    return len(content)


def calibrated_assets(item, source: str):
    """Assets de bandas, calibración por banda y bytes de metadatos leídos."""
    assets = band_assets(item, source)
    tokens = {}
    if source == "planetary-computer":
        for asset in assets.values():
            asset.href = sign_pc_url(asset.href, tokens)
    offset_applied = source == "earth-search" and item.properties.get("earthsearch:boa_offset_applied") is True
    needed = {"scale"} if offset_applied else {"scale", "offset"}
    missing = [band for band in SPECTRAL_BANDS if not needed.issubset(_raster_meta(assets[band]))]
    metadata_bytes = _fill_from_boa_xml(item, source, assets, missing, tokens) if missing else 0
    if offset_applied:
        for band in SPECTRAL_BANDS:
            assets[band].extra_fields["raster:bands"] = [dict(_raster_meta(assets[band]), offset=0.0)]
    calibration = {band: dict(_raster_meta(assets[band])) for band in SPECTRAL_BANDS}
    return assets, calibration, metadata_bytes
