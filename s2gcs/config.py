"""Configuración del pipeline leída de un archivo TOML."""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError as exc:
        raise SystemExit("Python anterior a 3.11 necesita: pip install tomli") from exc

SOURCES = ("earth-search", "planetary-computer")


class ConfigError(ValueError):
    pass


@dataclass
class SearchConfig:
    start_date: str = "2026-01-01"
    end_date: str = "2026-02-01"
    sources: list = field(default_factory=lambda: ["earth-search"])
    tiles: list = field(default_factory=list)
    tiles_file: str = ""


@dataclass
class RunConfig:
    output_dir: str = "/content/sentinel2_source_comparison"
    all_scenes: bool = True
    max_scenes: int = 2
    pending_only: bool = True
    scene_workers: int = 3
    cleanup_after_upload: bool = True
    install_dependencies: bool = True


@dataclass
class DownloadConfig:
    workers: int = 13
    attempts: int = 3


@dataclass
class GcsConfig:
    enabled: bool = True
    root: str = ("gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/"
                 "LIBRARY_IMAGES/SENTINEL2/MONTHLY/SINGLE_MOSAICS")
    project: str = "mapbiomas-fire-485203"
    upload_workers: int = 6
    chunk_mib: int = 16
    attempts: int = 6
    report_every_s: int = 120


@dataclass
class PreviewConfig:
    enabled: bool = False
    show: bool = True
    max_scenes: int = 5
    max_side: int = 1000


@dataclass
class MaskConfig:
    methods: list = field(default_factory=lambda: ["scl", "cloudsen12", "omnicloudmask"])
    output_dir: str = "/content/sentinel2_masks"
    weights_dir: str = "/content/cloud_models"
    device: str = "auto"
    scl_profiles: dict = field(default_factory=lambda: {
        "default": [0, 1, 3, 8, 9, 10], "clouds": [8, 9], "clouds_cirrus": [8, 9, 10]})
    cloudsen12_resampling: str = "nearest"
    cloudsen12_window: int = 510
    cloudsen12_stride: int = 330
    omnicloudmask_nir: str = "B8A"
    omnicloudmask_resampling: str = "bilinear"
    omnicloudmask_patch: int = 1000
    omnicloudmask_overlap: int = 300
    omnicloudmask_version: float = 4.0


from .mosaic.bands import DEFAULT_BANDS, resolve_bands

MOSAIC_METHODS = ("minnbr", "median")
MOSAIC_WARPS = ("gdal", "index")
MOSAIC_COMPRESSION = ("deflate", "lzw", "zstd")


@dataclass
class MosaicConfig:
    method: str = "minnbr"
    mask_classes: list = field(default_factory=lambda: [8, 9])
    bands: list = field(default_factory=lambda: list(DEFAULT_BANDS))
    warp: str = "gdal"
    country: str = "colombia"
    output_root: str = ("gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/"
                        "LIBRARY_IMAGES/SENTINEL2/MONTHLY")
    work_dir: str = "/content/mosaic_work"
    window: int = 1024
    workers: int = 0
    compression: str = "deflate"
    download_workers: int = 6
    regions: str = "16s0_U649udFVTXGRwHHjsHbHFv3WKD98"


SECTIONS = {
    "search": SearchConfig,
    "run": RunConfig,
    "download": DownloadConfig,
    "gcs": GcsConfig,
    "preview": PreviewConfig,
    "masks": MaskConfig,
    "mosaic": MosaicConfig,
}


@dataclass
class Settings:
    search: SearchConfig = field(default_factory=SearchConfig)
    run: RunConfig = field(default_factory=RunConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    gcs: GcsConfig = field(default_factory=GcsConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    masks: MaskConfig = field(default_factory=MaskConfig)
    mosaic: MosaicConfig = field(default_factory=MosaicConfig)


def split_gcs_root(root: str) -> tuple[str, str]:
    parts = urlsplit(root)
    if parts.scheme != "gs" or not parts.netloc or parts.query or parts.fragment:
        raise ConfigError("gcs.root debe ser gs://bucket/prefijo, sin parámetros.")
    return parts.netloc, parts.path.strip("/")


def load_settings(path) -> Settings:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"No existe el archivo de configuración: {path}")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    unknown = set(data) - set(SECTIONS)
    if unknown:
        raise ConfigError(f"Secciones desconocidas: {sorted(unknown)}")
    sections = {}
    for name, cls in SECTIONS.items():
        values = data.get(name, {})
        known = {item.name for item in dataclasses.fields(cls)}
        if set(values) - known:
            raise ConfigError(f"[{name}] opciones desconocidas: {sorted(set(values) - known)}")
        sections[name] = cls(**values)
    return Settings(**sections)


def override(settings: Settings, values: dict) -> Settings:
    """Aplica pares {'sección.clave': valor}, saltando los None."""
    for dotted, value in values.items():
        if value is None:
            continue
        section, key = dotted.split(".")
        updated = dataclasses.replace(getattr(settings, section), **{key: value})
        settings = dataclasses.replace(settings, **{section: updated})
    return settings


def _check_types(name: str, section) -> list[str]:
    errors = []
    for item in dataclasses.fields(section):
        value = getattr(section, item.name)
        default = item.default if item.default is not dataclasses.MISSING else item.default_factory()
        expected = type(default)
        if expected is float and isinstance(value, int) and not isinstance(value, bool):
            continue
        wrong = (not isinstance(value, expected)) or (expected is int and isinstance(value, bool))
        if wrong:
            errors.append(f"{name}.{item.name} debe ser {expected.__name__}")
    return errors


def parse_scl_profiles(values) -> dict:
    """['clouds=8,9', 'cirrus=10'] to {'clouds': [8, 9], 'cirrus': [10]}."""
    profiles = {}
    for value in values:
        name, _, codes = str(value).partition("=")
        try:
            profiles[name.strip()] = [int(code) for code in codes.split(",") if code.strip()]
        except ValueError:
            raise ConfigError(f"Perfil SCL no válido: {value!r}; use nombre=8,9")
    return profiles


MASK_METHODS = ("scl", "cloudsen12", "omnicloudmask")
RESAMPLING = ("nearest", "bilinear")


def _validate_masks(masks: MaskConfig) -> list[str]:
    errors = []
    if not masks.methods or not set(masks.methods) <= set(MASK_METHODS):
        errors.append(f"masks.methods debe usar: {', '.join(MASK_METHODS)}")
    if masks.device not in ("auto", "cpu", "cuda", "mps"):
        errors.append("masks.device debe ser auto, cpu, cuda o mps")
    for name in ("cloudsen12_resampling", "omnicloudmask_resampling"):
        if getattr(masks, name) not in RESAMPLING:
            errors.append(f"masks.{name} debe ser nearest o bilinear")
    if masks.omnicloudmask_nir not in ("B08", "B8A"):
        errors.append("masks.omnicloudmask_nir debe ser B08 o B8A")
    if masks.cloudsen12_window < 6 or masks.cloudsen12_window % 6:
        errors.append("masks.cloudsen12_window debe ser múltiplo de 6")
    if masks.cloudsen12_stride < 6 or masks.cloudsen12_stride % 6 or masks.cloudsen12_stride > masks.cloudsen12_window:
        errors.append("masks.cloudsen12_stride debe ser múltiplo de 6 y no mayor que la ventana")
    if masks.omnicloudmask_patch < 100 or not 0 <= masks.omnicloudmask_overlap < masks.omnicloudmask_patch:
        errors.append("masks.omnicloudmask_patch y masks.omnicloudmask_overlap no son válidos")
    if not masks.scl_profiles:
        errors.append("masks.scl_profiles necesita al menos un perfil")
    for name, codes in masks.scl_profiles.items():
        if not re.fullmatch(r"[a-z0-9_]+", str(name)):
            errors.append(f"masks.scl_profiles: nombre no válido {name!r}, use a-z, 0-9 y _")
        if not isinstance(codes, list) or not codes or not all(
                isinstance(code, int) and not isinstance(code, bool) and 0 <= code <= 11 for code in codes):
            errors.append(f"masks.scl_profiles.{name} debe ser una lista de clases SCL entre 0 y 11")
    return errors


def _validate_mosaic(mosaic: MosaicConfig) -> list[str]:
    errors = []
    if mosaic.method not in MOSAIC_METHODS:
        errors.append(f"mosaic.method debe ser uno de: {', '.join(MOSAIC_METHODS)}")
    if not all(isinstance(code, int) and not isinstance(code, bool) and 1 <= code <= 11
               for code in mosaic.mask_classes):
        errors.append("mosaic.mask_classes debe ser una lista de clases SCL entre 1 y 11 (la 0 siempre se excluye)")
    if mosaic.warp not in MOSAIC_WARPS:
        errors.append(f"mosaic.warp debe ser uno de: {', '.join(MOSAIC_WARPS)}")
    try:
        resolve_bands(mosaic.bands)
    except (ValueError, TypeError) as exc:
        errors.append(f"mosaic.bands: {exc}")
    if not re.fullmatch(r"[a-z0-9_]+", mosaic.country):
        errors.append("mosaic.country debe usar a-z, 0-9 y _")
    if mosaic.window < 512 or mosaic.window % 512:
        errors.append("mosaic.window debe ser múltiplo de 512")
    if not 0 <= mosaic.workers <= 64:
        errors.append("mosaic.workers entre 0 (todos los núcleos) y 64")
    if not 1 <= mosaic.download_workers <= 16:
        errors.append("mosaic.download_workers entre 1 y 16")
    if mosaic.compression not in MOSAIC_COMPRESSION:
        errors.append(f"mosaic.compression debe ser uno de: {', '.join(MOSAIC_COMPRESSION)}")
    try:
        split_gcs_root(mosaic.output_root)
    except ConfigError as exc:
        errors.append(str(exc).replace("gcs.root", "mosaic.output_root"))
    return errors


def validate(settings: Settings) -> Settings:
    errors = []
    for name in SECTIONS:
        errors += _check_types(name, getattr(settings, name))
    if errors:
        raise ConfigError("; ".join(errors))

    search, run, download, gcs, preview = (settings.search, settings.run, settings.download,
                                           settings.gcs, settings.preview)
    try:
        start, end = date.fromisoformat(search.start_date), date.fromisoformat(search.end_date)
        if end <= start:
            errors.append("search.end_date debe ser posterior a search.start_date")
    except ValueError:
        errors.append("search.start_date y search.end_date deben ser YYYY-MM-DD")
    if not search.sources or not set(search.sources) <= set(SOURCES):
        errors.append(f"search.sources debe usar: {', '.join(SOURCES)}")
    if not 1 <= run.scene_workers <= 8:
        errors.append("run.scene_workers entre 1 y 8")
    if run.max_scenes < 1:
        errors.append("run.max_scenes debe ser positivo")
    if not 1 <= download.workers <= 16:
        errors.append("download.workers entre 1 y 16")
    if download.attempts < 1:
        errors.append("download.attempts debe ser positivo")
    if not 1 <= gcs.upload_workers <= 16:
        errors.append("gcs.upload_workers entre 1 y 16")
    if not 1 <= gcs.chunk_mib <= 128:
        errors.append("gcs.chunk_mib entre 1 y 128")
    if gcs.attempts < 1:
        errors.append("gcs.attempts debe ser positivo")
    if gcs.report_every_s < 0:
        errors.append("gcs.report_every_s no puede ser negativo")
    if preview.max_scenes < 1 or preview.max_side < 1:
        errors.append("preview.max_scenes y preview.max_side deben ser positivos")
    errors += _validate_masks(settings.masks)
    errors += _validate_mosaic(settings.mosaic)
    if gcs.enabled:
        try:
            split_gcs_root(gcs.root)
        except ConfigError as exc:
            errors.append(str(exc))
    if errors:
        raise ConfigError("; ".join(errors))
    return settings
