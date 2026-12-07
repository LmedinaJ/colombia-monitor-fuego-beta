"""Configuración de la corrida automática. Se lee de monitor.toml."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class MonitorConfigError(ValueError):
    pass


@dataclass
class Corrida:
    mes: str = ""
    regiones: object = field(default_factory=lambda: [1])     # lista de números o "todas"
    max_escenas: int | None = None                            # por región; None procesa todas


@dataclass
class Descarga:
    fuente: str = "earth-search"                              # "earth-search" o "planetary-computer"
    tiles: list = field(default_factory=list)                 # vacío: se calculan con mes_referencia
    mes_referencia: str = ""
    trabajadores: int = 6                                     # descargas en paralelo por escena
    guardar_en_gcs: bool = False                              # true: además sube la escena al archivo de GCS


@dataclass
class Modelo:
    modo: str = "unico"                                       # "unico" o "por_region"
    nombre: str = ""
    por_region: dict = field(default_factory=dict)            # {1: "rf_r01_2025-02"}
    entrenar_si_falta: bool = False


@dataclass
class Entrenamiento:
    arboles: int = 100
    profundidad: int = 0                                      # 0 = sin límite
    minimo_por_hoja: int = 2


@dataclass
class Clasificacion:
    excluir_scl: list = field(default_factory=lambda: [0, 1, 3, 8, 9, 10])
    umbral: float = 0.5
    reemplazar: bool = False


@dataclass
class Salida:
    gee: str = "prueba"                                       # "prueba" o "crear"


@dataclass
class Rutas:
    proyecto: str = ""
    escenas: str = ""
    regiones: str = ""
    modelos: str = ""
    resultados: str = ""
    muestras: str = "muestras"
    gee_proyecto: str = ""
    gee_coleccion: str = ""
    trabajo: str = "trabajo"


@dataclass
class MonitorConfig:
    corrida: Corrida = field(default_factory=Corrida)
    descarga: Descarga = field(default_factory=Descarga)
    modelo: Modelo = field(default_factory=Modelo)
    entrenamiento: Entrenamiento = field(default_factory=Entrenamiento)
    clasificacion: Clasificacion = field(default_factory=Clasificacion)
    salida: Salida = field(default_factory=Salida)
    rutas: Rutas = field(default_factory=Rutas)
    base: Path = Path(".")                                    # carpeta del archivo de configuración


SECTIONS = ("corrida", "descarga", "modelo", "entrenamiento", "clasificacion", "salida", "rutas")
MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _section(data: dict, name: str, cls):
    values = data.get(name, {})
    if not isinstance(values, dict):
        raise MonitorConfigError(f"[{name}] debe ser una sección.")
    known = {item for item in cls.__dataclass_fields__}
    unknown = sorted(set(values) - known)
    if unknown:
        raise MonitorConfigError(f"[{name}] no reconoce: {', '.join(unknown)}. Opciones: {', '.join(sorted(known))}.")
    return cls(**values)


def load_monitor_config(path, **overrides) -> MonitorConfig:
    """Lee y valida el archivo. overrides son las opciones de la línea de comandos: mes, regiones, max_escenas, gee,
    reemplazar."""
    path = Path(path)
    if not path.is_file():
        raise MonitorConfigError(f"No existe el archivo de configuración: {path}")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    unknown = sorted(set(data) - set(SECTIONS))
    if unknown:
        raise MonitorConfigError(f"Secciones desconocidas: {', '.join(unknown)}. Usa: {', '.join(SECTIONS)}.")
    config = MonitorConfig(
        corrida=_section(data, "corrida", Corrida), descarga=_section(data, "descarga", Descarga),
        modelo=_section(data, "modelo", Modelo), entrenamiento=_section(data, "entrenamiento", Entrenamiento),
        clasificacion=_section(data, "clasificacion", Clasificacion), salida=_section(data, "salida", Salida),
        rutas=_section(data, "rutas", Rutas), base=path.resolve().parent)
    for key in ("mes", "regiones", "max_escenas"):
        if overrides.get(key) is not None:
            setattr(config.corrida, key, overrides[key])
    if overrides.get("gee") is not None:
        config.salida.gee = overrides["gee"]
    if overrides.get("reemplazar"):
        config.clasificacion.reemplazar = True
    config.modelo.por_region = {int(k): str(v) for k, v in config.modelo.por_region.items()}
    return validate(config)


def _is_gcs(text: str) -> bool:
    return text.startswith("gs://")


def validate(config: MonitorConfig) -> MonitorConfig:
    errors = []
    c, d, m, e, k, s, r = (config.corrida, config.descarga, config.modelo, config.entrenamiento,
                           config.clasificacion, config.salida, config.rutas)
    if not MONTH.match(str(c.mes)):
        errors.append("[corrida] mes debe ser AAAA-MM, por ejemplo \"2025-02\".")
    if c.regiones != "todas":
        if (not isinstance(c.regiones, list) or not c.regiones
                or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in c.regiones)):
            errors.append("[corrida] regiones debe ser una lista de números, por ejemplo [1, 3], o \"todas\".")
    if c.max_escenas is not None and (not isinstance(c.max_escenas, int) or c.max_escenas < 1):
        errors.append("[corrida] max_escenas debe ser un número positivo. Quita la línea para procesar todas.")
    if d.fuente not in ("earth-search", "planetary-computer"):
        errors.append("[descarga] fuente debe ser \"earth-search\" o \"planetary-computer\".")
    if not d.tiles and not MONTH.match(str(d.mes_referencia)):
        errors.append("[descarga] hace falta tiles o mes_referencia (AAAA-MM) para saber qué tiles bajar.")
    if not isinstance(d.trabajadores, int) or d.trabajadores < 1:
        errors.append("[descarga] trabajadores debe ser un número positivo.")
    if m.modo not in ("unico", "por_region"):
        errors.append("[modelo] modo debe ser \"unico\" o \"por_region\".")
    if m.modo == "unico" and not m.nombre:
        errors.append("[modelo] con modo = \"unico\" hace falta nombre, por ejemplo \"rf_r01_2025-02\".")
    if m.modo == "por_region":
        if not m.por_region:
            errors.append("[modelo] con modo = \"por_region\" hace falta por_region = { 1 = \"rf_r01_2025-02\" }.")
        elif isinstance(c.regiones, list):
            missing = [n for n in c.regiones if n not in m.por_region]
            if missing:
                errors.append(f"[modelo] por_region no tiene modelo para las regiones: {missing}.")
    if e.arboles < 1 or e.profundidad < 0 or e.minimo_por_hoja < 1:
        errors.append("[entrenamiento] arboles y minimo_por_hoja deben ser positivos y profundidad no negativa.")
    if not isinstance(k.excluir_scl, list) or not all(isinstance(n, int) and 0 <= n <= 11 for n in k.excluir_scl):
        errors.append("[clasificacion] excluir_scl debe ser una lista de clases SCL entre 0 y 11.")
    if not 0 < k.umbral < 1:
        errors.append("[clasificacion] umbral debe estar entre 0 y 1.")
    if s.gee not in ("prueba", "crear"):
        errors.append("[salida] gee debe ser \"prueba\" o \"crear\".")
    for name in ("proyecto", "escenas", "regiones", "modelos", "resultados", "gee_proyecto", "gee_coleccion"):
        if not getattr(r, name):
            errors.append(f"[rutas] falta {name}.")
    for name in ("escenas", "modelos", "resultados"):
        if getattr(r, name) and not _is_gcs(getattr(r, name)):
            errors.append(f"[rutas] {name} debe empezar con gs://.")
    if errors:
        raise MonitorConfigError("\n".join(errors))
    return config


def local_path(config: MonitorConfig, text: str) -> Path:
    """Ruta de una carpeta o archivo local de la configuración. Las relativas se cuentan desde el archivo."""
    path = Path(text)
    return path if path.is_absolute() else config.base / path
