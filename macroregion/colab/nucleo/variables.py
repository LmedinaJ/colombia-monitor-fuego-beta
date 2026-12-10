"""Las 13 variables del monitor con la definición de Luis, en numpy, por tile de la grilla de los mosaicos.

Definición (spec 2026-12-10, sección 3; gee/03_samples_fromMosaic.js v3 y s2gcs/month_windows.py del repo
colombia-monitor-fuego-beta):
- del mes: el píxel del mosaico MINNBR del mes (% entero) e índices sobre % / 100;
- ventanas: mediana del índice de los mosaicos de los meses de CALENDARIO m−12 … m−1 y m−3 … m−1;
- año anterior: mínimo del NBR de los 12 mosaicos de enero a diciembre del año anterior;
- NBR2_min, AWEInsh_min y BAI_max: mínimo o máximo entre todas las escenas del mes; llegan de fuera
  (minmax_gee.py mientras el gee/01 no los exporte como COG).
M_1 (biblioteca de entrenamiento) y M_3 (clasificación) llaman a esta misma función: el modelo nunca ve valores
calculados de otra manera al aplicarlo.
"""
import warnings

import numpy as np

VERSION = "v2_luis"            # va en cada modelo y en la ruta de la biblioteca: M_3 rechaza un modelo de otra versión
TILE = 512
DEL_MES = ["green", "red", "nir", "swir1", "swir2", "dayOfYear"]   # el mes que se clasifica
VENT = ["red", "nir", "swir1", "swir2", "dayOfYear"]               # ventanas de 3 y 12 meses (NDVI, NBR, MIRBI)
ANT = ["nir", "swir2", "dayOfYear"]                                # año anterior: solo el NBR mínimo
EXTREMOS = ["NBR2_min", "AWEInsh_min", "BAI_max"]
# El orden de gee/04_train_rf_regions.js de Luis: es el de las columnas con que se entrena y se predice.
VARIABLES = ["nir_qualityNBR", "NBR_min_anterior", "NDMI_qualityNBR", "green_qualityNBR", "NBR_min", "NBR2_min",
             "AWEInsh_min", "BAI_max", "NDVI_12m_pre", "NBR_12m_pre", "MIRBI_12m_pre", "MIRBI_3m_pre", "NBR_3m_pre"]
# Las del mes no pueden faltar. Las ventanas y el año anterior sí (NaN): el RF de sklearn ≥ 1.4 acepta NaN, y en los
# Andes el 5,8 % de los píxeles no tiene ningún mes con dato entre m−3 y m−1 (medido el 10-dic en r19).
DEL_MES_VARS = ["nir_qualityNBR", "green_qualityNBR", "NDMI_qualityNBR", "NBR_min"] + EXTREMOS
_IDX_DEL_MES = [VARIABLES.index(v) for v in DEL_MES_VARS]


def mes_mas(mes, k):
    m = int(mes[:4]) * 12 + int(mes[5:]) - 1 + k
    return f"{m // 12}_{m % 12 + 1:02d}"


def ventana(mes):
    """Los 12 meses de calendario anteriores, del más antiguo al más reciente (los 3 últimos son la ventana corta)."""
    return [mes_mas(mes, -k) for k in range(12, 0, -1)]


def anterior(mes):
    return [f"{int(mes[:4]) - 1}_{m:02d}" for m in range(1, 13)]


def lecturas(mes):
    """{mes: bandas} que hay que leer del bucket para `mes`."""
    nec = {mes: list(DEL_MES)}
    for m in ventana(mes):
        nec[m] = list(VENT)
    for m in anterior(mes):
        nec.setdefault(m, list(ANT))          # si ya está en la ventana, VENT trae nir, swir2 y dayOfYear
    return dict(sorted(nec.items()))


def claves(mes):
    """[(mes, banda)] de los COG que pide `mes` (66 a 99)."""
    return [(m, b) for m, bs in lecturas(mes).items() for b in bs]


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def _reducir(funcion, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)               # "All-NaN slice": ningún mes con dato
        return funcion(x, axis=1)


def del_mes(pct):
    """`pct`: dict green/red/nir/swir1/swir2 -> % entero del mosaico del mes. Las bandas quedan en %, como las guarda el
    mosaico (y las CSV v3 de Luis); los índices usan reflectancia 0-1."""
    p = {b: np.asarray(pct[b], float) for b in ["green", "nir", "swir1", "swir2"]}
    return {"nir_qualityNBR": p["nir"], "green_qualityNBR": p["green"],
            "NDMI_qualityNBR": _nd(p["nir"] / 100, p["swir1"] / 100), "NBR_min": _nd(p["nir"] / 100, p["swir2"] / 100)}


def previas(vent, doy_vent, ant, doy_ant):
    """Las 5 ventanas y el NBR mínimo del año anterior.
    - `vent`: dict red/nir/swir1/swir2 -> (píxeles, 12) en % de los meses de ventana(mes), en ese orden;
      `doy_vent`: (píxeles, 12) su dayOfYear (0 o NaN = sin dato).
    - `ant`: dict nir/swir2 -> (píxeles, 12) de anterior(mes); `doy_ant`: su dayOfYear.
    Un mes sin dato en el píxel no entra en la mediana ni en el mínimo."""
    ok = np.asarray(doy_vent, float) > 0                                # NaN > 0 es False
    r = {b: np.where(ok, np.asarray(vent[b], float) / 100, np.nan) for b in ["red", "nir", "swir1", "swir2"]}
    ind = {"NDVI": _nd(r["nir"], r["red"]), "NBR": _nd(r["nir"], r["swir2"]),
           "MIRBI": 10 * r["swir2"] - 9.8 * r["swir1"] + 2}
    oka = np.asarray(doy_ant, float) > 0
    nbr_ant = np.where(oka, _nd(np.asarray(ant["nir"], float) / 100, np.asarray(ant["swir2"], float) / 100), np.nan)
    return {"NDVI_12m_pre": _reducir(np.nanmedian, ind["NDVI"]), "NBR_12m_pre": _reducir(np.nanmedian, ind["NBR"]),
            "MIRBI_12m_pre": _reducir(np.nanmedian, ind["MIRBI"]),
            "NBR_3m_pre": _reducir(np.nanmedian, ind["NBR"][:, -3:]),
            "MIRBI_3m_pre": _reducir(np.nanmedian, ind["MIRBI"][:, -3:]),
            "NBR_min_anterior": _reducir(np.nanmin, nbr_ant)}


def variables_bloque(leido, mes, extremos):
    """`leido`: {(mes, banda): matriz 2D del COG} con todas las claves(mes); `extremos`: {NBR2_min, AWEInsh_min,
    BAI_max: matriz 2D de la misma forma}. Devuelve {variable: matriz 2D}, NaN donde el mes no tiene observación."""
    forma = leido[(mes, "dayOfYear")].shape
    plano = {k: v.reshape(-1).astype(float) for k, v in leido.items()}
    doy_t = plano[(mes, "dayOfYear")]
    sin = np.full(len(doy_t), np.nan)

    def pila(banda, meses):
        return np.column_stack([plano.get((m, banda), sin) for m in meses])

    v, a = ventana(mes), anterior(mes)
    vp = previas({b: pila(b, v) for b in VENT[:4]}, pila("dayOfYear", v),
                 {b: pila(b, a) for b in ["nir", "swir2"]}, pila("dayOfYear", a))
    vm = del_mes({b: plano[(mes, b)] for b in DEL_MES[:5]})
    ex = {k: np.asarray(extremos[k], float).reshape(-1) for k in EXTREMOS}
    # Un extremo de otra forma (p. ej. un escalar) se "estiraría" en silencio a todo el bloque: mejor fallar.
    if any(x.shape != doy_t.shape for x in ex.values()):
        raise ValueError(f"extremos con {[x.shape for x in ex.values()]} valores y el bloque tiene {doy_t.shape}")
    todo = {**vm, **vp, **ex}
    return {n: np.where(doy_t > 0, todo[n], np.nan).reshape(forma) for n in VARIABLES}


def matriz(leido, mes, extremos, filas=None):
    """Las 13 como (píxeles, 13) float32 en el orden de VARIABLES. `filas`: índices del bloque aplanado que se quieren;
    todo es por píxel, así que calcular solo esas da lo mismo y ahorra memoria (un tile entero son ~1 GB)."""
    if filas is not None:
        leido = {k: v.reshape(-1)[filas][None, :] for k, v in leido.items()}
        extremos = {k: np.asarray(x).reshape(-1)[filas][None, :] for k, x in extremos.items()}
    b = variables_bloque(leido, mes, extremos)
    return np.column_stack([b[n].reshape(-1) for n in VARIABLES]).astype(np.float32)


def utiles(x):
    """Filas de `matriz` que se pueden usar: con todas las variables del mes (las ventanas pueden faltar)."""
    return np.isfinite(x[:, _IDX_DEL_MES]).all(axis=1)


def filas_tile(leido, mes, mascara, extremos, tr, tc):
    """Las filas de un tile que se usan, con sus 13 variables: (índices en el tile aplanado, matriz, cuántas se
    descartaron por faltarles una variable del mes: un índice en 0/0 o un extremo de GEE). `mascara`: (tile aplanado,) bool, los píxeles que interesan.
    M_1 (biblioteca de entrenamiento) y M_3 (mapa) llaman a ESTA función: así los dos calculan las mismas filas de la
    misma manera (paridad entrenamiento/servicio por construcción), no dos copias que se pueden separar."""
    k = np.flatnonzero(mascara & (leido[(mes, "dayOfYear")].reshape(-1) > 0))
    if len(k) == 0:                       # sin observación no se pide nada a GEE (es la parte cara)
        return k, np.zeros((0, len(VARIABLES)), np.float32), 0
    x = matriz(leido, mes, extremos(mes, tr, tc), filas=k)
    ok = utiles(x)                        # `ok` y `k` van alineados fila a fila (x se armó con filas=k)
    return k[ok], x[ok], int((~ok).sum())
