"""Clasifica en el PC una lista de regiones y meses con UN modelo de MODELS/ y sube cada imagen a GEE, a la colección
que lee el visor (rf_macroregion_monthly). Usa el mismo código del cuaderno de Colab (macroregion/colab).

    python macroregion/pc/clasificar.py --modelo rf_macro_Orinoquia_20261215_r11-r13-r14-v1 --regiones 11 13 14 --meses 2026_01 2026_02
    python macroregion/pc/clasificar.py --modelo ... --regiones 14 --meses 2026_10 --prueba     # no sube nada

Por qué el modelo va explícito: "el más nuevo que tuvo la región" toma sin avisar un modelo de prueba o uno
descartado. Por qué no se pisa una imagen hecha con otro modelo sin --reemplazar: con varias personas clasificando,
reemplazar el mapa de otro tiene que ser una decisión. Se retoma solo: cada tile terminado queda en el bucket.
"""
import argparse
import functools
import os
import re
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))            # macroregion/, donde vive el paquete colab del cuaderno
from colab import M_0_parametros_autenticacion as m0  # noqa: E402
from colab import M_3_clasificar as m3  # noqa: E402
from colab.nucleo import cog  # noqa: E402
from colab.nucleo import variables as va  # noqa: E402

INTENTOS, ESPERA_S = 3, 5 * 60      # como el lote del PC: cada intento reaprovecha los tiles ya hechos
MES = re.compile(r"\d{4}_(0[1-9]|1[0-2])")


def argumentos(argv=None):
    p = argparse.ArgumentParser(description="Clasifica regiones y meses con un modelo de MODELS/ y los sube a GEE.")
    p.add_argument("--modelo", required=True, help="nombre del modelo en MODELS/, sin .json ni .joblib")
    p.add_argument("--regiones", required=True, nargs="+", type=int, help="números de región, p. ej. 11 13 14")
    p.add_argument("--meses", required=True, nargs="+", help="meses como AAAA_MM, p. ej. 2026_01 2026_02")
    p.add_argument("--umbral", type=float, help="por defecto, el que se guardó con el modelo")
    p.add_argument("--hilos", type=int, default=os.cpu_count(), help="por defecto, todos los núcleos")
    p.add_argument("--reemplazar", action="store_true",
                   help="reemplaza una imagen que ya está en GEE hecha con otro modelo")
    p.add_argument("--prueba", action="store_true",
                   help="no sube nada: clasifica ~25 km dentro de la primera región en el primer mes")
    p.add_argument("--proyecto", default=m0.PROYECTO_EE, help="proyecto de Cloud con que se llama a GEE")
    p.add_argument("--registros", type=Path, default=AQUI / "registros", help="carpeta de los logs")
    a = p.parse_args(argv)
    malos = [m for m in a.meses if not MES.fullmatch(m)]
    if malos:
        p.error(f"los meses van como AAAA_MM (p. ej. 2026_03): {malos}")
    if a.umbral is not None and not 0 < a.umbral < 1:
        p.error("--umbral va entre 0 y 1")
    return a


def buscar_modelo(nombre, modelos):
    """El json de `nombre` entre `modelos` (los de m3.modelos()). Si no está, el error lista los que hay."""
    for meta in modelos:
        if meta["modelo"] == nombre:
            return meta
    hay = "\n  ".join(sorted(m["modelo"] for m in modelos))
    raise SystemExit(f"No hay un modelo {nombre!r} en MODELS/. Los que hay:\n  {hay}")


def validar_regiones(meta, regiones, biomas):
    """Corta si una región no es del bioma del modelo. Devuelve las que el modelo no vio al entrenar (solo se avisa:
    hoy r05 y r31 se clasifican con el modelo de su bioma, sin muestras propias)."""
    del_bioma = {int(r) for r in biomas[meta["bioma"]]}
    ajenas = [r for r in regiones if r not in del_bioma]
    if ajenas:
        raise SystemExit(f"{meta['modelo']} es de {meta['bioma']} y estas regiones no: {ajenas}")
    return [r for r in regiones if r not in meta["regiones"]]


def decidir(previo, modelo, reemplazar):
    """Qué hacer con una región y mes según el modelo de la imagen que ya está en GEE: `previo` es None si no hay
    imagen y "" si la imagen no dice con qué modelo se hizo."""
    if previo is None:
        return "clasificar"
    if previo == modelo:
        return "ya estaba"
    return "reemplazar" if reemplazar else "saltada"


def con_reintentos(fn, intentos=INTENTOS, espera=ESPERA_S, aviso=print):
    """fn() hasta `intentos` veces, con `espera` segundos entre uno y otro. Devuelve lo que devuelva fn o relanza el
    último error."""
    for k in range(1, intentos + 1):
        try:
            return fn()
        except Exception as e:      # noqa: BLE001  corte de red, GEE ocupado, un COG resubido: el siguiente retoma
            if k == intentos:
                raise
            aviso(f"    intento {k} de {intentos} falló ({type(e).__name__}: {e}); el siguiente en {espera // 60} min")
            time.sleep(espera)
