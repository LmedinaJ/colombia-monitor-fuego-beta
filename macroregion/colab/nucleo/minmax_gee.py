"""NBR2_min, AWEInsh_min y BAI_max de un tile de la grilla de los mosaicos, calculados en GEE con la fórmula de
gee/01_export_monthly_mosaics.js de Luis. Se usan mientras el 01 no los exporte como COG (spec 2026-12-10, sección 5).

Por qué `computePixels` y no una exportación: devuelve directo una matriz de numpy en la grilla que se pida (la de
los COG), sin tareas que arrancar ni permisos de escritura en el bucket, y sin emparejar coordenadas después.
La fórmula y el redondeo se copian del 01 tal cual (mismo orden de operaciones): así, cuando el 01 exista, dar lo
mismo es una comprobación y no una esperanza.
"""
import json
import re
import threading
import time
from pathlib import Path

import numpy as np

from . import cog
from .variables import EXTREMOS, TILE

CS = 0.40                                              # Cloud Score+, como el 01
ESCALA = {"NBR2_min": 10000, "AWEInsh_min": 1000, "BAI_max": 10}
SIN_DATO = -32768
EXCLUIDAS = Path(__file__).resolve().parents[1] / "config" / "escenas_excluidas.json"
ESPERAS = (5, 15, 30, 60, 120)
# Mensajes de GEE que se arreglan solos esperando. Los códigos HTTP van con \b: en subcadena, "500" casaría dentro de
# "50331648 bytes" y un error que no pasa solo se reintentaría 5 veces.
PASAJEROS = ("too many", "internal error", "unavailable")
_CODIGO = re.compile(r"\b(429|500|503)\b")
# Lo que se arregla partiendo el bloque, no esperando: memoria y también el tiempo (un tile pesado que se pasa del
# plazo se pasa igual en el reintento; en cuartos sí cabe).
PARTIR = ("memory", "timed out", "deadline")
# Plazo de cada pedido. Sin él (el valor por defecto de la librería es 0 = sin límite) un pedido que GEE nunca contesta
# deja la extracción colgada para siempre: pasó el 10-dic en r11. Con plazo, el vencimiento llega como TimeoutError y
# la propia librería lo reintenta (hasta 5 veces) por una conexión nueva. 5 min es el límite que GEE se da a sí mismo
# en los pedidos interactivos: nunca cortamos un pedido que GEE iba a terminar.
PLAZO_MS = 300_000
_plazo = threading.Lock()
_plazo_puesto = False


def grilla(f0, c0, alto, ancho):
    """El PixelGrid de la API de GEE para el bloque [f0:f0+alto, c0:c0+ancho] de la grilla de los mosaicos."""
    return {"dimensions": {"width": ancho, "height": alto},
            "affineTransform": {"scaleX": cog.S, "shearX": 0, "translateX": cog.TX + c0 * cog.S,
                                "shearY": 0, "scaleY": -cog.S, "translateY": cog.TY - f0 * cog.S},
            "crsCode": "EPSG:4326"}


def decodificar(arr):
    """Matriz estructurada de computePixels (int16 con escala) -> {variable: float32 con NaN donde no hubo escena}."""
    return {k: np.where(arr[k] == SIN_DATO, np.nan, arr[k] / ESCALA[k]).astype(np.float32) for k in EXTREMOS}


def cargar_excluidas():
    return json.loads(EXCLUIDAS.read_text(encoding="utf-8"))["ids"]


def excluidas_del_mes(ids, mes):
    """Solo los IDs del mes (el system:index empieza por AAAAMMDD): mandar las ~miles de la lista en cada pedido
    haría el pedido enorme para nada."""
    prefijo = mes.replace("_", "")
    return [i for i in ids if i.startswith(prefijo)]


def imagen(ee, mes, region, excluidas):
    """Las 3 bandas como en el 01: todas las escenas del mes que tocan `region`, con Cloud Score+ ≥ 0,40, reflectancia
    × 0,0001, mínimo de NBR2 y AWEInsh, máximo de BAI, redondeados al paso del int16 del 01. Sin dato: SIN_DATO."""
    ini = ee.Date.fromYMD(int(mes[:4]), int(mes[5:]), 1)
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(ini, ini.advance(1, "month")).filterBounds(region)
    if excluidas:
        col = col.filter(ee.Filter.inList("system:index", excluidas).Not())
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    def indices(img):
        b = (img.updateMask(img.select("cs").gte(CS))
             .select(["B3", "B4", "B8", "B11", "B12"], ["green", "red", "nir", "swir1", "swir2"]).multiply(0.0001))
        g, r, n, s1, s2 = (b.select(x) for x in ["green", "red", "nir", "swir1", "swir2"])
        return ee.Image.cat([
            s1.subtract(s2).divide(s1.add(s2)).rename("NBR2"),
            g.subtract(s1).multiply(4).subtract(n.multiply(0.25).add(s2.multiply(2.75))).rename("AWEInsh"),
            ee.Image(1).divide(ee.Image(0.1).subtract(r).pow(2).add(ee.Image(0.06).subtract(n).pow(2))).rename("BAI")])

    idx = col.linkCollection(cs, ["cs"]).map(indices)
    return ee.Image.cat([
        idx.select("NBR2").min().multiply(10000).round().toInt16().rename("NBR2_min"),
        idx.select("AWEInsh").min().multiply(1000).round().toInt16().rename("AWEInsh_min"),
        idx.select("BAI").max().multiply(10).min(32767).round().toInt16().rename("BAI_max"),
    ]).unmask(SIN_DATO)


def _con_reintentos(pedido):
    for espera in ESPERAS + (None,):
        try:
            return pedido()
        except Exception as e:      # noqa: BLE001  (ee lanza EEException; la red, otras)
            pasajero = any(p in str(e).lower() for p in PASAJEROS) or _CODIGO.search(str(e))
            if espera is None or not pasajero:
                raise
            time.sleep(espera)


def _poner_plazo(ee):
    """Una sola vez por proceso: setDeadline reconstruye el cliente de GEE, y los 16 hilos piden a la vez."""
    global _plazo_puesto
    with _plazo:
        if not _plazo_puesto:
            ee.data.setDeadline(PLAZO_MS)
            _plazo_puesto = True


def _pedidor(mes):
    import ee
    _poner_plazo(ee)
    excluidas = excluidas_del_mes(cargar_excluidas(), mes)

    def pedir(f0, c0, alto, ancho):
        oeste, norte = cog.TX + c0 * cog.S, cog.TY - f0 * cog.S
        rect = ee.Geometry.Rectangle([oeste, norte - alto * cog.S, oeste + ancho * cog.S, norte], "EPSG:4326", False)
        img = imagen(ee, mes, rect, excluidas)
        arr = _con_reintentos(lambda: ee.data.computePixels(
            {"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grilla(f0, c0, alto, ancho)}))
        return decodificar(arr)

    return pedir


def _por_partes(pedir, f0, c0, lado):
    """Si GEE se queda sin memoria o sin tiempo con el bloque, lo parte en cuatro (hasta bloques de 64 px)."""
    try:
        return pedir(f0, c0, lado, lado)
    except Exception as e:      # noqa: BLE001
        if not any(p in str(e).lower() for p in PARTIR) or lado <= 64:
            raise
    m = lado // 2
    p = {(i, j): _por_partes(pedir, f0 + i * m, c0 + j * m, m) for i in (0, 1) for j in (0, 1)}
    return {k: np.block([[p[0, 0][k], p[0, 1][k]], [p[1, 0][k], p[1, 1][k]]]) for k in EXTREMOS}


def extremos_tile(mes, tr, tc, pedir=None):
    """{NBR2_min, AWEInsh_min, BAI_max: (512, 512) float32} del tile (tr, tc) en el mes. `pedir(f0, c0, alto, ancho)`:
    solo para pruebas; por defecto, GEE (hace falta ee.Initialize antes)."""
    return _por_partes(pedir or _pedidor(mes), tr * TILE, tc * TILE, TILE)
