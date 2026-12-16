"""Lectura parcial de los mosaicos mensuales (COG) del bucket: solo los encabezados y los tiles que contienen los puntos
pedidos, con rangos HTTP. Credenciales: en el PC, las de `gcloud auth application-default login`; en Colab, las que fija
M_0 con configurar() (la cuenta de servicio del equipo o la del intérprete).

Copia de `Monitor de fuego/herramientas/cog_gcs.py` del repositorio de análisis, más configurar(), recientes(),
disponibles() y la grilla de los mosaicos (TX, TY, S).

Por qué así y no con GDAL o GEE: GDAL (`/vsigs/`) no acepta la credencial de usuario de gcloud, y GEE no puede leer
estos COG (`loadGeoTIFF` solo lee buckets de us-central1; este está en us-east1). Necesita google-cloud-storage,
tifffile e imagecodecs (el LZW de los tiles).

Formato verificado el 1-dic en los 69 meses 2021-02..2026-10: uint8 en % entero, tiles de 512 px, misma grilla que
los assets de GEE. Sin dato = 0 en todas las bandas: la máscara correcta es dayOfYear == 0 (el ~2 % de los píxeles con
observación tiene ceros reales en alguna banda).
"""
import datetime as dt
import io
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import tifffile
from google.api_core.exceptions import GoogleAPIError, NotFound, Forbidden, Unauthorized
from google.auth.exceptions import TransportError
from google.cloud import storage
from requests.adapters import HTTPAdapter

BUCKET = "mapbiomas-fire"
RAIZ = "sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR"
# Grilla de los mosaicos (la misma de los assets de GEE): esquina superior izquierda y tamaño del píxel, en grados.
TX, TY, S = -81.73564157688179, 13.394779201506184, 8.983152841195215e-05
PREFIJO_COG = "image_colombia_fire_sentinel2_minnbr_"
BLOQUE = 4 * 1024 * 1024          # los encabezados se leen por bloques: las tablas de offsets pesan ~2 MB
# Los bloques de encabezado se guardan en disco. Cada proceso y cada mes volvía a bajar los mismos: el 5-dic, la
# extracción de las 131 región-mes pedía 167 GB de encabezados para 444 COG distintos (1,9 GB), y las 64 descargas de
# 4 MB a la vez en una red de 2,7 MB/s daban "Read timed out". La clave lleva la generación del objeto: si reemplazan
# el COG en el bucket, la generación cambia y el bloque viejo no se usa.
CACHE = Path(os.environ.get("COG_CACHE", Path.home() / ".cache" / "cog_gcs"))
# Reintentos propios (los de google van apagados). Tras un corte de Wi-Fi el pool de conexiones queda con conexiones
# medio muertas: el sistema las cree abiertas y cada pedido que cae en una espera el timeout entero. El 5-dic un
# proceso nuevo leía un tile en 1,5 s mientras los viejos llevaban 5 min atascados, y un tramo de 10 tiles tardó 14 min.
# Por eso: timeouts cortos y, tras cada falla, cerrar el pool para que el reintento abra conexiones nuevas.
TIEMPO = (10, 30)                     # s para conectar y para esperar cada trozo de la respuesta (no el total)
ESPERAS = (5, 15, 30, 60, 120, 240)   # ~8 min de esperas: una red caída unos minutos no bota lo avanzado
_cliente = None
_proyecto, _credenciales = None, None    # PC: gcloud application-default; el proyecto no hace falta para un bucket con nombre


def _con_reintentos(pedido, que):
    """pedido() a GCS con reintentos. Si se agotan, sale un RuntimeError con el texto del error: el RetryError de
    google no se puede pasar entre procesos y rompía todo el ProcessPoolExecutor en vez de un tile."""
    for espera in ESPERAS + (None,):
        try:
            return pedido()
        except (NotFound, Forbidden, Unauthorized):
            raise                                    # el objeto cambió de generación o falta permiso: reintentar no sirve
        # OSError cubre los timeouts y cortes de requests/urllib3; TransportError, el token que cada proceso pide al
        # arrancar (el 6-dic venció y botó r17 y r24). RefreshError (credencial inválida) no se reintenta.
        # En Colab, con la cuenta de servicio suplantada, una falla pasajera de IAM al renovar el token también sale
        # como RefreshError y no se reintenta: riesgo aceptado, se vuelve a correr la celda.
        except (GoogleAPIError, OSError, TransportError) as e:
            if espera is None:
                raise RuntimeError(f"{que}: {type(e).__name__}: {e}") from None
            print(f"reintento en {espera} s: {que}: {type(e).__name__}", file=sys.stderr, flush=True)
            # Cierra las conexiones libres del pool; las que otro hilo usa se cierran al devolverlas. El reintento
            # (y los de los demás hilos) abre conexiones nuevas.
            cliente()._http.close()
            time.sleep(espera)


def _bajar(blob, ini, fin):
    return _con_reintentos(lambda: blob.download_as_bytes(start=ini, end=fin, timeout=TIEMPO, retry=None),
                           f"{blob.name} [{ini}-{fin}]")


def configurar(credenciales, proyecto):
    """Colab: el cliente del bucket con las credenciales que eligió M_0."""
    global _cliente, _credenciales, _proyecto
    _cliente, _credenciales, _proyecto = None, credenciales, proyecto


def cliente():
    # Úsese siempre como cog.cliente(); nunca `from .cog import cliente`: el guardia de las pruebas lo reemplaza en el módulo.
    global _cliente
    if _cliente is None:
        if _credenciales is None and "google.colab" in sys.modules:
            raise RuntimeError("Corre primero la celda de autenticación (m0.autenticar()).")
        _cliente = storage.Client(project=_proyecto, credentials=_credenciales)
        # requests guarda 10 conexiones abiertas por servidor; con 16 hilos leyendo a la vez, las 6 de más se
        # cerraban al terminar (en Colab, un 'Connection pool is full' por cada una) y había que abrirlas de nuevo.
        # 32 alcanza para los 16 hilos por defecto y para quien pase --hilos 32.
        _cliente._http.mount("https://", HTTPAdapter(pool_maxsize=32))
    return _cliente


def ruta(mes, banda):
    """mes 'AAAA_MM'; banda blue..swir2 o dayOfYear."""
    return f"{RAIZ}/{mes}/COG/{PREFIJO_COG}{banda}_{mes}_cog.tif"


class Cambio(RuntimeError):
    """Un COG cambió de generación en el bucket mientras se leía: los offsets de su encabezado ya no valen."""


class RangoGCS(io.RawIOBase):
    """Archivo de solo lectura sobre un objeto de GCS: baja bloques de 4 MB a pedido y los guarda en memoria."""

    def __init__(self, objeto):
        self.blob = _con_reintentos(lambda: cliente().bucket(BUCKET).get_blob(objeto, timeout=TIEMPO, retry=None),
                                    objeto)
        assert self.blob is not None, objeto
        self.tam, self.pos, self.cache = self.blob.size, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=0):
        self.pos = {0: pos, 1: self.pos + pos, 2: self.tam + pos}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def _bloque(self, k):
        if k not in self.cache:
            archivo = CACHE / f"{self.blob.name.replace('/', '__')}.g{self.blob.generation}.b{k}"
            if archivo.exists():
                self.cache[k] = archivo.read_bytes()
            else:
                ini = k * BLOQUE
                self.cache[k] = _bajar(self.blob, ini, min(ini + BLOQUE, self.tam) - 1)
                # Escribe aparte y renombra: otro proceso nunca lee un bloque a medias. Si el renombre falla (Windows
                # no reemplaza un archivo que otro tiene abierto), el bloque ya está en memoria y el de disco sirve igual.
                tmp = archivo.with_name(f"{archivo.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                try:
                    CACHE.mkdir(parents=True, exist_ok=True)
                    tmp.write_bytes(self.cache[k])
                    os.replace(tmp, archivo)
                except OSError:
                    tmp.unlink(missing_ok=True)
        return self.cache[k]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.tam - self.pos
        n = max(0, min(n, self.tam - self.pos))
        partes, p = [], self.pos
        while n > 0:
            k, off = divmod(p, BLOQUE)
            trozo = self._bloque(k)[off:off + n]
            partes.append(trozo)
            p += len(trozo)
            n -= len(trozo)
        self.pos = p
        return b"".join(partes)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)

    def leer_rango(self, ini, n):
        """Un tile suelto: pedido directo, sin pasar por la caché de bloques."""
        return _bajar(self.blob, ini, ini + n - 1)


class Cog:
    """Un COG del bucket (un mes, una banda): valores de resolución completa en puntos (lon, lat)."""

    def __init__(self, mes, banda):
        self.f = RangoGCS(ruta(mes, banda))
        self.t = tifffile.TiffFile(self.f)
        self.p0 = self.t.pages[0]
        self.S = self.p0.tags[33550].value[0]                       # ModelPixelScale
        tp = self.p0.tags[33922].value                              # ModelTiepoint
        self.TX, self.TY = tp[3], tp[4]
        self.bytes_leidos = 0                                       # lo bajado por ventana(), para medir

    def valores(self, lon, lat):
        """Valor del píxel que contiene cada (lon, lat), como float. Tile ausente (0 bytes): NaN."""
        p = self.p0
        col = np.floor((np.asarray(lon) - self.TX) / self.S).astype(int)
        fil = np.floor((self.TY - np.asarray(lat)) / self.S).astype(int)
        idx = (fil // p.tilelength) * math.ceil(p.imagewidth / p.tilewidth) + col // p.tilewidth
        salida = np.full(len(col), np.nan)
        for k in np.unique(idx):
            off, n = p.dataoffsets[k], p.databytecounts[k]
            if n == 0:
                continue
            seg, _, forma = p.decode(self.f.leer_rango(off, n), int(k))
            seg = np.asarray(seg).reshape(forma[-3], forma[-2])
            sel = idx == k
            salida[sel] = seg[fil[sel] % p.tilelength, col[sel] % p.tilewidth]
        return salida

    def ventana(self, fila, col, alto, ancho):
        """Bloque [fila:fila+alto, col:col+ancho] de la grilla, en el tipo del COG: uint8 las bandas, int16 dayOfYear
        (una salida uint8 daría la vuelta en el día 256: el 13-sep quedaría en 0, que es "sin dato"). Tile ausente
        (0 bytes): 0, que en estos mosaicos es sin dato. Lee cada tile completo con una petición HTTP."""
        p = self.p0
        tl, tw = p.tilelength, p.tilewidth
        por_fila = math.ceil(p.imagewidth / tw)
        out = np.zeros((alto, ancho), dtype=p.dtype)
        for tr in range(fila // tl, (fila + alto - 1) // tl + 1):
            for tc in range(col // tw, (col + ancho - 1) // tw + 1):
                k = tr * por_fila + tc
                off, n = p.dataoffsets[k], p.databytecounts[k]
                if n == 0:
                    continue
                self.bytes_leidos += n
                try:
                    datos = self.f.leer_rango(off, n)
                except NotFound as e:          # get_blob fija la generación: si la reemplazan, los offsets ya no valen
                    raise Cambio(f"{self.f.blob.name} cambió en el bucket durante la lectura (nueva generación): "
                                       "volver a correr cuando terminen de subirlo") from e
                seg, _, forma = p.decode(datos, k)
                seg = np.asarray(seg).reshape(forma[-3], forma[-2])
                f0, f1 = max(fila, tr * tl), min(fila + alto, (tr + 1) * tl)
                c0, c1 = max(col, tc * tw), min(col + ancho, (tc + 1) * tw)
                out[f0 - fila:f1 - fila, c0 - col:c1 - col] = seg[f0 - tr * tl:f1 - tr * tl, c0 - tc * tw:c1 - tc * tw]
        return out


def recientes(claves, horas=2):
    """COG de `claves` [(mes, banda)] que el bucket actualizó hace menos de `horas`. Si los están subiendo, una corrida
    larga se encuentra con archivos reemplazados a mitad de camino (pasó el 4-dic con 2026_08)."""
    nec = {ruta(m, b) for m, b in claves}
    limite = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=horas)
    return sorted(b.name.split("/")[-1] for b in cliente().list_blobs(BUCKET, prefix=f"{RAIZ}/", match_glob="**_cog.tif")
                  if b.name in nec and b.updated > limite)


def _mes_banda(nombre):
    """('AAAA_MM', banda) de un nombre como image_colombia_fire_sentinel2_minnbr_<banda>_<AAAA_MM>_cog.tif."""
    medio = nombre[len(PREFIJO_COG):-len("_cog.tif")]
    return medio[-7:], medio[:-8]


def disponibles():
    """{(mes, banda)} de los COG que hay en el bucket."""
    return {_mes_banda(b.name.rsplit("/", 1)[-1])
            for b in cliente().list_blobs(BUCKET, prefix=f"{RAIZ}/", match_glob="**_cog.tif")}
