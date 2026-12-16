import datetime as dt
import pickle
import types

import pytest
from google.api_core.exceptions import Forbidden, NotFound, RetryError
from google.auth.exceptions import TransportError

from colab.nucleo import cog

CLIENTE_REAL = cog.cliente          # se toma al importar, antes de que el guardia de conftest lo reemplace


class _Cliente:                     # cerrar el pool tras una falla (_con_reintentos) y listar los COG (recientes, disponibles)
    BLOBS = []

    def list_blobs(self, bucket, prefix=None, match_glob=None):
        return list(self.BLOBS)

    class _http:
        @staticmethod
        def close():
            pass


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    monkeypatch.setattr(cog, "ESPERAS", (0, 0, 0))            # 4 intentos sin esperar
    monkeypatch.setattr(cog, "cliente", lambda: _Cliente())


def _falla(errores):
    """Lanza los errores de la lista en orden y después responde b"ok"."""
    def pedido():
        if errores:
            raise errores.pop(0)
        return b"ok"
    return pedido


def test_un_corte_pasajero_se_recupera():
    assert cog._con_reintentos(_falla([OSError("corte"), TransportError("token"), RetryError("vencido", None)]),
                               "x") == b"ok"


def test_si_no_vuelve_sale_un_error_que_cruza_entre_procesos():
    with pytest.raises(RuntimeError) as e:
        cog._con_reintentos(_falla([RetryError("vencido", None)] * 4), "x")
    assert "RetryError" in str(pickle.loads(pickle.dumps(e.value)))


def test_not_found_no_se_reintenta():
    with pytest.raises(NotFound):
        cog._con_reintentos(_falla([NotFound("cambió"), OSError("no debía llegar")]), "x")


def test_forbidden_no_se_reintenta():
    with pytest.raises(Forbidden):
        cog._con_reintentos(_falla([Forbidden("sin permiso"), OSError("no debía llegar")]), "x")


def test_mes_y_banda_del_nombre():
    assert cog._mes_banda("image_colombia_fire_sentinel2_minnbr_dayOfYear_2026_05_cog.tif") == ("2026_05", "dayOfYear")
    assert cog._mes_banda("image_colombia_fire_sentinel2_minnbr_swir2_2024_11_cog.tif") == ("2024_11", "swir2")
    assert cog.ruta("2024_11", "swir2").endswith("/2024_11/COG/image_colombia_fire_sentinel2_minnbr_swir2_2024_11_cog.tif")


def _blobs(monkeypatch):
    ahora = dt.datetime.now(dt.timezone.utc)
    monkeypatch.setattr(_Cliente, "BLOBS", [
        types.SimpleNamespace(name=cog.ruta("2026_04", "red"), updated=ahora - dt.timedelta(minutes=30)),
        types.SimpleNamespace(name=cog.ruta("2026_04", "nir"), updated=ahora - dt.timedelta(hours=3)),
        types.SimpleNamespace(name=cog.ruta("2026_03", "red"), updated=ahora - dt.timedelta(minutes=30)),
    ])


def test_recientes_solo_los_pedidos_y_recién_subidos(monkeypatch):
    _blobs(monkeypatch)
    assert cog.recientes([("2026_04", "red"), ("2026_04", "nir")]) == ["image_colombia_fire_sentinel2_minnbr_red_2026_04_cog.tif"]


def test_disponibles_son_los_mes_banda_del_bucket(monkeypatch):
    _blobs(monkeypatch)
    assert cog.disponibles() == {("2026_04", "red"), ("2026_04", "nir"), ("2026_03", "red")}


def test_ventana_avisa_si_el_cog_cambio_durante_la_lectura():
    # La lectura fija la generación del COG (get_blob): si lo reemplazan, GCS responde 404 y los offsets del
    # encabezado ya no valen. Sale cog.Cambio para que M_1 salte solo esa tabla.
    c = object.__new__(cog.Cog)
    c.bytes_leidos = 0
    c.p0 = types.SimpleNamespace(tilelength=512, tilewidth=512, imagewidth=512, dtype="uint8",
                                 dataoffsets=[0], databytecounts=[10])

    def leer_rango(off, n):
        raise NotFound("generation vieja")
    c.f = types.SimpleNamespace(leer_rango=leer_rango, blob=types.SimpleNamespace(name="nir_2025_09_cog.tif"))
    with pytest.raises(cog.Cambio, match="nir_2025_09_cog.tif cambió"):
        c.ventana(0, 0, 512, 512)


def test_cliente_guarda_conexiones_para_todos_los_hilos(monkeypatch):
    """Con 16 hilos y la reserva de 10 de requests, Colab imprimía 'Connection pool is full' sin parar."""
    import requests

    class Falso:
        def __init__(self, project=None, credentials=None):
            self._http = requests.Session()
    monkeypatch.setattr(cog.storage, "Client", Falso)
    monkeypatch.setattr(cog, "_cliente", None)
    monkeypatch.setattr(cog, "_credenciales", object())
    c = CLIENTE_REAL()
    assert c._http.get_adapter("https://storage.googleapis.com/")._pool_maxsize >= 32
