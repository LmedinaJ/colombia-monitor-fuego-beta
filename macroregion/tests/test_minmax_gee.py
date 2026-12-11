import types
import numpy as np
import pytest

from colab.nucleo import cog
from colab.nucleo import minmax_gee as mg
from colab.nucleo import variables as va


def test_grilla_en_la_esquina_del_tile():
    g = mg.grilla(179 * 512, 282 * 512, 512, 512)
    a = g["affineTransform"]
    assert g["dimensions"] == {"width": 512, "height": 512} and g["crsCode"] == "EPSG:4326"
    assert np.isclose(a["translateX"], cog.TX + 282 * 512 * cog.S)
    assert np.isclose(a["translateY"], cog.TY - 179 * 512 * cog.S)
    assert a["scaleX"] == cog.S and a["scaleY"] == -cog.S


def test_decodificar():
    arr = np.zeros((2, 2), dtype=[("NBR2_min", "<i2"), ("AWEInsh_min", "<i2"), ("BAI_max", "<i2")])
    arr["NBR2_min"] = [[1234, mg.SIN_DATO], [-5000, 0]]
    arr["AWEInsh_min"] = [[-250, mg.SIN_DATO], [0, 1]]
    arr["BAI_max"] = [[32767, mg.SIN_DATO], [15, 0]]
    d = mg.decodificar(arr)
    assert np.isclose(d["NBR2_min"][0, 0], 0.1234) and np.isnan(d["NBR2_min"][0, 1])
    assert np.isclose(d["AWEInsh_min"][0, 0], -0.25) and np.isclose(d["BAI_max"][0, 0], 3276.7)
    assert d["BAI_max"].dtype == np.float32


def test_excluidas_del_mes():
    ids = ["20241005T151711_20241005T151714_T18NWL", "20241105T151711_20241105T151714_T18NWL"]
    assert mg.excluidas_del_mes(ids, "2024_10") == ids[:1]


def test_un_tile_que_no_cabe_se_parte_en_cuatro():
    pedidos = []

    def pedir(f0, c0, alto, ancho):
        pedidos.append((f0, c0, alto))
        if alto == 512:
            raise RuntimeError("User memory limit exceeded.")
        v = np.full((alto, ancho), f0 * 10000 + c0, np.float32)
        return {k: v for k in va.EXTREMOS}

    d = mg.extremos_tile("2025_10", 2, 3, pedir=pedir)
    assert d["NBR2_min"].shape == (512, 512) and len(pedidos) == 5
    assert d["BAI_max"][0, 0] == 1024 * 10000 + 1536 and d["BAI_max"][511, 511] == 1280 * 10000 + 1792


def test_reintenta_lo_pasajero_y_no_lo_demas(monkeypatch):
    monkeypatch.setattr(mg.time, "sleep", lambda s: None)
    n = []

    def pasajero():
        n.append(1)
        if len(n) < 3:
            raise RuntimeError("Too Many Requests: the request rate or concurrency limit was exceeded.")
        return "ok"

    def memoria():
        raise RuntimeError("User memory limit exceeded.")

    assert mg._con_reintentos(pasajero) == "ok" and len(n) == 3
    with pytest.raises(RuntimeError, match="memory"):
        mg._con_reintentos(memoria)


def test_un_tile_que_tarda_de_mas_tambien_se_parte():
    pedidos = []

    def pedir(f0, c0, alto, ancho):
        pedidos.append(alto)
        if alto == 512:
            raise RuntimeError("Computation timed out.")
        return {k: np.full((alto, ancho), 1, np.float32) for k in va.EXTREMOS}

    d = mg.extremos_tile("2025_10", 2, 3, pedir=pedir)
    assert d["NBR2_min"].shape == (512, 512) and pedidos == [512, 256, 256, 256, 256]


def test_los_codigos_http_se_comparan_como_numero_entero(monkeypatch):
    monkeypatch.setattr(mg.time, "sleep", lambda s: None)
    n = []

    def memoria():
        n.append(1)
        raise RuntimeError("User memory limit exceeded (50331648 bytes).")     # lleva "503" dentro del número

    with pytest.raises(RuntimeError, match="memory"):
        mg._con_reintentos(memoria)
    assert len(n) == 1

    m = []

    def http503():
        m.append(1)
        if len(m) < 2:
            raise RuntimeError("HTTP 503: Service Unavailable")
        return "ok"

    assert mg._con_reintentos(http503) == "ok" and len(m) == 2


def test_plazo_de_gee_se_pone_una_vez(monkeypatch):
    # Sin plazo, un pedido a GEE que no responde deja la extracción colgada para siempre (pasó el 10-dic en r11).
    puestos = []
    falso = types.SimpleNamespace(data=types.SimpleNamespace(setDeadline=puestos.append))
    monkeypatch.setattr(mg, "_plazo_puesto", False)
    mg._poner_plazo(falso)
    mg._poner_plazo(falso)
    assert puestos == [mg.PLAZO_MS]
