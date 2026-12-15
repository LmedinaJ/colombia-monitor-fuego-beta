"""Los comandos del PC (pc/clasificar.py y pc/entrenar.py), sin red: GEE, el bucket y los modelos son de mentira."""
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from colab import M_0_parametros_autenticacion as m0
from colab import M_1_muestras as m1
from colab import M_3_clasificar as m3
from colab.nucleo import cog
from pc import clasificar


# --- clasificar.py ----------------------------------------------------------------------------------------------------
def test_argumentos_de_clasificar():
    a = clasificar.argumentos(["--modelo", "m", "--regiones", "11", "13", "--meses", "2026_01"])
    assert a.regiones == [11, 13] and a.meses == ["2026_01"] and a.umbral is None and not a.reemplazar
    assert a.registros == clasificar.AQUI / "registros" and a.proyecto == "mapbiomas-colombia"
    for malos in (["--meses", "2026-01"], ["--meses", "2026_13"], ["--meses", "2026_01", "--umbral", "55"]):
        with pytest.raises(SystemExit):
            clasificar.argumentos(["--modelo", "m", "--regiones", "11"] + malos)
    with pytest.raises(SystemExit):                               # --modelo es obligatorio
        clasificar.argumentos(["--regiones", "11", "--meses", "2026_01"])


def test_buscar_modelo_lista_los_que_hay():
    ms = [{"modelo": "rf_macro_Andes_a-v1"}, {"modelo": "rf_macro_Caribe_b-v1"}]
    assert clasificar.buscar_modelo("rf_macro_Caribe_b-v1", ms) is ms[1]
    with pytest.raises(SystemExit, match="rf_macro_Andes_a-v1"):
        clasificar.buscar_modelo("rf_macro_Amazonia_descartado-v1", ms)


def test_validar_regiones():
    biomas = {"Amazonia": {"1": "a", "5": "b"}, "Andes": {"31": "c"}}
    meta = {"modelo": "m", "bioma": "Amazonia", "regiones": [1]}
    assert clasificar.validar_regiones(meta, [1, 5], biomas) == [5]           # r05: del bioma, pero el modelo no la vio
    with pytest.raises(SystemExit, match=r"\[31\]"):
        clasificar.validar_regiones(meta, [1, 31], biomas)


@pytest.mark.parametrize("previo, reemplazar, esperado", [
    (None, False, "clasificar"), ("m1", False, "ya estaba"), ("m1", True, "ya estaba"),
    ("m0", False, "saltada"), ("m0", True, "reemplazar"), ("", False, "saltada")])
def test_decidir(previo, reemplazar, esperado):
    assert clasificar.decidir(previo, "m1", reemplazar) == esperado


def test_con_reintentos():
    intentos, avisos = [], []

    def falla_dos_veces():
        intentos.append(1)
        if len(intentos) < 3:
            raise ConnectionError("red")
        return "hecha"
    assert clasificar.con_reintentos(falla_dos_veces, espera=0, aviso=avisos.append) == "hecha"
    assert len(intentos) == 3 and len(avisos) == 2 and "ConnectionError: red" in avisos[0]

    def siempre():
        raise ConnectionError("sin red")
    with pytest.raises(ConnectionError):
        clasificar.con_reintentos(siempre, espera=0, aviso=avisos.append)
