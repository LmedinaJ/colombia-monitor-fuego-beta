"""Los comandos del PC (pc/clasificar.py y pc/entrenar.py), sin red: GEE, el bucket y los modelos son de mentira."""
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from colab import M_0_parametros_autenticacion as m0
from colab import M_1_muestras as m1
from colab import M_3_clasificar as m3
from colab.nucleo import cog
from pc import clasificar, entrenar


# --- clasificar.py ----------------------------------------------------------------------------------------------------
def test_argumentos_de_clasificar():
    a = clasificar.argumentos(["--modelo", "m", "--regiones", "11", "13", "--meses", "2026_01"])
    assert a.regiones == [11, 13] and a.meses == ["2026_01"] and a.umbral is None and not a.reemplazar
    assert a.registros == clasificar.AQUI / "registros" and a.proyecto == "mapbiomas-fire-485203"
    for malos in (["--meses", "2026-01"], ["--meses", "2026_13"], ["--meses", "2026_01", "--umbral", "55"],
                  ["--meses", "2026_01", "--hilos", "0"]):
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
    (None, False, "clasificar"), (("m1", 0.5), False, "ya estaba"), (("m1", 0.5), True, "ya estaba"),
    (("m1", 0.55), False, "saltada"), (("m1", 0.55), True, "reemplazar"),       # mismo modelo, otro umbral
    (("m0", 0.5), False, "saltada"), (("m0", 0.5), True, "reemplazar"),
    (("", None), False, "saltada"), (("m1", None), False, "saltada")])
def test_decidir(previo, reemplazar, esperado):
    assert clasificar.decidir(previo, "m1", 0.5, reemplazar) == esperado


def test_modelo_previo_distingue_no_existe_de_error(monkeypatch):
    import sys
    import types
    respuestas = {}
    ee = types.SimpleNamespace(data=types.SimpleNamespace(getInfo=lambda id_: respuestas[id_.rsplit("/", 1)[1]]))
    monkeypatch.setitem(sys.modules, "ee", ee)

    def falla(id_):
        raise RuntimeError("cuota")
    respuestas.update({"r19_2026-01": None, "r19_2026-02": {"properties": {"model": "m1", "umbral": 0.5}},
                       "r19_2026-03": {"properties": {}}})
    assert clasificar.modelo_previo(19, "2026_01") is None
    assert clasificar.modelo_previo(19, "2026_02") == ("m1", 0.5)
    assert clasificar.modelo_previo(19, "2026_03") == ("", None)
    ee.data.getInfo = falla
    with pytest.raises(RuntimeError):
        clasificar.modelo_previo(19, "2026_01")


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


def test_una_salta_o_reemplaza_segun_la_imagen_que_ya_esta(almacen, monkeypatch):
    meta = {"modelo": "m1", "bioma": "Andes", "regiones": [19]}
    subidas = []
    monkeypatch.setattr(m3, "geometria_region", lambda n: box(0, 0, 1, 1))
    monkeypatch.setattr(m3, "tiles_region", lambda geom: [(0, 0)])
    monkeypatch.setattr(m3, "clasificar_region", lambda *a, **k: {"objetos": ["t0_0.tif"], "ha": 3.0})
    monkeypatch.setattr(m3, "subir", lambda objetos, meta, umbral, region, mes, reemplazar, aviso:
                        subidas.append(reemplazar) or True)
    for previo, reemplazar, esperado in [(None, False, "hecha"), (("m1", 0.5), False, "ya estaba"),
                                         (("m0", 0.5), False, "saltada"), (("m0", 0.5), True, "hecha"),
                                         (("m1", 0.6), False, "saltada"), (("m1", 0.6), True, "hecha")]:
        monkeypatch.setattr(clasificar, "modelo_previo", lambda region, mes, p=previo: p)
        assert clasificar.una("bosque", meta, 0.5, 19, "2026_01", reemplazar, 1, lambda *_: None) == esperado
    assert subidas == [False, True, True]        # solo clasificó y subió tres veces; las dos últimas, pisando


def test_main_sigue_con_las_demas_y_sale_con_1_si_algo_falla(almacen, monkeypatch, tmp_path, capsys):
    meta = {"modelo": "rf_macro_Orinoquia_x-v1", "bioma": "Orinoquia", "regiones": [11, 13], "umbral": 0.55}
    monkeypatch.setattr(m0, "autenticar", lambda proyecto: m0.ESTADO.update(ingesta_ok=True))
    monkeypatch.setattr(m3, "modelos", lambda: [meta])
    monkeypatch.setattr(m3, "cargar_modelo", lambda meta, hilos: "bosque")
    monkeypatch.setattr(m3, "insumos_faltantes", lambda mes: [("2026_02", "nir")] if mes == "2026_02" else [])
    monkeypatch.setattr(cog, "recientes", lambda claves, horas=2: [])
    monkeypatch.setattr(clasificar.time, "sleep", lambda s: None)

    def una(modelo, meta, umbral, region, mes, reemplazar, hilos, aviso):
        if region == 13:
            raise ConnectionError("se cayó la red")
        return "hecha"
    monkeypatch.setattr(clasificar, "una", una)
    registros = tmp_path / "registros"
    codigo = clasificar.main(["--modelo", "rf_macro_Orinoquia_x-v1", "--regiones", "11", "13",
                              "--meses", "2026_01", "2026_02", "--registros", str(registros)])
    salida = capsys.readouterr().out
    assert codigo == 1
    assert "hecha: r11 2026_01" in salida and "falló: r13 2026_01, r11 2026_02, r13 2026_02" in salida
    assert "se cayó la red" in (registros / "r13_2026_01.log").read_text(encoding="utf-8")
    assert "faltan" in (registros / "r11_2026_02.log").read_text(encoding="utf-8")


def test_prueba_clasifica_un_trozo_sin_subir_nada(almacen, monkeypatch, capsys):
    meta = {"modelo": "rf_macro_Orinoquia_x-v1", "bioma": "Orinoquia", "regiones": [14], "umbral": 0.55}
    monkeypatch.setattr(m0, "autenticar", lambda proyecto: None)
    monkeypatch.setattr(m3, "modelos", lambda: [meta])
    monkeypatch.setattr(m3, "cargar_modelo", lambda meta, hilos: "bosque")
    monkeypatch.setattr(m3, "insumos_faltantes", lambda mes: [])
    monkeypatch.setattr(m3, "geometria_region", lambda n: box(-71, 5, -70, 6))
    vistas = []

    def vista(modelo, umbral, mes, lat, lon, hilos):
        vistas.append((umbral, mes, round(lat, 1), round(lon, 1)))
        b = np.zeros((3, 10, 10), np.int16)
        b[0, :2] = 1
        return b, (0, 0)
    monkeypatch.setattr(m3, "vista_rapida", vista)
    monkeypatch.setattr(clasificar, "una", lambda *a: pytest.fail("--prueba no debe clasificar regiones"))
    assert clasificar.main(["--modelo", "rf_macro_Orinoquia_x-v1", "--regiones", "14", "--meses", "2026_10",
                            "--prueba"]) == 0
    assert vistas == [(0.55, "2026_10", 5.5, -70.5)]
    assert "Prueba OK" in capsys.readouterr().out


def _arma_prueba(monkeypatch, autenticar):
    meta = {"modelo": "rf_macro_Orinoquia_x-v1", "bioma": "Orinoquia", "regiones": [14], "umbral": 0.55}
    monkeypatch.setattr(m0, "autenticar", autenticar)
    monkeypatch.setattr(m3, "modelos", lambda: [meta])
    monkeypatch.setattr(m3, "cargar_modelo", lambda meta, hilos: "bosque")
    monkeypatch.setattr(m3, "insumos_faltantes", lambda mes: [])
    monkeypatch.setattr(m3, "geometria_region", lambda n: box(-71, 5, -70, 6))
    monkeypatch.setattr(m3, "vista_rapida", lambda *a, **k: (np.zeros((3, 10, 10), np.int16), (0, 0)))
    return ["--modelo", "rf_macro_Orinoquia_x-v1", "--regiones", "14", "--meses", "2026_10", "--prueba"]


def test_prueba_avisa_si_la_cuenta_no_podra_subir(almacen, monkeypatch, capsys):
    def sin_permiso(proyecto):
        m0.ESTADO["ingesta_ok"] = False
    monkeypatch.setitem(m0.ESTADO, "ingesta_ok", None)
    args = _arma_prueba(monkeypatch, sin_permiso)
    assert clasificar.main(args) == 1
    assert "Storage Object Viewer" in capsys.readouterr().out


def test_login_que_falta_sale_con_una_linea(almacen, monkeypatch):
    def sin_login(proyecto):
        raise RuntimeError("Corre una vez: earthengine authenticate")
    monkeypatch.setattr(m0, "autenticar", sin_login)
    with pytest.raises(SystemExit, match="earthengine authenticate"):
        clasificar.main(["--modelo", "x", "--regiones", "14", "--meses", "2026_10"])


# --- entrenar.py ------------------------------------------------------------------------------------------------------
def test_zona():
    biomas = {"Orinoquia": {"10": "a", "11": "b"}, "Andes": {"19": "c"}}
    assert entrenar.zona("Orinoquia", biomas) == ("Orinoquia", [10, 11])
    assert entrenar.zona("r11-r10", biomas) == ("Orinoquia", [10, 11])
    for mala, error in [("r10-r19", "mismo bioma"), ("r99", "no existen"), ("Orinokia", "no es un bioma")]:
        with pytest.raises(SystemExit, match=error):
            entrenar.zona(mala, biomas)


def test_versiones_por_defecto_como_el_colab():
    t = pd.DataFrame({"region": [19, 19, 19, 31], "version": ["0001", "0004", "0023", "0001"]})
    assert entrenar.versiones(t, [19], {"0023": "fuera"}) == ["0001", "0004"]


def test_prueba_guarda_fuera_de_la_lista_de_modelos(almacen, monkeypatch):
    from test_entrenar import _tres_meses
    real = m0.MODELOS
    monkeypatch.setattr(m0, "MODELOS", real)                  # el teardown devuelve las rutas de verdad
    monkeypatch.setattr(m0, "BORRABLE", m0.BORRABLE)
    monkeypatch.setattr(m1, "preparar", lambda hilos: None)    # las tablas de mentira ya están en la biblioteca
    t = _tres_meses()
    entrenar.a_pruebas()
    nombre = entrenar.entrenar_zona("r19", t, hilos=1)
    assert nombre.startswith("rf_macro_Andes_") and m0.leer(f"{real}/_pruebas/{nombre}.json")
    assert m0.listar(f"{real}/_pruebas/_parciales/") == []       # guardar() borró los bosques de grupo
    monkeypatch.setattr(m0, "MODELOS", real)                  # como en otro proceso: clasificar.py no la ve
    assert m3.modelos() == []


def test_prueba_deja_borrar_sus_bosques_de_grupo(monkeypatch):
    monkeypatch.setattr(m0, "MODELOS", m0.MODELOS)
    monkeypatch.setattr(m0, "BORRABLE", m0.BORRABLE)
    parciales = f"{m0.MODELOS}/_pruebas/_parciales/x/"
    with pytest.raises(ValueError, match="borrar solo dentro"):
        m0.borrar(parciales)
    entrenar.a_pruebas()
    with pytest.raises(RuntimeError, match="bucket real"):        # pasó el control; lo frena el guardia de las pruebas
        m0.borrar(parciales)


def test_main_corta_antes_de_autenticar_si_la_zona_esta_mal(monkeypatch):
    monkeypatch.setattr(m0, "autenticar", lambda proyecto: pytest.fail("no debió autenticar"))
    with pytest.raises(SystemExit, match="no es un bioma"):
        entrenar.main(["Orinokia"])


def test_main_reintenta_la_zona_que_falla(monkeypatch, capsys):
    t = pd.DataFrame({"tabla": ["samples_0001_colombia_r19_x_2024_01"], "version": ["0001"],
                      "region": pd.array([19], dtype="Int64"), "mes": ["2024_01"], "generation": [1]})
    monkeypatch.setattr(m0, "autenticar", lambda proyecto: None)
    monkeypatch.setattr(m1, "tablas", lambda: t)
    monkeypatch.setattr(entrenar.time, "sleep", lambda s: None)
    llamadas = []

    def entrenar_zona(nombre, t, hilos):
        llamadas.append(nombre)
        if len(llamadas) == 1:
            raise ConnectionError("red")
        return "rf_macro_Andes_x-v1"
    monkeypatch.setattr(entrenar, "entrenar_zona", entrenar_zona)
    assert entrenar.main(["r19"]) == 0
    assert llamadas == ["r19", "r19"] and "Fallaron: ninguna" in capsys.readouterr().out
