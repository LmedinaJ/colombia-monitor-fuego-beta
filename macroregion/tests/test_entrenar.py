import io

import numpy as np
import pytest
import pandas as pd

from colab import M_0_parametros_autenticacion as m0
from colab import M_1_muestras as m1
from colab import M_2_entrenar as m2
from colab.nucleo import rf
from colab.nucleo import variables as va


def _tabla(tabla, region, gen, n, fuego, rng):
    """Un parquet de la biblioteca con píxeles de mentira: el fuego tiene el NBR más bajo (algo que aprender) y el 10 %
    de los píxeles no tiene ventana de 3 meses (NaN), como pasa en los Andes."""
    fire = (np.arange(n) < fuego).astype(np.int8)
    X = rng.normal(size=(n, 13)).astype(np.float32)
    X[:, va.VARIABLES.index("NBR_min")] -= 2 * fire
    X[rng.random(n) < 0.1, va.VARIABLES.index("NBR_3m_pre")] = np.nan
    d = pd.concat([pd.DataFrame({"pol": (np.arange(n) // 10).astype(np.int32), "fila": np.arange(n, dtype=np.int32),
                                 "col": np.full(n, gen, np.int32), "fire": fire}),
                   pd.DataFrame(X, columns=va.VARIABLES)], axis=1)
    buf = io.BytesIO()
    d.to_parquet(buf, index=False)
    m0.escribir(m1.objeto_pixeles(tabla, region, gen), buf.getvalue())


def _tres_meses():
    rng = np.random.default_rng(0)
    filas = []
    for k, mes in enumerate(["2024_01", "2024_02", "2024_03"]):
        tabla = f"samples_0001_colombia_r19_x_{mes}"
        _tabla(tabla, 19, 100 + k, 500, 50, rng)
        filas.append({"tabla": tabla, "version": "0001", "region": 19, "mes": mes, "generation": 100 + k})
    return pd.DataFrame(filas)


def _callado(*_):
    pass


def test_sin_repetidos():
    # 5 dos veces con la misma clase: una; 7 con las dos clases: ninguna
    assert m2._sin_repetidos(np.array([5, 3, 5, 7, 7, 9]), np.array([1, 0, 1, 0, 1, 0], np.int8)).tolist() == [0, 1, 5]


def test_cargar_cuenta_una_vez_los_pixeles_repetidos(almacen):
    rng = np.random.default_rng(0)
    _tabla("samples_0001_colombia_r19_x_2024_01", 19, 1, 100, 20, rng)
    _tabla("samples_0004_colombia_r19_x_2024_01", 19, 1, 30, 0, rng)          # filas 0-29 de nuevo, mismo mes
    t = pd.DataFrame({"tabla": ["samples_0001_colombia_r19_x_2024_01", "samples_0004_colombia_r19_x_2024_01"],
                      "region": [19, 19], "mes": ["2024_01"] * 2, "generation": [1, 1]})
    X, y, pol, mes, meses = m2.cargar(t)
    # filas 0-19: fuego en la 0001 y no fuego en la 0004 → fuera; 20-29: no fuego en las dos → una vez
    assert len(y) == 80 and y.sum() == 0 and meses == ["2024_01"] and X.shape == (80, 13)


def test_entrenar_retoma_y_une(almacen, monkeypatch):
    t = _tres_meses()
    ajustes, original = [], rf.modelo
    monkeypatch.setattr(rf, "modelo", lambda *a, **k: ajustes.append(k) or original(*a, **k))
    r = m2.entrenar(t, "Andes", hilos=1, aviso=_callado)
    assert len(ajustes) == 3 and len(r["modelo"].estimators_) == 3 * 34
    assert (r["px_fuego"], r["px_no_fuego"], r["meses"]) == (150, 1350, ["2024_01", "2024_02", "2024_03"])
    assert r["curva"]["f1"].notna().all() and set(r["curva"].index) <= set(rf.UMBRALES)
    r2 = m2.entrenar(t, "Andes", hilos=1, aviso=_callado)                     # mismas entradas: retoma
    x = np.zeros((1, 13), np.float32)
    assert len(ajustes) == 3 and np.allclose(rf.probabilidad(r2["modelo"], x), rf.probabilidad(r["modelo"], x))


def test_otros_hiperparametros_no_reusan_bosques(almacen, monkeypatch):
    t = _tres_meses()
    ajustes, original = [], rf.modelo
    monkeypatch.setattr(rf, "modelo", lambda *a, **k: ajustes.append(k) or original(*a, **k))
    m2.entrenar(t, "Andes", hilos=1, aviso=_callado)
    r = m2.entrenar(t, "Andes", hiper={**rf.HIPER_GEE, "arboles": 30, "hoja": 3}, hilos=1, aviso=_callado)
    assert len(ajustes) == 6 and ajustes[-1]["hoja"] == 3 and len(r["modelo"].estimators_) == 30
    assert r["hiper"]["hoja"] == 3


def test_formulario_de_hiperparametros(almacen):
    m0.ESTADO["zona"] = {"bioma": "Andes", "regiones": [19]}
    f = m2.formulario_hiperparametros()
    assert m0.ESTADO["hiper"] == rf.HIPER_GEE and "0.93" in f.info.value
    f.hoja.value = 5
    f.max_features.value = "6"
    assert m0.ESTADO["hiper"]["hoja"] == 5 and m0.ESTADO["hiper"]["max_features"] == 6


import json

import joblib


def test_guardar_y_nombre(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    t = _tres_meses()
    r = m2.entrenar(t, "Andes", hilos=1, aviso=_callado)
    assert m0.listar(f"{m0.MODELOS}/_parciales/") != []
    n1 = m2.guardar(r, t, [19], "Andes", 0.85, completo=False, hoy="2026-12-10")
    n2 = m2.guardar(r, t, [19], "Andes", 0.85, completo=False, hoy="2026-12-10")
    assert (n1, n2) == ("rf_macro_Andes_20261210_r19-v1", "rf_macro_Andes_20261210_r19-v2")
    assert m2.nombre_modelo("Andes", [15, 16], True, "2026-12-10") == "rf_macro_Andes_20261210-v1"
    meta = json.loads(m0.leer(f"{m0.MODELOS}/{n1}.json"))
    assert meta["umbral"] == 0.85 and meta["variables"] == va.VARIABLES and meta["variables_version"] == "v2_luis"
    assert meta["uso"] == "mensual" and meta["umbral_referencia"] == 0.93 and meta["hiperparametros"] == rf.HIPER_GEE
    assert [x["generation"] for x in meta["tablas"]] == [100, 101, 102] and len(meta["curva"]) == len(rf.UMBRALES)
    assert m0.listar(f"{m0.MODELOS}/_parciales/") == []              # los bosques de grupo se borran al guardar
    assert len(joblib.load(io.BytesIO(m0.leer(f"{m0.MODELOS}/{n1}.joblib"))).estimators_) == 102


def test_elegir_umbral_guarda(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    t = _tres_meses()
    # entrenado lleva su propia zona y tablas (como lo deja entrenar_zona)
    m0.ESTADO["entrenado"] = {**m2.entrenar(t, "Andes", hilos=1, aviso=_callado), "tablas": t,
                              "zona": {"bioma": "Andes", "regiones": [19]}}
    f = m2.elegir_umbral()
    f.control.value = 0.7
    assert m0.ESTADO["umbral"] == 0.7 and "Umbral 0.70" in f.numeros.value and "Referencia 0.93" in f.numeros.value
    f.boton.click()
    assert m0.ESTADO["modelo"].startswith("rf_macro_Andes_")


def test_un_solo_mes_sin_curva(almacen):
    rng = np.random.default_rng(0)
    _tabla("samples_0001_colombia_r19_x_2024_01", 19, 1, 500, 50, rng)
    t = pd.DataFrame([{"tabla": "samples_0001_colombia_r19_x_2024_01", "version": "0001", "region": 19,
                       "mes": "2024_01", "generation": 1}])
    r = m2.entrenar(t, "Andes", hilos=1, aviso=_callado)
    assert r["curva"] is None and len(r["modelo"].estimators_) == rf.HIPER_GEE["arboles"]
    m0.ESTADO["entrenado"] = {**r, "tablas": t, "zona": {"bioma": "Andes", "regiones": [19]}}
    f = m2.elegir_umbral()
    assert f.control.value == 0.93 and "Un solo mes" in f.numeros.value


def test_fuego_en_un_solo_mes_falla_antes_de_entrenar(almacen, monkeypatch):
    rng = np.random.default_rng(0)
    filas = []
    for k, mes in enumerate(["2024_01", "2024_02", "2024_03"]):
        tabla = f"samples_0001_colombia_r19_x_{mes}"
        _tabla(tabla, 19, 100 + k, 500, 50 if k == 0 else 0, rng)
        filas.append({"tabla": tabla, "version": "0001", "region": 19, "mes": mes, "generation": 100 + k})
    monkeypatch.setattr(rf, "modelo", lambda *a, **k: pytest.fail("no debía entrenar"))
    with pytest.raises(RuntimeError, match="fuego"):
        m2.entrenar(pd.DataFrame(filas), "Andes", hilos=1, aviso=_callado)


def test_bosque_parcial_dañado_se_reentrena(almacen):
    t = _tres_meses()
    r = m2.entrenar(t, "Andes", hilos=1, aviso=_callado)
    m0.escribir(f"{m0.MODELOS}/_parciales/{r['huella']}/g1.joblib", b"basura")
    avisos = []
    r2 = m2.entrenar(t, "Andes", hilos=1, aviso=avisos.append)
    assert any("dañado" in a for a in avisos) and len(r2["modelo"].estimators_) == 3 * 34


def test_nombre_ignora_versiones_raras(almacen):
    m0.escribir(f"{m0.MODELOS}/rf_macro_Andes_20261210_r19-v2_prueba.joblib", b"x")
    assert m2.nombre_modelo("Andes", [19], False, "2026-12-10") == "rf_macro_Andes_20261210_r19-v1"


def test_guardar_no_pisa_un_nombre_ocupado(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    t = _tres_meses()
    r = m2.entrenar(t, "Andes", hilos=1, aviso=_callado)
    ocupado = f"{m0.MODELOS}/rf_macro_Andes_20261210_r19-v1.joblib"
    m0.escribir(ocupado, b"ajeno")
    real, llamadas = m2.nombre_modelo, []
    monkeypatch.setattr(m2, "nombre_modelo", lambda *a: llamadas.append(1) or (
        "rf_macro_Andes_20261210_r19-v1" if len(llamadas) == 1 else real(*a)))
    assert m2.guardar(r, t, [19], "Andes", 0.85, completo=False, hoy="2026-12-10") == "rf_macro_Andes_20261210_r19-v2"
    assert m0.leer(ocupado) == b"ajeno"


def test_guardar_usa_las_tablas_entrenadas_aunque_cambie_la_seleccion(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    t = _tres_meses()
    m0.ESTADO.update(zona={"bioma": "Andes", "regiones": [19]}, tablas=t)
    m2.entrenar_zona(hilos=1)
    m0.ESTADO["tablas"] = t.iloc[:1]                     # otra celda cambió la selección después de entrenar
    m0.ESTADO["zona"] = {"bioma": "Andes", "regiones": [19, 20]}
    m0.ESTADO["umbral"] = 0.11                           # y dejó un umbral que no es el del control
    f = m2.elegir_umbral()
    f.control.value = 0.7
    m0.ESTADO["umbral"] = 0.11
    f.boton.click()
    meta = json.loads(m0.leer(f"{m0.MODELOS}/{m0.ESTADO['modelo']}.json"))
    assert [x["generation"] for x in meta["tablas"]] == [100, 101, 102]
    assert meta["regiones"] == [19] and meta["umbral"] == 0.7


def test_completo_ignora_regiones_con_solo_versiones_excluidas(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    t = _tres_meses()
    m0.escribir(f"{m0.MUESTRAS}/samples_0023_colombia_r31_x_2025_10.csv", b"fire,.geo\n")   # solo versión excluida
    for x in t["tabla"]:
        m0.escribir(f"{m0.MUESTRAS}/{x}.csv", b"fire,.geo\n")
    m0.ESTADO["entrenado"] = {**m2.entrenar(t, "Andes", hilos=1, aviso=_callado), "tablas": t,
                              "zona": {"bioma": "Andes", "regiones": [19]}}
    monkeypatch.setattr(m0, "regiones", lambda: {19: ("r19_x", "Andes"), 31: ("r31_y", "Andes")})
    f = m2.elegir_umbral()
    f.boton.click()
    assert "_r19-" not in m0.ESTADO["modelo"]           # "completo": sin regiones en el nombre


def test_huella_distingue_la_region():
    """Una tabla conjunta entra por región (r07 y r08 leen partes distintas): entrenar r07 sola no debe reusar los
    bosques de grupo de r08 sola."""
    t7 = pd.DataFrame({"tabla": ["samples_0001_multi_2_regiones_2022_10"], "generation": [3], "region": [7]})
    assert m2.huella(t7, rf.HIPER_GEE) != m2.huella(t7.assign(region=[8]), rf.HIPER_GEE)
