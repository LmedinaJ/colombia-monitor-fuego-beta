import warnings

import numpy as np
import pandas as pd
import pytest

from colab.nucleo import rf


def test_grupos_reparte_los_meses_en_orden():
    g = rf.grupos(["2025_03", "2024_01", "2024_05", "2025_01", "2024_09", "2025_07", "2025_10"])
    assert g == {"2024_01": 0, "2024_05": 1, "2024_09": 2, "2025_01": 3, "2025_03": 4, "2025_07": 0, "2025_10": 1}
    assert rf.grupos(["2024_01", "2024_02"]) == {"2024_01": 0, "2024_02": 1}       # G = mín(5, meses)
    assert [rf.arboles_por_grupo(g) for g in (5, 3, 2, 1)] == [20, 34, 50, 100]


def test_unir_bosques_promedia_todos_los_arboles():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4)).astype(np.float32)
    y = (X[:, 0] + rng.normal(scale=0.5, size=400) > 0).astype(int)
    bosques = [rf.modelo(arboles=20, semilla=k, hilos=1).fit(X, y) for k in range(5)]
    m = rf.unir(bosques)
    assert len(m.estimators_) == m.n_estimators == 100
    assert np.allclose(rf.probabilidad(m, X), np.mean([b.predict_proba(X)[:, 1] for b in bosques], axis=0))
    assert len(bosques[0].estimators_) == 20              # los bosques originales quedan como estaban


def test_tasas():
    """Dos polígonos de fuego, uno de 1 px (prob 0,9) y otro de 3 px (0,2): cada polígono pesa la mitad.
    Fuego = probabilidad MAYOR que el umbral."""
    perdido, marcado = rf.tasas(np.array([0.9, 0.2, 0.2, 0.2, 0.6, 0.1]), np.array([1, 1, 1, 1, 0, 0]),
                                np.array([1, 1 / 3, 1 / 3, 1 / 3, 1, 1]))
    u = {x: k for k, x in enumerate(rf.UMBRALES)}
    assert np.isclose(perdido[u[0.5]], 0.5) and np.isclose(marcado[u[0.5]], 0.5) and np.isclose(perdido[u[0.1]], 0)
    assert np.isclose(perdido[u[0.2]], 0.5)               # 0,2 no pasa el umbral 0,2
    assert np.isclose(marcado[u[0.6]], 0)                 # 0,6 no pasa 0,6


def test_filas_curva_por_mes():
    f = rf.filas_curva(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1, 0, 1, 0]), np.ones(4), np.array([0, 0, 1, 1]),
                       ["2024_01", "2024_02"])
    assert len(f) == 2 * len(rf.UMBRALES) and set(f["mes"]) == {"2024_01", "2024_02"}
    u = f[(f["mes"] == "2024_02") & (f["umbral"] == 0.5)].iloc[0]
    assert u["perdido"] == 0 and u["marcado"] == 0


def test_curva_y_umbral_inicial():
    filas = pd.DataFrame({"mes": ["2024_01"] * 3 + ["2024_02"] * 3, "umbral": [0.1, 0.5, 0.9] * 2,
                          "perdido": [0.0, 0.2, 0.6, np.nan, np.nan, np.nan], "marcado": [0.1, 0.001, 0.0] * 2})
    c = rf.curva(filas, {"2024_01": 0.01, "2024_02": 0.01})
    assert list(c.index) == [0.1, 0.5, 0.9]                       # el mes sin fuego (perdido NaN) no cuenta
    p = 0.8 * 0.01 / (0.8 * 0.01 + 0.001 * 0.99)
    assert np.isclose(c.loc[0.5, "precision"], p) and np.isclose(c.loc[0.5, "f1"], 2 * p * 0.8 / (p + 0.8))
    assert rf.umbral_inicial(c) == 0.5


def test_estimar():
    a, b, gb = rf.estimar(42.3e6)                     # Caribe completo: medido 69-92 min y 7,4 GB en el PC
    assert a < 69 and b > 92 and 9 < gb < 10


def test_umbral_inicial_solo_entre_los_pasos():
    c = pd.DataFrame({"f1": [0.2, 0.5, 0.9]}, index=[0.1, 0.5, 0.92])
    assert rf.umbral_inicial(c) == 0.5                    # 0,92 rinde más pero el control no lo ofrece


def test_tasas_mes_sin_fuego_o_sin_no_fuego():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        perdido, marcado = rf.tasas(np.array([0.3, 0.7]), np.array([0, 0]), np.ones(2))
        assert np.isnan(perdido).all() and not np.isnan(marcado).any()
        perdido, marcado = rf.tasas(np.array([0.3, 0.7]), np.array([1, 1]), np.ones(2))
        assert np.isnan(marcado).all() and not np.isnan(perdido).any()


def test_probabilidad_por_trozos():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3)).astype(np.float32)
    m = rf.modelo(arboles=10, hilos=1).fit(X, (X[:, 0] > 0).astype(int))
    assert np.allclose(rf.probabilidad(m, X, trozo=7), rf.probabilidad(m, X))
    assert len(rf.probabilidad(m, X[:0])) == 0


def test_filas_curva_vacia():
    f = rf.filas_curva(np.zeros(0), np.zeros(0, dtype=int), np.zeros(0), np.zeros(0, dtype=int), ["2024_01"])
    assert len(f) == 0 and list(f.columns) == ["mes", "umbral", "perdido", "marcado"]
    assert f.dtypes["umbral"] == "float64" and f.dtypes["mes"] == object


def test_curva_precision_de_tasas_promedio():
    """La precisión que se muestra sale de las tasas promedio, no del promedio de las precisiones de cada mes."""
    filas = pd.DataFrame({"mes": ["2024_01", "2024_02"], "umbral": [0.5, 0.5], "perdido": [0.0, 0.9],
                          "marcado": [0.01, 0.0001]})
    c = rf.curva(filas, {"2024_01": 0.01, "2024_02": 0.01})
    assert np.isclose(c.loc[0.5, "precision"], rf.precision(0.45, 0.00505, 0.01))
    por_mes = np.mean([rf.precision(0.0, 0.01, 0.01), rf.precision(0.9, 0.0001, 0.01)])
    assert not np.isclose(c.loc[0.5, "precision"], por_mes)


def test_unir_con_variables_distintas_falla():
    rng = np.random.default_rng(2)
    y = np.array([0, 1] * 20)
    a = rf.modelo(arboles=5, hilos=1).fit(rng.normal(size=(40, 4)), y)
    b = rf.modelo(arboles=5, hilos=1).fit(rng.normal(size=(40, 5)), y)
    with pytest.raises(ValueError):
        rf.unir([a, b])


def test_grupos_ignora_meses_repetidos():
    assert rf.grupos(["2024_01", "2024_01", "2024_02"]) == {"2024_01": 0, "2024_02": 1}


def test_modelo_con_hiperparametros():
    m = rf.modelo(arboles=7, max_features=4, hoja=5, fraccion=0.3, hilos=1)
    p = m.get_params()
    assert (p["n_estimators"], p["max_features"], p["min_samples_leaf"], p["max_samples"]) == (7, 4, 5, 0.3)
    assert rf.modelo().get_params()["min_samples_leaf"] == 1
    assert rf.HIPER_GEE == {"arboles": 100, "max_features": "sqrt", "hoja": 1, "fraccion": 0.5}
    assert rf.arboles_por_grupo(3, arboles=50) == 17
