"""El random forest del monitor y lo que se arma con él: grupos de meses, la curva del umbral y la unión de bosques.

Hiperparámetros: por defecto los de smileRandomForest de GEE (100 árboles, raíz de p variables por corte, hojas de 1,
la mitad de los datos por árbol); el formulario de M_2 deja cambiarlos. Siempre todo el fuego y todo el no fuego
(decisión del usuario, 7 y 10-dic). El muestreo no es idéntico al de GEE: sklearn saca la mitad de las filas CON
reemplazo (bootstrap), y SMILE la mitad SIN reemplazo y por clase.
"""
import copy
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ARBOLES = 100
HIPER_GEE = {"arboles": ARBOLES, "max_features": "sqrt", "hoja": 1, "fraccion": 0.5}
GRUPOS = 5
UMBRALES = np.round(np.arange(0.01, 1.0, 0.01), 2)
PASOS = np.round(np.arange(0.05, 0.951, 0.05), 2)     # el control del umbral: con 20 árboles no distingue más fino


def modelo(arboles=ARBOLES, semilla=0, hilos=-1, max_features="sqrt", hoja=1, fraccion=0.5):
    return RandomForestClassifier(n_estimators=arboles, max_features=max_features, min_samples_leaf=hoja,
                                  bootstrap=True, max_samples=fraccion, random_state=semilla, n_jobs=hilos)


def grupos(meses):
    """Los meses en orden, repartidos de a uno entre G = mín(5, meses) grupos: cada grupo mezcla años y estaciones."""
    meses = sorted(set(meses))
    g = min(GRUPOS, len(meses))
    return {m: i % g for i, m in enumerate(meses)}


def arboles_por_grupo(g, arboles=ARBOLES):
    return math.ceil(arboles / g)


def _hasta(p, w):
    """Para cada umbral: fracción de w (ponderada) cuya probabilidad no lo pasa."""
    o = np.argsort(p, kind="stable")
    acum = np.concatenate([[0.0], np.cumsum(w[o])])
    return acum[np.searchsorted(p[o], UMBRALES, side="right")] / acum[-1]


def tasas(prob, fire, peso):
    """Por umbral: fuego perdido (cada polígono pesa igual) y no fuego marcado (por píxel: escala al territorio).
    Fuego = probabilidad MAYOR que el umbral, la misma regla del mapa (M_3.codificar)."""
    f = fire == 1
    nan = np.full(len(UMBRALES), np.nan)
    perdido = _hasta(prob[f], peso[f]) if f.any() else nan
    marcado = 1 - _hasta(prob[~f], np.ones((~f).sum())) if (~f).any() else nan
    return perdido, marcado


def filas_curva(prob, fire, peso, mes_idx, meses):
    """(mes, umbral, perdido, marcado) de predicciones fuera de grupo. `mes_idx`: índice en `meses` de cada píxel."""
    if len(mes_idx) == 0:
        return pd.DataFrame({"mes": pd.Series([], dtype=object), "umbral": pd.Series([], dtype="float64"),
                             "perdido": pd.Series([], dtype="float64"), "marcado": pd.Series([], dtype="float64")})
    partes = []
    for j in np.unique(mes_idx):
        s = mes_idx == j
        perdido, marcado = tasas(prob[s], fire[s], peso[s])
        partes.append(pd.DataFrame({"mes": meses[j], "umbral": UMBRALES, "perdido": perdido, "marcado": marcado}))
    return pd.concat(partes, ignore_index=True)


def precision(perdido, marcado, pi):
    """De lo marcado como fuego, la fracción que es fuego si el fuego cubre `pi` del territorio."""
    acierto = (1 - perdido) * pi
    return acierto / (acierto + marcado * (1 - pi))


def curva(filas, prevalencia):
    """Promedio de los meses por umbral: f1, perdido, marcado y precisión. `prevalencia`: {mes: pi}. Los meses sin
    fuego o sin no fuego no miden la curva y se dejan fuera.
    F1: promedio de la F1 de cada mes (como el ajuste). Precisión: la de las tasas promedio, para que la curva que se
    muestra no salte."""
    r = filas.dropna(subset=["perdido", "marcado"]).copy()
    r["pi"] = r["mes"].map(prevalencia)
    prec = precision(r["perdido"], r["marcado"], r["pi"])
    sens = 1 - r["perdido"]
    r["f1"] = (2 * prec * sens / (prec + sens)).fillna(0)
    c = r.groupby("umbral")[["f1", "perdido", "marcado", "pi"]].mean()
    c["precision"] = precision(c["perdido"], c["marcado"], c["pi"])
    return c[["f1", "perdido", "marcado", "precision"]]


def umbral_inicial(c):
    """El umbral de mayor F1 de la curva entre los que ofrece el control (0,05 a 0,95)."""
    return float(c.loc[c.index.isin(PASOS), "f1"].idxmax())


def unir(bosques):
    """Un solo bosque con los árboles de todos: su probabilidad es el promedio de todos los árboles.
    Sirve para predecir, guardar y cargar; no para estimators_samples_, oob ni warm_start."""
    for b in bosques:
        if list(b.classes_) != [0, 1]:
            raise ValueError("un bosque se entrenó sin alguna de las dos clases")
        if b.n_features_in_ != bosques[0].n_features_in_:
            raise ValueError("los bosques no tienen las mismas variables: no se pueden unir")
    m = copy.copy(bosques[0])
    m.estimators_ = [e for b in bosques for e in b.estimators_]
    m.n_estimators = len(m.estimators_)
    return m


def probabilidad(m, X, trozo=1_000_000):
    """Probabilidad de fuego por trozos (predecir 40 M de píxeles de una vez duplica la memoria)."""
    if len(X) == 0:
        return np.zeros(0)
    return np.concatenate([m.predict_proba(X[i:i + trozo])[:, 1] for i in range(0, len(X), trozo)])


def estimar(px):
    """(minutos mínimos, máximos, GB de RAM) de entrenar `px` píxeles con 2 núcleos. Medido el 7-dic en el PC (spec
    2.3): 1,5-3 min por millón; el Colab rinde algo menos, de ahí el 3,5.
    RAM: la recta vieja (0,6 + 0,16 por millón) dejaba a Valles y Andes ~20 % por debajo de lo medido (2,9 y 4,3 GB);
    además el entrenamiento por grupos (M_2) copia X sin el grupo, ~0,04 GB por millón de píxeles. En Caribe
    completo el pico es ~9 GB."""
    return 1.5 * px / 1e6, 3.5 * px / 1e6, 1.0 + 0.2 * px / 1e6
