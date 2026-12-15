"""Entrenamiento por macroregión: todo el fuego y todo el no fuego de las tablas elegidas en bosques de grupo, la
curva del umbral y el guardado del modelo con lo necesario para saber cómo se hizo (spec 2026-12-10, sección 6)."""
import datetime as dt
import hashlib
import io
import json
import os
import re
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from . import M_0_parametros_autenticacion as m0
from . import M_1_muestras as m1
from .nucleo import rf
from .nucleo import variables as va


def _revisar_sklearn():
    """El RF de sklearn acepta NaN (ventanas sin ningún mes con dato) desde la 1.4."""
    import sklearn
    if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 4):
        raise RuntimeError(f"scikit-learn {sklearn.__version__}: hace falta 1.4 o más (el RF acepta las ventanas "
                           "vacías como NaN). En Colab: corre la celda 1 (instala scikit-learn==1.5.2, la de "
                           "pc/requirements.txt) y reinicia el entorno; en el PC: pip install -r "
                           "macroregion/pc/requirements.txt.")


def _sin_repetidos(clave, y):
    """Posiciones a conservar: cada píxel-mes una vez (la primera); si aparece con las dos clases, ninguna."""
    if len(clave) == 0:
        return np.arange(0)
    orden = np.argsort(clave, kind="stable")
    c = clave[orden]
    inicio = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    yy = y[orden]
    una_clase = np.minimum.reduceat(yy, inicio) == np.maximum.reduceat(yy, inicio)
    return np.sort(orden[inicio[una_clase]])


def cargar(t):
    """X (n, 13) float32, y, polígono (clave única en la selección), índice del mes de cada píxel y la lista de meses.
    Un píxel puede estar en dos tablas del mismo mes (un polígono de agua de la 0004 sobre uno de la 0001): cuenta una
    vez y, si queda bajo las dos clases, se descarta (la regla de la extracción del ajuste)."""
    meses = sorted(set(t["mes"]))
    xs, ys, pols, ms, claves = [], [], [], [], []
    for k, f in enumerate(t.itertuples()):
        d = pd.read_parquet(io.BytesIO(m0.leer(m1.objeto_pixeles(f.tabla, f.region, f.generation))),
                            columns=["pol", "fila", "col", "fire"] + va.VARIABLES)
        j = meses.index(f.mes)
        xs.append(d[va.VARIABLES].to_numpy(np.float32))
        ys.append(d["fire"].to_numpy(np.int8))
        pols.append(k * 10**7 + d["pol"].to_numpy(np.int64))
        ms.append(np.full(len(d), j, np.int16))
        # fila y columna caben en 18 bits cada una (la grilla de Colombia tiene < 200 mil filas y columnas)
        claves.append((np.int64(j) << 36) | (d["fila"].to_numpy(np.int64) << 18) | d["col"].to_numpy(np.int64))
    X, y, pol, mes = (np.concatenate(a) for a in (xs, ys, pols, ms))
    quedan = _sin_repetidos(np.concatenate(claves), y)
    if len(quedan) < len(y):
        X, y, pol, mes = X[quedan], y[quedan], pol[quedan], mes[quedan]
    return X, y, pol, mes, meses


def huella(t, hiper):
    """Identifica el entrenamiento por sus entradas: cada tabla con su región (una conjunta entra en partes, una por
    región) y la generation de su CSV, los hiperparámetros y la versión de variables. Con las mismas entradas, los bosques de grupo guardados se reusan y una sesión cortada
    retoma; con otros hiperparámetros, no (serían otro modelo)."""
    claves = {"tablas": sorted([str(a), int(r), int(b)] for a, r, b in zip(t["tabla"], t["region"], t["generation"])),
              "hiper": {k: str(v) for k, v in sorted(hiper.items())}, "variables": va.VERSION}
    return hashlib.sha1(json.dumps(claves, sort_keys=True).encode()).hexdigest()[:16]


def _bosque(hiper, arboles, semilla, hilos):
    return rf.modelo(arboles, semilla=semilla, hilos=hilos, max_features=hiper["max_features"], hoja=hiper["hoja"],
                     fraccion=hiper["fraccion"])


def entrenar(t, bioma, hiper=None, hilos=None, aviso=print):
    """Bosques de grupo: los meses en G = mín(5, meses) grupos. Por grupo, un bosque de ceil(árboles/G) árboles
    entrenado sin ese grupo, que predice sus píxeles: esas predicciones dan la curva, y el modelo final es la unión de
    los G bosques (no hay que entrenar una vez más con todo). Cada bosque se guarda en el bucket al terminar."""
    _revisar_sklearn()
    hiper = dict(hiper or rf.HIPER_GEE)
    hilos = hilos or os.cpu_count()
    X, y, pol, mes, meses = cargar(t)
    a, b, gb = rf.estimar(len(y))
    aviso(f"{len(y) / 1e6:.1f} M px ({int(y.sum()):,} de fuego) de {len(t)} tablas. Con 2 núcleos: ~{a:.0f}–{b:.0f} "
          f"min y ~{gb:.1f} GB de RAM.")
    if gb > 10:
        aviso("Ojo: puede no caber en los 12,7 GB del Colab gratuito. Considera menos regiones.")
    _, inv = np.unique(pol, return_inverse=True)
    peso = 1 / np.bincount(inv)[inv]                       # cada polígono de fuego pesa igual en el fuego perdido
    g = rf.grupos(meses)
    grupo = np.array([g[m] for m in meses], np.int16)[mes]
    G = len(set(g.values()))
    base = {"huella": huella(t, hiper), "hiper": hiper, "meses": meses, "px_fuego": int(y.sum()),
            "px_no_fuego": int(len(y) - y.sum())}
    if G == 1:
        aviso("Un solo mes: no hay otro mes con que medir la curva del umbral. Se entrena un bosque entero.")
        return {**base, "modelo": _bosque(hiper, hiper["arboles"], 0, hilos).fit(X, y), "curva": None}
    for clase, nombre in [(1, "fuego"), (0, "no fuego")]:
        if len(np.unique(grupo[y == clase])) < 2:
            raise RuntimeError(f"Todo el {nombre} cae en un solo grupo de meses: no hay con qué medir la curva. "
                               "Agrega regiones o tablas de otros meses.")
    # La curva solo cuenta los meses con las dos clases (rf.curva descarta el resto): sin 2, queda vacía y el umbral
    # inicial se rompería horas después, con el bosque ya entrenado. Mejor fallar antes de entrenar.
    con_ambas = (np.bincount(mes[y == 1], minlength=len(meses)) > 0) & (np.bincount(mes[y == 0], minlength=len(meses)) > 0)
    if con_ambas.sum() < 2:
        raise RuntimeError("Hacen falta al menos 2 meses con fuego y no fuego para medir la curva del umbral: agrega tablas o regiones.")
    carpeta = f"{m0.MODELOS}/_parciales/{base['huella']}"
    ya = {n.rsplit("/", 1)[-1] for n, _, _ in m0.listar(carpeta + "/")}
    bosques, filas = [], []
    for k in range(G):
        archivo = f"{carpeta}/g{k}.joblib"
        if f"g{k}.joblib" in ya:
            try:
                parte = joblib.load(io.BytesIO(m0.leer(archivo)))
                aviso(f"  grupo {k + 1}/{G}: ya estaba guardado")
            except Exception as e:                      # subida cortada a medias: se reentrena y se sobrescribe
                aviso(f"  grupo {k + 1}/{G}: el guardado estaba dañado ({type(e).__name__}); se entrena de nuevo")
                parte = None
        else:
            parte = None
        if parte is None:
            t0 = dt.datetime.now()
            prueba = grupo == k
            m = _bosque(hiper, rf.arboles_por_grupo(G, hiper["arboles"]), k, hilos).fit(X[~prueba], y[~prueba])
            prob = rf.probabilidad(m, X[prueba])
            parte = {"bosque": m, "filas": rf.filas_curva(prob, y[prueba], peso[prueba], mes[prueba], meses)}
            buf = io.BytesIO()
            joblib.dump(parte, buf, compress=3)
            m0.escribir(archivo, buf.getvalue())
            aviso(f"  grupo {k + 1}/{G}: {(dt.datetime.now() - t0).total_seconds() / 60:.1f} min (guardado)")
        bosques.append(parte["bosque"])
        filas.append(parte["filas"])
    pi = {m: m0.prevalencia(bioma, m) for m in meses}
    c = rf.curva(pd.concat(filas, ignore_index=True), pi)
    if c.empty:
        raise RuntimeError("Hacen falta al menos 2 meses con fuego y no fuego para medir la curva del umbral: agrega tablas o regiones.")
    return {**base, "modelo": rf.unir(bosques), "curva": c}


# --- Celdas del cuaderno -----------------------------------------------------------------------------------------------
def formulario_hiperparametros():
    """Celda 'Hiperparámetros': los de GEE por defecto, editables. Deja ESTADO['hiper']."""
    import ipywidgets as w
    from IPython.display import display
    zona = m0.ESTADO.get("zona")
    if zona is None:
        raise RuntimeError("Primero elige la macroregión (celda de Muestras).")
    h = rf.HIPER_GEE
    arboles = w.IntText(value=h["arboles"], description="Árboles")
    max_features = w.Dropdown(options=[("raíz (3 de 13), como GEE", "sqrt"), ("2", "2"), ("4", "4"), ("6", "6"),
                                       ("todas (13)", "13")], value="sqrt", description="Variables por corte")
    hoja = w.IntText(value=h["hoja"], description="Mínimo por hoja")
    fraccion = w.FloatSlider(value=h["fraccion"], min=0.1, max=1.0, step=0.1, description="Datos por árbol")
    info = w.HTML(m1.html_recomendacion(zona["bioma"]) +
                  "<p>Siempre todo el fuego y todo el no fuego. Tu estudio no encontró mejora con 6 variables por "
                  "corte, y en r19 la hoja de 5 o de 20 no cambió el acierto.</p>")

    def guardar(_=None):
        mf = max_features.value
        m0.ESTADO["hiper"] = {"arboles": int(arboles.value), "max_features": mf if mf == "sqrt" else int(mf),
                              "hoja": int(hoja.value), "fraccion": round(float(fraccion.value), 2)}

    for c in (arboles, max_features, hoja, fraccion):
        c.observe(guardar, names="value")
    raiz = w.VBox([info, arboles, max_features, hoja, fraccion])
    display(raiz)
    guardar()
    return SimpleNamespace(raiz=raiz, info=info, arboles=arboles, max_features=max_features, hoja=hoja,
                           fraccion=fraccion)


def entrenar_zona(hilos=None):
    """Celda 'Entrenar': con las tablas que dejó listas la celda de muestras y los hiperparámetros elegidos."""
    t, zona = m0.ESTADO.get("tablas"), m0.ESTADO.get("zona")
    if t is None or zona is None:
        raise RuntimeError("Primero elige la macroregión y prepara las muestras (celdas de Muestras).")
    hiper = m0.ESTADO.get("hiper", rf.HIPER_GEE)
    with m0.paso("entrenar", regiones=zona["regiones"], tablas=len(t), hiper=hiper):
        # Guarda con el modelo las tablas y la zona con que se entrenó: si luego cambia la selección, guardar no los mezcla.
        r = entrenar(t, zona["bioma"], hiper, hilos)
        m0.ESTADO["entrenado"] = {**r, "tablas": t, "zona": zona}
    print("Listo. En la celda siguiente elige el umbral y guarda el modelo.")


# --- Guardar ----------------------------------------------------------------------------------------------------------
def nombre_modelo(bioma, regiones, completo, hoy):
    """rf_macro_<Bioma>_<AAAAMMDD>[_rNN-rNN]-v<k>. Sin regiones en el nombre si se entrenó con todas las regiones del
    bioma que tienen muestras. El prefijo lo separa de los modelos por región de Luis (rf_rNN_...) en MODELS/; k sigue
    a los ya guardados ese día, para no pisar nada."""
    base = f"rf_macro_{bioma}_{hoy.replace('-', '')}"
    if not completo:
        base += "_" + "-".join(f"r{int(r):02d}" for r in sorted(regiones))
    base += "-v"
    # Solo cuentan los nombres exactos <base><k>.joblib|json: algo como "...-v2_prueba.joblib" no debe confundir la versión
    patron = re.compile(re.escape(base) + r"(\d+)\.(joblib|json)")
    vs = [int(f.group(1)) for n, _, _ in m0.listar(m0.MODELOS + "/") if (f := patron.fullmatch(n.rsplit("/", 1)[-1]))]
    return f"{base}{max(vs, default=0) + 1}"


def guardar(r, t, regiones, bioma, umbral, completo, hoy=None):
    """El modelo (joblib comprimido) y su json en MODELS/; borra los bosques de grupo parciales. Devuelve el nombre."""
    import sklearn
    hoy = hoy or dt.date.today().isoformat()
    buf = io.BytesIO()
    joblib.dump(r["modelo"], buf, compress=3)
    # El bucket es compartido: dos intérpretes pueden elegir el mismo -vK a la vez. nuevo=True falla si ya existe y
    # se recalcula el nombre (listar ya lo ve), en vez de pisar el modelo de otro.
    for intento in range(3):
        nombre = nombre_modelo(bioma, regiones, completo, hoy)
        try:
            m0.escribir(f"{m0.MODELOS}/{nombre}.joblib", buf.getvalue(), nuevo=True)
            break
        except FileExistsError:
            if intento == 2:
                raise
    c = r["curva"]
    meta = {"modelo": nombre, "uso": "mensual", "regiones": sorted(int(x) for x in regiones), "bioma": bioma,
            "meses": r["meses"], "tablas": [{"tabla": a, "region": int(r), "generation": int(b)}
                                          for a, r, b in zip(t["tabla"], t["region"], t["generation"])],
            "px_fuego": r["px_fuego"], "px_no_fuego": r["px_no_fuego"], "no_fuego": "todo",
            "hiperparametros": r["hiper"], "umbral": float(umbral),
            "umbral_referencia": m0.config("recomendaciones").get(bioma, {}).get("umbral"),
            "curva": None if c is None else [{"umbral": float(u), **{k: None if pd.isna(v) else float(v)
                                                                     for k, v in fila.items()}}
                                             for u, fila in c.iterrows()],
            "variables": va.VARIABLES, "variables_version": va.VERSION, "sklearn": sklearn.__version__,
            "usuario": m0.usuario(), "fecha": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    m0.escribir(f"{m0.MODELOS}/{nombre}.json", json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"),
                "application/json")
    m0.borrar(f"{m0.MODELOS}/_parciales/{r['huella']}/")
    return nombre


# --- Celda del umbral -------------------------------------------------------------------------------------------------
def tabla_umbral(c, u, ref):
    """Los números del umbral elegido junto a los de la referencia del estudio y los del 0,5 (HTML). Todos salen de
    ESTA curva (las variables de Luis), no de la del estudio."""
    ref = None if ref is None else round(ref, 2)
    if ref is not None and ref not in c.index:             # la curva solo trae los umbrales de rf.UMBRALES
        ref = None
    columnas = [(f"Umbral {u:.2f}", u)] + ([(f"Referencia {ref:.2f}", ref)] if ref is not None else []) + \
               [("0.50", 0.5)]
    filas = [("F1", "f1", 1), ("Fuego perdido", "perdido", 1), ("No fuego marcado como fuego", "marcado", 3),
             ("Precisión a la prevalencia del bioma", "precision", 1)]
    cab = "".join(f"<th>{n}</th>" for n, _ in columnas)
    cuerpo = "".join(f"<tr><td>{nombre}</td>" + "".join(f"<td>{100 * c.loc[x, col]:.{dec}f} %</td>" for _, x in columnas)
                     + "</tr>" for nombre, col, dec in filas)
    return (f"<table><tr><th></th>{cab}</tr>{cuerpo}</table>"
            "<p>Promedio de los meses, medido en los meses que cada bosque no vio.</p>")


def elegir_umbral():
    """Celda 'Umbral': la curva, un control de 0,05 a 0,95 que arranca en el de mayor F1, y el botón para guardar."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display
    r = m0.ESTADO.get("entrenado")
    if r is None:
        raise RuntimeError("Primero entrena (celda anterior).")
    zona, tablas = r["zona"], r["tablas"]
    ref = m0.config("recomendaciones").get(zona["bioma"], {}).get("umbral")
    c = r["curva"]
    if ref is not None:
        ref = round(ref, 2)
        if c is not None and ref not in c.index:
            ref = None
    inicial = (ref if ref is not None else 0.5) if c is None else rf.umbral_inicial(c)
    control = w.FloatSlider(value=inicial, min=0.05, max=0.95, step=0.01, description="Umbral", readout_format=".2f",
                            continuous_update=False)
    grafico, numeros, salida = w.Output(), w.HTML(), w.Output()
    boton = w.Button(description="Guardar modelo", button_style="primary")

    def dibujar(_=None):
        u = round(control.value, 2)
        m0.ESTADO["umbral"] = u
        if c is None:
            numeros.value = "Un solo mes: no hay curva. El umbral arranca en el de referencia del estudio."
            return
        with grafico:
            grafico.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(9, 4))
            x = c.index.to_numpy()
            ax.plot(x, c["perdido"] * 100, color="#d62728", label="Fuego perdido")
            ax.plot(x, c["precision"] * 100, color="#1f77b4", label="Precisión a la prevalencia del bioma")
            ax.plot(x, c["f1"] * 100, color="#2ca02c", label="F1")
            ax.set(xlim=(0.05, 0.95), ylim=(0, 100), xlabel="Umbral", ylabel="%")
            ax.axvline(u, color="k", lw=1)
            if ref is not None:
                ax.axvline(ref, color="k", lw=1, ls=":", label=f"Referencia del estudio ({ref:.2f})")
            ax.legend(loc="lower center", fontsize=8)
            plt.show()
            plt.close(fig)
        numeros.value = tabla_umbral(c, u, ref)

    def al_guardar(_):
        with salida:
            salida.clear_output()
            # Solo cuentan las regiones con tablas en versiones NO excluidas: una región que solo tiene una versión
            # excluida (p. ej. r31 con solo 0023) no se puede marcar y haría imposible "completo".
            excl = m0.config("versiones")["excluidas"]
            t_all = m1.tablas()
            t_ok = t_all[~t_all["version"].isin(list(excl))]
            completo = sorted(zona["regiones"]) == sorted(
                n for n, (_, b) in m0.regiones().items() if b == zona["bioma"]
                and n in set(int(x) for x in t_ok["region"].dropna()))
            print("Guardando...")
            umbral = round(control.value, 2)     # el del control, no uno que otra celda dejó en ESTADO
            with m0.paso("guardar", regiones=zona["regiones"], umbral=umbral):
                nombre = guardar(r, tablas, zona["regiones"], zona["bioma"], umbral, completo)
            m0.ESTADO["modelo"] = nombre
            print(f"Guardado: {nombre}. En las celdas finales, clasifica un mes con este modelo.")

    control.observe(dibujar, names="value")
    boton.on_click(al_guardar)
    raiz = w.VBox([control, grafico, numeros, boton, salida])
    display(raiz)
    dibujar()
    return SimpleNamespace(raiz=raiz, control=control, numeros=numeros, boton=boton)
