"""Muestras: qué tablas exportó el toolkit, cuáles ya están en la biblioteca de píxeles y la extracción de las que faltan.

La biblioteca (TRAINING_PIXELS) es un recorte de los mosaicos: una fila por píxel dentro de los polígonos de una tabla,
con sus 13 variables y su clase. Recortar es lo caro (la biblioteca del 5-6 dic costó ~15 h en el PC), por eso cada
tabla se recorta una vez y queda en el bucket para todo el equipo.
"""
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import M_0_parametros_autenticacion as m0
from .nucleo import cog, minmax_gee
from .nucleo import variables as va

# samples_<versión>_colombia_r<NN>_<nombre>_<AAAA>_<MM>: el toolkit une versión, nombre corto y mes. <nombre> es el nombre
# corto LIBRE que escribe el intérprete en el toolkit. Si exporta varias regiones juntas, el toolkit sugiere
# `multi_N_regiones` y la tabla queda fuera del patrón (sin región).
PATRON = re.compile(r"^samples_(\d{4})_colombia_r(\d\d)_.*_(\d{4}_\d\d)$")
# Las conjuntas (multi_N_regiones) no dicen la región en el nombre ni en sus polígonos (columna region = "multi"):
# config/conjuntas.json dice a qué regiones van y cada polígono se asigna a la región donde cae, con las mismas 31
# regiones con que se dibujaron las muestras. Una conjunta nueva hay que agregarla al json; si no, queda sin región.
CONJUNTA = re.compile(r"^samples_(\d+)_multi_.*?(\d{4}_\d\d)$")
REGIONES_MUESTRAS = f"{m0.MONITOR}/AUXILIARY_DATA/regiones_samples_fuego_colombia_v1.geojson"
# Tiles procesados a la vez = pedidos a GEE en vuelo. Cada tile espera ~18 s a GEE: en serie (hasta el 11-dic) la
# extracción iba a 5,4 tiles/min con el CPU casi quieto. GEE admite 40 pedidos simultáneos por proyecto; pasado eso
# responde 429 y minmax_gee reintenta con espera.
GEE_A_LA_VEZ = 32


def tablas():
    """Las tablas exportadas por el toolkit (un CSV por tabla en LIBRARY_SAMPLES): tabla, version, region, mes y la
    generation del CSV. Una conjunta registrada sale una vez por región (cada fila se extrae con los polígonos que
    caen en esa región). Las demás que no siguen el patrón quedan con region vacía: no se pueden asignar."""
    filas, conjuntas = [], m0.config("conjuntas")
    for nombre, generation, _ in m0.listar(m0.MUESTRAS + "/"):
        if not nombre.endswith(".csv") or "/" in nombre[len(m0.MUESTRAS) + 1:]:
            continue                    # solo el primer nivel: un CSV en una subcarpeta no se encontraría al extraer
        tabla = nombre.rsplit("/", 1)[-1][:-len(".csv")]
        p, c = PATRON.match(tabla), CONJUNTA.match(tabla)
        if p:
            filas.append({"tabla": tabla, "version": p.group(1), "region": int(p.group(2)), "mes": p.group(3),
                          "generation": int(generation)})
        elif c and tabla in conjuntas:
            filas += [{"tabla": tabla, "version": c.group(1), "region": int(r), "mes": c.group(2),
                       "generation": int(generation)} for r in conjuntas[tabla]]
        else:
            filas.append({"tabla": tabla, "version": None, "region": None, "mes": None, "generation": int(generation)})
    t = pd.DataFrame(filas, columns=["tabla", "version", "region", "mes", "generation"])
    return t.astype({"region": "Int64", "generation": "int64"}).sort_values("tabla").reset_index(drop=True)


def objeto_pixeles(tabla, region, generation):
    """Dónde va la tabla en la biblioteca. La generation del CSV va en el nombre: así se sabe qué hay sin bajar nada."""
    return f"{m0.PIXELES}/r{int(region):02d}/{tabla}.g{int(generation)}.parquet"


def biblioteca():
    """Los objetos que ya están en la biblioteca (nombres completos): se compara contra el nombre esperado, así un
    archivo ajeno o con otra forma de nombre no rompe nada."""
    return {n for n, _, _ in m0.listar(m0.PIXELES + "/")}


def pendientes(t, bib):
    """Las tablas de `t` cuyo parquet, con la generation actual de su CSV y en su carpeta rNN, no está en la
    biblioteca: nunca extraídas, o su CSV cambió."""
    return t[np.array([objeto_pixeles(x, r, g) not in bib
                       for x, r, g in zip(t["tabla"], t["region"], t["generation"])], bool)]


def de_la_zona(t, regiones, versiones):
    """Las tablas de esas regiones y versiones. Las versiones se UNEN (las 0004 solo traen agua: no reemplazan)."""
    ok = t["region"].isin(list(regiones)) & t["version"].isin(list(versiones))
    return t[ok.fillna(False)].sort_values("tabla").reset_index(drop=True)


# --- Extracción --------------------------------------------------------------------------------------------------------
def poligonos(tabla):
    """[(geometría, fire)] del CSV de la tabla. El número de polígono (pol) es la posición en esta lista."""
    from shapely.geometry import shape
    d = pd.read_csv(io.BytesIO(m0.leer(f"{m0.MUESTRAS}/{tabla}.csv")), usecols=["fire", ".geo"])
    return [(shape(json.loads(g)), int(f)) for g, f in zip(d[".geo"], d["fire"]) if isinstance(g, str)]


def en_la_region(formas, region):
    """Posiciones de los polígonos cuyo punto representativo cae en la región (para repartir una conjunta). El
    geojson pesa ~17 MB y se lee una vez por tabla-región: las conjuntas son pocas."""
    import shapely
    from shapely.geometry import shape
    fc = json.loads(m0.leer(REGIONES_MUESTRAS))
    g = next(shape(f["geometry"]) for f in fc["features"] if int(f["properties"]["region"]) == int(region))
    shapely.prepare(g)
    return [i for i, (p, _) in enumerate(formas) if g.contains(p.representative_point())]


def tiles_de(formas):
    """Tiles de 512 px que toca la caja de algún polígono."""
    S, T = cog.S, va.TILE
    salida = set()
    for g, _ in formas:
        x0, y0, x1, y1 = g.bounds
        for tr in range(int((cog.TY - y1) / S) // T, int((cog.TY - y0) / S) // T + 1):
            for tc in range(int((x0 - cog.TX) / S) // T, int((x1 - cog.TX) / S) // T + 1):
                salida.add((tr, tc))
    return sorted(salida)


def rasterizar(formas, tr, tc):
    """Por píxel del tile (aplanado): pol + 1 (0 = fuera), y si queda bajo polígonos de las dos clases (esos se
    descartan: no tienen etiqueta clara). Un píxel está dentro si su centro cae en el polígono (la regla de rasterio
    con all_touched=False con que se armó la biblioteca del ajuste). Si dos polígonos se tapan, gana el último."""
    import shapely
    S, T = cog.S, va.TILE
    x0, y0 = cog.TX + tc * T * S, cog.TY - tr * T * S              # esquina superior izquierda del tile
    ids = np.zeros((T, T), np.int32)
    bajo = {0: np.zeros((T, T), bool), 1: np.zeros((T, T), bool)}
    for k, (g, fire) in enumerate(formas):
        a, b, c, d = g.bounds
        c0, c1 = max(0, int(np.floor((a - x0) / S))), min(T, int(np.ceil((c - x0) / S)) + 1)
        f0, f1 = max(0, int(np.floor((y0 - d) / S))), min(T, int(np.ceil((y0 - b) / S)) + 1)
        if c0 >= c1 or f0 >= f1:
            continue
        cc, ff = np.meshgrid(np.arange(c0, c1), np.arange(f0, f1))
        dentro = shapely.contains_xy(g, x0 + (cc + 0.5) * S, y0 - (ff + 0.5) * S)
        ids[ff[dentro], cc[dentro]] = k + 1
        bajo[fire][ff[dentro], cc[dentro]] = True
    return ids.reshape(-1), (bajo[0] & bajo[1]).reshape(-1)


def _faltan_mosaicos(disp, mes):
    """Claves (mes, banda) que pide `mes` y no están en `disp` (lo que lista cog.disponibles())."""
    return [k for k in va.claves(mes) if k not in disp]


def extraer_tabla(tabla, region, generation, hilos=16, extremos=None, disp=None):
    """Todos los píxeles de los polígonos de la tabla con las 13 variables, al parquet de la biblioteca. Borra las
    versiones viejas de la misma tabla. Devuelve cuántos píxeles quedaron.
    `extremos(mes, tr, tc)`: los 3 mín./máx. del tile; por defecto, GEE (minmax_gee.extremos_tile)."""
    extremos = extremos or minmax_gee.extremos_tile
    mes, T = tabla[-7:], va.TILE
    formas, idx = poligonos(tabla), None
    if tabla in m0.config("conjuntas"):
        idx = en_la_region(formas, region)
        print(f"  conjunta: {len(idx)} de {len(formas)} polígonos caen en r{int(region):02d}")
        formas = [formas[i] for i in idx]
    claves = va.claves(mes)
    falta = [] if disp is None else _faltan_mosaicos(disp, mes)
    if falta:     # defensivo: preparar() ya lo revisa antes de empezar
        raise RuntimeError(f"Faltan mosaicos en el bucket para {tabla}: {falta[:5]}.")
    with ThreadPoolExecutor(hilos) as ex:
        cogs = dict(zip(claves, ex.map(lambda k: cog.Cog(*k), claves)))
    clase = np.array([f for _, f in formas], np.int8)
    partes, incompletos = [], 0
    tiles, t0 = tiles_de(formas), time.perf_counter()

    def un_tile(tile):
        tr, tc = tile
        ids, choque = rasterizar(formas, tr, tc)
        adentro = (ids > 0) & ~choque
        # (si la caja tocaba el tile pero ningún centro de píxel cae adentro, no hay nada que leer)
        if not adentro.any():
            return None, 0
        leido = dict(zip(cogs, lector.map(lambda k: cogs[k].ventana(tr * T, tc * T, T, T), cogs)))
        # Misma función que usa el mapa (M_3): sin observación en el mes no se entrena ni se pide nada a GEE.
        k, x, sin = va.filas_tile(leido, mes, adentro, extremos, tr, tc)
        if not len(k):
            return None, sin
        pol = ids[k] - 1
        return pd.concat([pd.DataFrame({"pol": pol.astype(np.int32), "fila": (tr * T + k // T).astype(np.int32),
                                        "col": (tc * T + k % T).astype(np.int32), "fire": clase[pol]}),
                          pd.DataFrame(x, columns=va.VARIABLES)], axis=1), sin

    # Dos grupos de hilos: `lector` limita las lecturas al bucket (hilos) y `tiles` los tiles en vuelo, que es lo mismo
    # que los pedidos a GEE en vuelo (uno por tile). map devuelve en orden: el parquet sale igual que en serie.
    with ThreadPoolExecutor(hilos) as lector, ThreadPoolExecutor(GEE_A_LA_VEZ) as en_vuelo:
        for j, (parte, sin) in enumerate(en_vuelo.map(un_tile, tiles), 1):
            incompletos += sin
            if parte is not None:
                partes.append(parte)
            if j % 10 == 0 or j == len(tiles):
                print(f"    {j}/{len(tiles)} tiles, {(time.perf_counter() - t0) / 60:.1f} min")
    vacia = pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                          [("pol", np.int32), ("fila", np.int32), ("col", np.int32), ("fire", np.int8)]
                          + [(v, np.float32) for v in va.VARIABLES]})
    d = pd.concat(partes, ignore_index=True) if partes else vacia
    if idx is not None:              # pol vuelve a ser la posición en el CSV completo, como en las demás tablas
        d["pol"] = np.asarray(idx, np.int32)[d["pol"].to_numpy()] if len(d) else d["pol"]
    # Casi siempre agua oscura: el mosaico guarda la reflectancia en % truncado, así que nir y swir quedan en 0 y
    # NDMI/NBR dan 0/0. En GEE eso queda enmascarado: el 03 de Luis tampoco los muestrea y su 05 no los clasifica.
    # (Medido en el piloto r14: tablas 0004 de 2024_01 y 2025_08; los 3 mín./máx. de GEE sí estaban.)
    if incompletos:
        print(f"  ojo: {incompletos:,} px con observación en el mes pero sin alguna variable del mes (casi siempre agua "
              "con nir y swir en 0: NDMI o NBR en 0/0). No entran, y en el mapa quedan sin dato.")
    buf = io.BytesIO()
    d.to_parquet(buf, index=False)
    destino = objeto_pixeles(tabla, region, generation)
    m0.escribir(destino, buf.getvalue())
    for nombre, _, _ in m0.listar(f"{m0.PIXELES}/r{int(region):02d}/"):
        if nombre.rsplit("/", 1)[-1].startswith(tabla + ".g") and nombre != destino:
            m0.borrar(nombre)
    return len(d)


# --- Celdas del cuaderno -----------------------------------------------------------------------------------------------
def html_recomendacion(bioma):
    r = m0.config("recomendaciones").get(bioma)
    if not r:
        return ""
    return (f"<p><b>Referencia de tu estudio para {bioma}</b> (todo el fuego y todo el no fuego, raíz): umbral "
            f"{r['umbral']:.2f}, F1 {100 * r['f1']:.1f} %, fuego perdido {100 * r['perdido']:.1f} % (con 0,5: F1 "
            f"{100 * r['f1_con_0_5']:.1f} %). Se midió con tus variables _mos: la curva de la celda de entrenamiento la "
            "vuelve a medir con las de Luis.</p>")


def html_region_contra_bioma(bioma, elegidas):
    """La comparación del ajuste (6-dic) para las regiones del bioma; las elegidas en negrita."""
    filas = m0.config("region_contra_bioma").get(bioma, [])
    if not filas:
        return ""

    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}"

    cuerpo = "".join(
        f"<tr style='font-weight:{'bold' if int(f['region'][1:]) in elegidas else 'normal'}'><td>{f['region']}</td>"
        f"<td>{f['meses']}</td><td>{pct(f['f1_bioma'])}</td><td>{pct(f['f1_region'])}</td>"
        f"<td>{pct(f['region_menos_bioma'])} ± {pct(f['ee'])}</td></tr>" for f in filas)
    return ("<p>F1 (%) del modelo del bioma contra el de cada región sola (ajuste del 6-dic, con tus variables _mos). "
            "Positivo: la región sola rinde mejor; conviene entrenarla aparte si pasa de 2 errores estándar.</p>"
            "<table><tr><th>Región</th><th>Meses</th><th>F1 bioma</th><th>F1 región sola</th>"
            f"<th>Región − bioma</th></tr>{cuerpo}</table>")


def formulario():
    """Celda 'Muestras' (1/2): la macroregión (regiones de un mismo bioma) y las versiones de muestras. Lo pesado va
    en preparar(), en la celda siguiente."""
    import ipywidgets as w
    from IPython.display import display
    t = tablas()
    regs = m0.regiones()
    excluidas = m0.config("versiones")["excluidas"]
    con_muestras = sorted({int(r) for r in t["region"].dropna()} & set(regs))
    casillas = {n: w.Checkbox(value=False, indent=False, description=f"r{n:02d} {regs[n][0].split('_', 2)[-1]}")
                for n in con_muestras}
    vers = {}
    versiones, info, aviso, resumen = w.VBox(), w.HTML(), w.HTML(), w.HTML()

    def actualizar(_=None):
        # "tablas" lo deja preparar() y lo lee el entrenamiento: si cambia la región o la versión sin volver a correr
        # preparar(), se entrenaría en silencio con las tablas de la selección anterior.
        # "entrenado" y "umbral": una selección nueva invalida el modelo entrenado con la anterior.
        for k in ("zona", "seleccion", "tablas", "entrenado", "umbral"):
            m0.ESTADO.pop(k, None)
        elegidas = [n for n, c in casillas.items() if c.value]
        biomas = {regs[n][1] for n in elegidas}
        if len(biomas) != 1:
            aviso.value = ("<span style='color:#c00'>Un modelo es de un solo bioma: desmarca las regiones de otros."
                           "</span>" if biomas else "")
            versiones.children, info.value, resumen.value = (), "", ""
            return
        aviso.value = ""
        bioma = biomas.pop()
        presentes = sorted(t[t["region"].isin(elegidas)]["version"].dropna().unique())
        for v in presentes:
            if v not in vers:
                motivo = f" (excluida: {excluidas[v]})" if v in excluidas else ""
                vers[v] = w.Checkbox(value=v not in excluidas, indent=False, description=f"{v}{motivo}")
                vers[v].observe(actualizar, names="value")
        versiones.children = [w.HTML("<b>Versiones de muestras</b> (se unen, no se reemplazan)")] + \
                             [vers[v] for v in presentes]
        sel = de_la_zona(t, elegidas, [v for v in presentes if vers[v].value])
        m0.ESTADO["zona"] = {"bioma": bioma, "regiones": elegidas}
        m0.ESTADO["seleccion"] = sel
        info.value = html_recomendacion(bioma) + html_region_contra_bioma(bioma, elegidas)
        resumen.value = f"<b>{len(sel)} tablas</b> de {sel['mes'].nunique()} meses. Sigue con la celda de abajo."

    for c in casillas.values():
        c.observe(actualizar, names="value")
    por_bioma = {}
    for n in con_muestras:
        por_bioma.setdefault(regs[n][1], []).append(casillas[n])
    cajas = [w.VBox([w.HTML(f"<b>{b}</b>")] + cs) for b, cs in por_bioma.items()]
    raiz = w.VBox([w.HTML("<b>Macroregión</b>: marca una región o varias de un mismo bioma."),
                   w.HBox(cajas, layout=w.Layout(flex_flow="row wrap")), aviso, versiones, resumen, info])
    display(raiz)
    return SimpleNamespace(raiz=raiz, regiones=casillas, versiones=vers, info=info)


def preparar(hilos=16, extremos=None):
    """Celda 'Muestras' (2/2): extrae las tablas elegidas que no están en la biblioteca (o cuyo CSV cambió). Si Colab se
    corta, volver a correrla sigue donde iba: cada tabla queda en el bucket al terminar."""
    sel = m0.ESTADO.get("seleccion")
    if sel is None:
        raise RuntimeError("Primero elige la macroregión y las versiones en el formulario de arriba.")
    if sel.empty:
        raise RuntimeError("La macroregión elegida no tiene tablas con las versiones marcadas: marca al menos una "
                           "versión con tablas.")
    for k in ("entrenado", "umbral"):      # una selección nueva invalida el modelo entrenado con la anterior
        m0.ESTADO.pop(k, None)
    falta = pendientes(sel, biblioteca())
    print(f"{len(sel)} tablas: {len(sel) - len(falta)} ya en la biblioteca, {len(falta)} por extraer.")
    # Revisar los insumos ANTES de extraer: si falta un mes, mejor saberlo ahora que a la hora 10 de la extracción.
    disp = cog.disponibles()                 # un solo listado del bucket para todas las tablas
    sin = {f.tabla: _faltan_mosaicos(disp, f.mes) for f in falta.itertuples()}
    sin = {t: ks for t, ks in sin.items() if ks}
    if sin:
        for t, ks in sin.items():
            print(f"  {t}: faltan {len(ks)} COG, p. ej. {ks[:5]}")
        raise RuntimeError(f"faltan mosaicos en el bucket: {len(sin)} tablas no se pueden extraer (arriba, cuáles). "
                           "No se extrajo nada.")
    saltadas = []
    for k, f in enumerate(falta.itertuples(), 1):
        t0 = time.perf_counter()
        try:
            with m0.paso("extraer", tabla=f.tabla):
                n = extraer_tabla(f.tabla, f.region, f.generation, hilos, extremos, disp)
        except cog.Cambio as e:
            # Desde el 3-dic los mosaicos se resuben mes por mes (~10 h cada mes) y una tabla lee ~21 meses: frenar por
            # "subido hace poco" la bloquearía días. Solo se salta si un COG cambia MIENTRAS se lee (cada lectura fija
            # la generación: el reemplazo da 404, nunca una mezcla callada). La saltada se retoma al volver a correr.
            # Límite conocido: una tabla que empieza a mitad de la resubida de un mes lee bandas viejas y nuevas de ese
            # mes. Esta resubida no cambia los valores (r27 2025_10: 281 mil px idénticos); si una futura sí, esperar.
            saltadas.append(f.tabla)
            print(f"  {k}/{len(falta)} {f.tabla}: saltada. {e}")
            continue
        print(f"  {k}/{len(falta)} {f.tabla}: {n:,} px, {(time.perf_counter() - t0) / 60:.1f} min")
    if saltadas:      # sin marcar las tablas como listas: entrenar con menos tablas de las elegidas sería silencioso
        raise RuntimeError(f"{len(saltadas)} tablas saltadas porque un mosaico cambió mientras se leía (arriba, cuáles): "
                           "vuelve a correr esta celda y sigue con ellas.")
    m0.ESTADO["tablas"] = sel
    print("Muestras listas. Sigue con la celda de hiperparámetros.")
