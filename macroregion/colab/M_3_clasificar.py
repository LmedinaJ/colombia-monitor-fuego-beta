"""Clasificación mensual: un modelo de MODELS/ aplicado a una región y un mes, leyendo los COG del bucket con las
mismas variables del entrenamiento, por tiles de 512 px (se retoma si Colab se corta) y subido a GEE como una imagen
por región y mes para el visor 06 de Luis (spec 2026-12-10, sección 7).

Bandas (int16, un solo archivo por tile; GEE las guarda así):
- fire: 1 fuego, 0 no fuego, 255 sin dato (fuera de la región o sin observación en el mes);
- probability: probabilidad de fuego × 100, 255 sin dato;
- dayOfYear: el día de la observación del mosaico, 0 sin dato.
"""
import datetime as dt
import io
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import joblib
import numpy as np

from . import M_0_parametros_autenticacion as m0
from . import M_1_muestras as m1
from .nucleo import cog, minmax_gee, rf
from .nucleo import variables as va

SIN_DATO = 255
LADO_VISTA = 5             # vista rápida: 5 × 5 tiles (~25 km)
# Segundos por tile (lectura de ~93 COG + pedido a GEE + predicción), solo para el aviso de horas. Medido en el
# piloto r14 (10-dic): 12 s en el PC con 16 hilos y un bosque de 100 árboles. En Colab (2 núcleos) la predicción va
# más lenta y la lectura del bucket más rápida: corregirlo con lo que muestre la primera región clasificada allá.
SEG_TILE = 12
HORAS_COLAB = 12           # una sesión del Colab gratuito se corta a las 12 h (se retoma por tile)


def meses_completos(disp):
    """Meses con todos los COG que pide clasificarlos, del más nuevo al más viejo. `disp`: {(mes, banda)}."""
    return [m for m in sorted({m for m, _ in disp}, reverse=True) if all(k in disp for k in va.claves(m))]


def tile_de(lon, lat):
    T = va.TILE
    # floor y no int(): int() trunca hacia 0 y un punto justo al oeste/norte del origen de la grilla caería en el tile 0
    # en vez del -1.
    return math.floor((cog.TY - lat) / cog.S) // T, math.floor((lon - cog.TX) / cog.S) // T


def caja_tile(tr, tc):
    from shapely.geometry import box
    paso = va.TILE * cog.S
    return box(cog.TX + tc * paso, cog.TY - (tr + 1) * paso, cog.TX + (tc + 1) * paso, cog.TY - tr * paso)


def tiles_region(geom):
    """Tiles de 512 px que tocan la región (no solo su caja: una región alargada toca muchos menos). Los tiles con índice
    negativo quedan fuera de la grilla de los mosaicos: no tienen COG que leer."""
    from shapely.prepared import prep
    x0, y0, x1, y1 = geom.bounds
    (tr0, tc0), (tr1, tc1) = tile_de(x0, y1), tile_de(x1, y0)
    g = prep(geom)
    return [(tr, tc) for tr in range(tr0, tr1 + 1) for tc in range(tc0, tc1 + 1) if tr >= 0 and tc >= 0 and g.intersects(caja_tile(tr, tc))]


def codificar(prob, doy, umbral):
    """(3, n) int16: fire, probability y dayOfYear. Fuego = probabilidad MAYOR que el umbral, la regla de la curva."""
    ok = np.isfinite(prob)
    p = np.nan_to_num(prob)
    return np.stack([np.where(ok, (p > umbral).astype(np.int16), SIN_DATO),
                     np.where(ok, np.round(p * 100), SIN_DATO),
                     np.where(ok, doy, 0)]).astype(np.int16)


def geotiff_tile(bandas, tr, tc):
    """GeoTIFF (3, 512, 512) int16 en la grilla de los mosaicos (EPSG:4326), comprimido. Lo lee el ingestor de GEE."""
    import tifffile
    oeste, norte = cog.TX + tc * va.TILE * cog.S, cog.TY - tr * va.TILE * cog.S
    claves_geo = (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326)   # geográfica, píxel = área, WGS 84
    buf = io.BytesIO()
    tifffile.imwrite(buf, bandas, photometric="minisblack", planarconfig="separate", compression="zlib",
                     extratags=[(33550, "d", 3, (cog.S, cog.S, 0.0), False),
                                (33922, "d", 6, (0.0, 0.0, 0.0, oeste, norte, 0.0), False),
                                (34735, "H", len(claves_geo), claves_geo, False)])
    return buf.getvalue()


def nombre_imagen(region, mes):
    """rNN_AAAA-MM, el nombre que usa el 05 de Luis para sus imágenes mensuales."""
    return f"r{int(region):02d}_{mes[:4]}-{mes[5:]}"


def propiedades(meta, region, mes, umbral):
    """Lo que el visor 06 filtra (region, year, month como números) y lee (model), más cómo se hizo."""
    return {"region": int(region), "year": int(mes[:4]), "month": int(mes[5:]), "date": f"{mes[:4]}-{mes[5:]}",
            "model": meta["modelo"], "umbral": float(umbral), "bioma": meta["bioma"],
            "variables": meta["variables_version"], "model_trained_at": meta["fecha"][:10],
            "classified_at": dt.date.today().isoformat(), "minmax_al_vuelo": "true", "mosaicos_al_vuelo": "",
            "entrenamiento": entrenamiento(meta)}


def entrenamiento(meta):
    """Las muestras del modelo, una línea por región: 'r10: 2022-02, 2024-01'. Va en cada imagen para que el visor diga
    con qué se entrenó sin leer el JSON del bucket (GEE no lo lee). Sale del nombre de cada tabla porque los JSON del
    11-dic no traen la región aparte; una tabla con otro nombre va en 'otras' en vez de frenar la subida."""
    por_region, otras = {}, []
    for t in meta.get("tablas", []):
        n = t["tabla"] if isinstance(t, dict) else t
        m = re.search(r"_r(\d\d)_.*_(\d{4})_(\d\d)$", n)
        if m:
            por_region.setdefault(f"r{m[1]}", set()).add(f"{m[2]}-{m[3]}")
        else:
            otras.append(n)
    lineas = [f"{r}: {', '.join(sorted(ms))}" for r, ms in sorted(por_region.items())]
    return "\n".join(lineas + ([f"otras: {', '.join(otras)}"] if otras else []))


def manifiesto(objetos, coleccion, imagen, mes, props):
    """La ingesta de GEE (ImageManifest): todos los tiles como piezas de UNA imagen. fire con pirámides MODE (como las
    imágenes de Luis), probability con MEAN y dayOfYear con MODE."""
    ini = dt.date(int(mes[:4]), int(mes[5:]), 1)
    fin = dt.date(ini.year + ini.month // 12, ini.month % 12 + 1, 1)
    banda = [("fire", 0, "MODE", SIN_DATO), ("probability", 1, "MEAN", SIN_DATO), ("dayOfYear", 2, "MODE", 0)]
    return {"name": f"{coleccion}/{imagen}",
            "tilesets": [{"id": "t", "sources": [{"uris": [f"gs://{m0.BUCKET}/{o}"]} for o in objetos]}],
            "bands": [{"id": i, "tilesetId": "t", "tilesetBandIndex": k, "pyramidingPolicy": p,
                       "missingData": {"values": [s]}} for i, k, p, s in banda],
            "startTime": f"{ini.isoformat()}T00:00:00Z", "endTime": f"{fin.isoformat()}T00:00:00Z",
            "properties": props}


# --- Modelos -----------------------------------------------------------------------------------------------------------
def modelos():
    """Metadatos de los modelos por macroregión (rf_macro_*), del más nuevo al más viejo. Los de Luis (rf_rNN_...) no
    se listan: tienen otro formato y otras variables."""
    salida = []
    for n, _, _ in m0.listar(m0.MODELOS + "/rf_macro_"):
        if n.endswith(".json"):
            meta = json.loads(m0.leer(n))
            if {"modelo", "regiones", "umbral", "variables_version", "sklearn", "fecha"} <= set(meta):
                salida.append(meta)
    return sorted(salida, key=lambda m: m["fecha"], reverse=True)


def cargar_modelo(meta, hilos=None):
    """El bosque guardado. Se niega si sus variables no son las de este código: daría un mapa con valores que el modelo
    nunca vio."""
    import sklearn
    if meta["variables_version"] != va.VERSION:
        raise RuntimeError(f"El modelo {meta['modelo']} se entrenó con las variables {meta['variables_version']} y este "
                           f"código calcula {va.VERSION}: vuelve a entrenarlo.")
    if meta.get("variables") != va.VARIABLES:
        raise RuntimeError(f"El modelo {meta['modelo']} usa otras columnas u otro orden de variables que este código: "
                           "vuelve a entrenarlo.")
    if meta["sklearn"] != sklearn.__version__:
        print(f"Ojo: el modelo se entrenó con scikit-learn {meta['sklearn']} y aquí hay {sklearn.__version__}. Si falla "
              "o da algo raro, vuelve a entrenarlo en este Colab.")
    m = joblib.load(io.BytesIO(m0.leer(f"{m0.MODELOS}/{meta['modelo']}.joblib")))
    m.n_jobs = hilos or os.cpu_count()
    return m


# --- Clasificar --------------------------------------------------------------------------------------------------------
def clasificar_tile(modelo, umbral, mes, tr, tc, dentro, extremos, hilos=16, cogs=None, lector=None):
    """(3, 512, 512) int16 de un tile. `dentro`: (512*512,) bool, los píxeles de la región. Las variables salen de la
    misma función que armó la biblioteca de entrenamiento (va.matriz). `lector`: un grupo de hilos compartido entre
    tiles en vuelo, para que 32 tiles no abran 32 × `hilos` lecturas al bucket a la vez."""
    T = va.TILE
    if cogs is None:
        claves = va.claves(mes)
        with ThreadPoolExecutor(hilos) as ex:
            cogs = dict(zip(claves, ex.map(lambda k: cog.Cog(*k), claves)))

    def leer(k):
        return cogs[k].ventana(tr * T, tc * T, T, T)

    if lector is None:
        with ThreadPoolExecutor(hilos) as ex:
            leido = dict(zip(cogs, ex.map(leer, cogs)))
    else:
        leido = dict(zip(cogs, lector.map(leer, cogs)))
    doy = leido[(mes, "dayOfYear")].reshape(-1)
    prob = np.full(T * T, np.nan)
    k, x, _ = va.filas_tile(leido, mes, dentro, extremos, tr, tc)
    if len(k):
        prob[k] = rf.probabilidad(modelo, x)
    return codificar(prob, doy, umbral).reshape(3, T, T)


def insumos_faltantes(mes):
    """Claves (mes, banda) que pide clasificar `mes` y no están en el bucket. Lista el bucket UNA vez: disponibles() es
    un listado completo y llamarlo por clave eran 66-99 listados."""
    hay = cog.disponibles()
    return [k for k in va.claves(mes) if k not in hay]


def firma_cogs(mes):
    """Versión de los COG de `mes`: la mayor `generation` de los objetos que usa. Si regeneran alguno en el bucket su
    generación sube y la firma cambia."""
    nec = {cog.ruta(m, b) for m, b in va.claves(mes)}
    gens = [b.generation for b in cog.cliente().list_blobs(cog.BUCKET, prefix=f"{cog.RAIZ}/", match_glob="**_cog.tif")
            if b.name in nec]
    return str(max(gens))


def carpeta_corrida(meta, region, mes, umbral, firma):
    """Carpeta de los tiles. Lleva el umbral y la versión de los COG porque de eso dependen los tiles: si cambia
    alguno, se empieza en una carpeta nueva y nunca se reusa un tile viejo. Las carpetas viejas se ignoran sin
    borrarlas: M_0.borrar no puede borrar en SUBIDAS."""
    return f"{m0.SUBIDAS}/{meta['modelo']}/r{int(region):02d}_{mes}/u{umbral:.2f}_g{firma}"


def clasificar_region(modelo, meta, umbral, region, geom, mes, extremos=None, hilos=16, aviso=print, firma=None):
    """Todos los tiles de la región, uno por uno. Cada tile terminado queda en el bucket (y su cuenta de fuego en
    resumen.json): volver a correr salta lo hecho. Devuelve {"objetos": [...], "ha": hectáreas de fuego (aprox.)}."""
    extremos = extremos or minmax_gee.extremos_tile
    if firma is None:
        firma = firma_cogs(mes)
    carpeta = carpeta_corrida(meta, region, mes, umbral, firma)
    nombre_resumen = f"{carpeta}/resumen.json"
    hechos = {n for n, _, _ in m0.listar(carpeta + "/")}
    resumen = json.loads(m0.leer(nombre_resumen)) if nombre_resumen in hechos else {"fuego_px": {}}
    tiles = tiles_region(geom)
    claves = va.claves(mes)
    with ThreadPoolExecutor(hilos) as ex:
        cogs = dict(zip(claves, ex.map(lambda k: cog.Cog(*k), claves)))
    objetos = [f"{carpeta}/t{tr}_{tc}.tif" for tr, tc in tiles]
    falta = [(tr, tc) for (tr, tc), o in zip(tiles, objetos) if not (o in hechos and f"{tr}_{tc}" in resumen["fuego_px"])]
    t0 = time.perf_counter()

    def un_tile(tile):
        # Devuelve solo la cuenta: map entrega en orden y un tile lento retiene los terminados detrás; con las bandas
        # (1,5 MB cada uno) eso podría ocupar cientos de MB.
        tr, tc = tile
        dentro = m1.rasterizar([(geom, 1)], tr, tc)[0] > 0
        b = clasificar_tile(modelo, umbral, mes, tr, tc, dentro, extremos, hilos, cogs, lector)
        m0.escribir(f"{carpeta}/t{tr}_{tc}.tif", geotiff_tile(b, tr, tc), "image/tiff")
        return f"{tr}_{tc}", int((b[0] == 1).sum())

    # Como en M_1: cada tile espera ~18 s el pedido a GEE con el CPU quieto, así que van m1.GEE_A_LA_VEZ tiles en
    # vuelo; `lector` limita las lecturas al bucket. El resumen se guarda cada 10 tiles y al salir (también si algo
    # falla): un tile escrito sin su entrada en el resumen solo se vuelve a hacer, nunca se da por hecho a medias.
    with ThreadPoolExecutor(hilos) as lector, ThreadPoolExecutor(m1.GEE_A_LA_VEZ) as en_vuelo:
        try:
            for j, (clave, px) in enumerate(en_vuelo.map(un_tile, falta), 1):
                resumen["fuego_px"][clave] = px
                if j % 10 == 0 or j == len(falta):
                    m0.escribir(nombre_resumen, json.dumps(resumen).encode(), "application/json")
                    aviso(f"    {j}/{len(falta)} tiles ({len(tiles) - len(falta)} ya hechos), "
                          f"{(time.perf_counter() - t0) / 60:.1f} min")
        finally:
            if falta:
                m0.escribir(nombre_resumen, json.dumps(resumen).encode(), "application/json")
    # ~0,01 ha por píxel: el píxel de 8,98e-5° mide ~10 m de alto y ~10·cos(lat) m de ancho (Colombia: 0,96-1,00)
    # Solo los tiles de la geometría actual: el resumen puede traer tiles de una geometría anterior de la región.
    return {"objetos": objetos, "ha": 0.01 * sum(resumen["fuego_px"].get(f"{tr}_{tc}", 0) for tr, tc in tiles)}


def vista_rapida(modelo, umbral, mes, lat, lon, extremos=None, hilos=16, lado=LADO_VISTA):
    """Un cuadrado de lado × lado tiles alrededor del punto, sin subir nada: para ver si el modelo tiene sentido antes
    de lanzar una región de horas. Devuelve (3, lado*512, lado*512) y la esquina (tr0, tc0)."""
    extremos = extremos or minmax_gee.extremos_tile
    T = va.TILE
    tr, tc = tile_de(lon, lat)
    tr0, tc0 = max(0, tr - lado // 2), max(0, tc - lado // 2)    # no salirse de la grilla por el oeste/norte
    claves = va.claves(mes)
    with ThreadPoolExecutor(hilos) as ex:
        cogs = dict(zip(claves, ex.map(lambda k: cog.Cog(*k), claves)))
    salida = np.zeros((3, lado * T, lado * T), np.int16)
    todo = np.ones(T * T, bool)
    for i in range(lado):
        for j in range(lado):
            salida[:, i * T:(i + 1) * T, j * T:(j + 1) * T] = clasificar_tile(modelo, umbral, mes, tr0 + i, tc0 + j,
                                                                             todo, extremos, hilos, cogs)
    return salida, (tr0, tc0)


def mosaico_vista(mes, tr0, tc0, lado=LADO_VISTA):
    """El mosaico del mes en falso color (swir2, nir, red), como lo miran los intérpretes, en la misma ventana de la
    vista rápida: (alto, ancho, 3) entre 0 y 1. Colores de los visores de GEE (03, 05 y 06: min 3, max 51, gamma
    1,15), los mismos con que se tomaron las muestras; el 0 (sin dato) va en negro."""
    T = va.TILE
    rgb = np.dstack([cog.Cog(mes, b).ventana(tr0 * T, tc0 * T, lado * T, lado * T) for b in ("swir2", "nir", "red")])
    dato = rgb.min(axis=2) > 0
    rgb = np.clip((rgb.astype(np.float32) - 3) / (51 - 3), 0, 1) ** (1 / 1.15)
    rgb[~dato] = 0
    return rgb


# --- Subir a GEE -------------------------------------------------------------------------------------------------------
def subir(objetos, meta, umbral, region, mes, reemplazar=False, ee=None, espera=15, aviso=print):
    """Una ingesta con todos los tiles de la región como piezas de una imagen, en la colección mensual (la crea si no
    existe). Si la imagen ya está, no la toca salvo `reemplazar`. Espera a que la ingesta termine. Devuelve si subió."""
    if ee is None:
        import ee
    imagen = nombre_imagen(region, mes)
    try:
        ee.data.getAsset(m0.RF_MENSUAL)
    except ee.EEException:
        ee.data.createAsset({"type": "IMAGE_COLLECTION"}, m0.RF_MENSUAL)
    try:
        ee.data.getAsset(f"{m0.RF_MENSUAL}/{imagen}")
        if not reemplazar:
            aviso(f"    {imagen} ya está en GEE: no se tocó (marca «Reemplazar» para subirla de nuevo).")
            return False
    except ee.EEException:
        pass
    man = manifiesto(objetos, m0.RF_MENSUAL, imagen, mes, propiedades(meta, region, mes, umbral))
    tarea = ee.data.startIngestion(ee.data.newTaskId()[0], man, allow_overwrite=reemplazar)
    while True:
        estado = ee.data.getTaskStatus(tarea["id"])[0]
        if estado["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(espera)
    if estado["state"] != "COMPLETED":
        raise RuntimeError(f"La ingesta de {imagen} terminó en {estado['state']}: {estado.get('error_message', '')}")
    aviso(f"    en GEE: {m0.RF_MENSUAL}/{imagen}")
    return True


def geometria_region(n):
    """El polígono de la región, del asset de regiones de GEE (campo `region`, como en los scripts de Luis)."""
    import ee
    from shapely.geometry import shape
    g = ee.FeatureCollection(m0.REGIONES_FC).filter(ee.Filter.eq("region", int(n))).first().geometry()
    return shape(g.getInfo())


# --- Celdas del cuaderno ----------------------------------------------------------------------------------------------
def formulario():
    """Celda 'Clasificar' (1/3): modelo, mes, regiones, umbral, reemplazar y el punto de la vista rápida."""
    import ipywidgets as w
    from IPython.display import display
    ms = modelos()
    if not ms:
        print("Todavía no hay modelos por macroregión guardados: entrena y guarda uno en las celdas anteriores.")
        return None
    nombres = [m["modelo"] for m in ms]
    modelo_w = w.Dropdown(options=[(f"{m['modelo']} (umbral {m['umbral']:.2f})", m["modelo"]) for m in ms],
                          value=m0.ESTADO.get("modelo") if m0.ESTADO.get("modelo") in nombres else nombres[0],
                          description="Modelo", layout=w.Layout(width="95%"))
    meses = meses_completos(cog.disponibles())
    if not meses:
        print("Todavía no hay ningún mes con todos los COG en el bucket: espera a que los suban y vuelve a correr la celda.")
        return None
    mes_w = w.Dropdown(options=meses, value=meses[0], description="Mes")
    umbral_w = w.FloatSlider(min=0.05, max=0.95, step=0.01, readout_format=".2f", description="Umbral")
    reemplazar_w = w.Checkbox(value=False, indent=False, description="Reemplazar la imagen si ya está en GEE")
    punto_w = w.Text(placeholder="Vista rápida: lat, lon (p. ej. 4.52, -74.10)", description="Punto")
    cajas, aviso = w.VBox(), w.HTML()
    regiones_w = {}
    regs = m0.regiones()

    def guardar_estado(_=None):
        # Un punto inválido no debe congelar el resto del estado: se actualiza todo y el punto queda en None.
        try:
            punto = leer_punto(punto_w.value)
            aviso.value = ""
        except ValueError:
            punto = None
            aviso.value = "<span style='color:#c00'>El punto va como lat, lon (con punto decimal).</span>"
        m0.ESTADO["clasificacion"] = {"modelo": modelo_w.value, "mes": mes_w.value, "umbral": round(umbral_w.value, 2),
                                      "regiones": [n for n, c in regiones_w.items() if c.value],
                                      "reemplazar": reemplazar_w.value, "punto": punto}

    def al_cambiar_modelo(_=None):
        meta = ms[nombres.index(modelo_w.value)]
        umbral_w.value = meta["umbral"]
        regiones_w.clear()
        for n, (nombre, bioma) in sorted(regs.items()):
            if bioma == meta["bioma"]:
                extra = "" if n in meta["regiones"] else " (no estaba en el entrenamiento: sin validar)"
                regiones_w[n] = w.Checkbox(value=False, indent=False, description=f"r{n:02d} {nombre.split('_', 2)[-1]}{extra}")
                regiones_w[n].observe(guardar_estado, names="value")
        cajas.children = [w.HTML("<b>Regiones a clasificar</b>")] + list(regiones_w.values())
        guardar_estado()

    modelo_w.observe(al_cambiar_modelo, names="value")
    for c in (mes_w, umbral_w, reemplazar_w, punto_w):
        c.observe(guardar_estado, names="value")
    raiz = w.VBox([modelo_w, mes_w, umbral_w, cajas, reemplazar_w, punto_w, aviso])
    display(raiz)
    al_cambiar_modelo()
    return SimpleNamespace(raiz=raiz, modelo=modelo_w, mes=mes_w, umbral=umbral_w, regiones=regiones_w,
                           reemplazar=reemplazar_w, punto=punto_w)


def leer_punto(texto):
    """'lat, lon' → (lat, lon); vacío → None."""
    if not texto.strip():
        return None
    partes = [x.strip() for x in texto.split(",")]
    if len(partes) != 2:
        raise ValueError(texto)
    return float(partes[0]), float(partes[1])


def _elegido():
    c = m0.ESTADO.get("clasificacion")
    if not c:
        raise RuntimeError("Primero elige modelo y mes en el formulario de arriba.")
    meta = next((m for m in modelos() if m["modelo"] == c["modelo"]), None)
    if meta is None:
        raise RuntimeError(f"El modelo {c['modelo']} ya no está en MODELS/: vuelve a correr el formulario y elige otro.")
    return c, meta


def vista(hilos=16):
    """Celda 'Clasificar' (2/3, opcional): la vista rápida alrededor del punto."""
    import matplotlib.pyplot as plt
    c, meta = _elegido()
    if not c["punto"]:
        raise RuntimeError("Escribe un punto (lat, lon) en el formulario para la vista rápida.")
    modelo = cargar_modelo(meta, hilos)
    t0 = time.perf_counter()
    b, esquina = vista_rapida(modelo, c["umbral"], c["mes"], *c["punto"], hilos=hilos)
    rgb = mosaico_vista(c["mes"], *esquina)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(np.where(b[1] == SIN_DATO, np.nan, b[1]), vmin=0, vmax=100, cmap="magma")
    ax[0].set_title("Probabilidad de fuego (%)")
    ax[1].imshow(np.where(b[0] == SIN_DATO, np.nan, b[0]), vmin=0, vmax=1, cmap="Reds")
    ax[1].set_title(f"Fuego con umbral {c['umbral']:.2f}")
    plt.show()
    # Grandes y uno al lado del otro: el mosaico solo para ver la quema, y con el fuego del modelo encima en rojo.
    fuego = rgb.copy()
    fuego[b[0] == 1] = (1, 0, 0)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(rgb)
    ax[0].set_title(f"Mosaico {c['mes']} (swir2, nir, red)")
    ax[1].imshow(fuego)
    ax[1].set_title(f"Mosaico con el fuego en rojo (umbral {c['umbral']:.2f})")
    for a in ax:
        a.axis("off")
    plt.show()
    print(f"{int((b[0] == 1).sum()) * 0.01:,.0f} ha marcadas en ~25 km, {(time.perf_counter() - t0) / 60:.1f} min.")


def clasificar_y_subir(hilos=16):
    """Celda 'Clasificar' (3/3): cada región elegida, por tiles (se retoma), y su imagen a GEE."""
    c, meta = _elegido()
    if not c["regiones"]:
        raise RuntimeError("Marca al menos una región en el formulario.")
    if m0.ESTADO.get("ingesta_ok") is False:       # mejor enterarse ahora que tras horas de clasificar
        raise RuntimeError("GEE no podrá leer los tiles con tu cuenta (le falta el rol Storage Object Viewer en "
                           "gs://mapbiomas-fire): clasificar horas terminaría en una subida fallida. Pide el rol y "
                           "vuelve a correr la celda de autenticación.")
    faltan = insumos_faltantes(c["mes"])
    if faltan:
        raise RuntimeError(f"Faltan {len(faltan)} COG para {c['mes']} en el bucket, p. ej. {faltan[:3]}.")
    rec = cog.recientes(va.claves(c["mes"]))
    if rec:
        raise RuntimeError(f"El bucket está cambiando en {c['mes']} ({rec[0]} y {len(rec) - 1} más subidos en las "
                           "últimas 2 h): vuelve a correr la celda cuando terminen.")
    modelo = cargar_modelo(meta, hilos)
    firma = firma_cogs(c["mes"])       # una vez por corrida: las regiones comparten los mismos COG
    for n in c["regiones"]:
        geom = geometria_region(n)
        nt = len(tiles_region(geom))
        horas = nt * SEG_TILE / 3600
        print(f"r{n:02d} {c['mes']}: {nt} tiles, ~{horas:.1f} h. Los 3 mínimos/máximos se piden a GEE por tile.")
        if horas > HORAS_COLAB:
            print(f"    Más de {HORAS_COLAB} h: Colab se cortará antes; vuelve a correr la celda y sigue donde iba.")
        with m0.paso("clasificar", modelo=meta["modelo"], region=n, mes=c["mes"], umbral=c["umbral"]):
            r = clasificar_region(modelo, meta, c["umbral"], n, geom, c["mes"], hilos=hilos,
                                 firma=firma)
            print(f"    {r['ha']:,.0f} ha de fuego (aprox.)")
            subir(r["objetos"], meta, c["umbral"], n, c["mes"], c["reemplazar"])
    print(f"\nListo. Para verlas: en tu copia de gee/06_check_monthly_results.js, MONTHLY.path = '{m0.RF_MENSUAL}'.")
