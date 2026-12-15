"""Separa una tabla conjunta del toolkit (multi_N_regiones) en una tabla por región, como si el intérprete hubiera
exportado cada región aparte: el asset en MONITOR_01/LIBRARY_SAMPLES y su CSV en el bucket, con el nombre y las propiedades
de una tabla normal (samples_0001_colombia_rNN_<nombre>_<AAAA_MM>). La tabla conjunta original no se toca.

    python herramientas/separar_conjuntas.py samples_0001_multi_2_regiones_2022_10 ...            # muestra qué haría
    python herramientas/separar_conjuntas.py --exportar samples_0001_multi_2_regiones_2022_10 ...

Cada polígono va a la región donde cae su centroide (las 31 regiones de GEE, las mismas con que M_3 recorta el mapa). El
CSV se exporta desde la MISMA tabla separada que el asset: así los dos quedan iguales (los system:index de un asset y de
su CSV del toolkit no coinciden, no sirven para emparejarlos).
"""
import sys
import time
from pathlib import Path

import ee

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab import M_0_parametros_autenticacion as m0  # noqa: E402

CARPETA = f"{m0.ASSETS}/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES"
# Todas las conjuntas que hay son de la ronda 0001 (la 000013 de r10+r12 también: es la misma ronda con otro número)
VERSION = "0001"
PROPIEDADES = ["comment", "created_at", "fire", "period", "region", "satellite", "shortname", "version"]


def partes(tabla):
    """{región: (nombre de la tabla nueva, FeatureCollection con las propiedades de una tabla normal)}."""
    regiones = ee.FeatureCollection(m0.REGIONES_FC)
    fc = ee.FeatureCollection(f"{CARPETA}/{tabla}")
    # Sin región (centroide fuera de las 31): -1, para que se vea en el conteo y no se pierda en silencio
    con = fc.map(lambda f: f.set("reg_n", ee.Feature(ee.Algorithms.If(
        regiones.filterBounds(f.geometry().centroid(1)).size().gt(0),
        regiones.filterBounds(f.geometry().centroid(1)).first(), ee.Feature(None, {"region": -1}))).get("region")))
    cuenta = con.aggregate_histogram("reg_n").getInfo()
    if "-1" in cuenta or "-1.0" in cuenta:
        raise SystemExit(f"{tabla}: hay polígonos fuera de las 31 regiones ({cuenta}): revisar antes de separar.")
    periodo = fc.aggregate_array("period").distinct().getInfo()
    if len(periodo) != 1:
        raise SystemExit(f"{tabla}: trae más de un mes ({periodo}).")
    nombres = dict(regiones.reduceColumns(ee.Reducer.toList(2), ["region", "region_nam"]).get("list").getInfo())
    salida = {}
    for n in sorted(int(float(r)) for r in cuenta):
        corto = nombres[n].lower()                         # Colombia_r12_Altillanura... → colombia_r12_altillanura...
        nombre = f"samples_{VERSION}_{corto}_{periodo[0]}"
        parte = (con.filter(ee.Filter.eq("reg_n", n))
                 .map(lambda f, rn=nombres[n], c=corto: f.set({
                     "region": rn, "shortname": c, "version": f"samples_{VERSION}",
                     "comment": f"separada de {tabla} por ubicación (14-dic-2026)"}).select(PROPIEDADES)))
        salida[n] = (nombre, parte)
    return salida


def existe(nombre):
    try:
        ee.data.getAsset(f"{CARPETA}/{nombre}")
        return True
    except ee.EEException:
        csv = f"{m0.MUESTRAS}/{nombre}.csv"
        return any(n == csv for n, _, _ in m0.listar(csv))


def main(argv):
    ee.Initialize(project="mldatossat")
    m0.usar_carpeta_local(None)
    exportar = "--exportar" in argv
    tareas = []
    for tabla in [a for a in argv if not a.startswith("--")]:
        for n, (nombre, parte) in partes(tabla).items():
            fuego = parte.aggregate_sum("fire").getInfo()
            total = parte.size().getInfo()
            print(f"{tabla} → r{n:02d}: {total} polígonos ({fuego} de fuego) → {nombre}", flush=True)
            if not exportar:
                continue
            if existe(nombre):
                raise SystemExit(f"{nombre} ya existe (asset o CSV): no se pisa.")
            for t in (ee.batch.Export.table.toAsset(parte, description=f"separar_asset_{nombre[8:]}"[:100],
                                                     assetId=f"{CARPETA}/{nombre}"),
                      ee.batch.Export.table.toCloudStorage(parte, description=f"separar_csv_{nombre[8:]}"[:100],
                                                           bucket=m0.BUCKET, fileNamePrefix=f"{m0.MUESTRAS}/{nombre}",
                                                           fileFormat="CSV")):
                t.start()
                tareas.append(t)
    while any(t.status()["state"] in ("READY", "RUNNING") for t in tareas):
        time.sleep(15)
    malas = [t.status() for t in tareas if t.status()["state"] != "COMPLETED"]
    for s in malas:
        print("FALLÓ:", s.get("description"), s.get("error_message"))
    if tareas:
        print(f"{len(tareas) - len(malas)} de {len(tareas)} exportaciones terminadas.")


if __name__ == "__main__":
    main(sys.argv[1:])
