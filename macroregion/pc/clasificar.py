"""Clasifica en el PC una lista de regiones y meses con UN modelo de MODELS/ y sube cada imagen a GEE, a la colección
que lee el visor (rf_macroregion_monthly). Usa el mismo código del cuaderno de Colab (macroregion/colab).

    python macroregion/pc/clasificar.py --modelo rf_macro_Orinoquia_20261215_r11-r13-r14-v1 --regiones 11 13 14 --meses 2026_01 2026_02
    python macroregion/pc/clasificar.py --modelo ... --regiones 14 --meses 2026_10 --prueba     # no sube nada

Por qué el modelo va explícito: "el más nuevo que tuvo la región" toma sin avisar un modelo de prueba o uno
descartado. Por qué no se pisa una imagen hecha con otro modelo sin --reemplazar: con varias personas clasificando,
reemplazar el mapa de otro tiene que ser una decisión. Se retoma solo: cada tile terminado queda en el bucket.
"""
import argparse
import functools
import os
import re
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))            # macroregion/, donde vive el paquete colab del cuaderno
from colab import M_0_parametros_autenticacion as m0  # noqa: E402
from colab import M_3_clasificar as m3  # noqa: E402
from colab.nucleo import cog  # noqa: E402
from colab.nucleo import variables as va  # noqa: E402

INTENTOS, ESPERA_S = 3, 5 * 60      # como el lote del PC: cada intento reaprovecha los tiles ya hechos
MES = re.compile(r"\d{4}_(0[1-9]|1[0-2])")


def argumentos(argv=None):
    p = argparse.ArgumentParser(description="Clasifica regiones y meses con un modelo de MODELS/ y los sube a GEE.")
    p.add_argument("--modelo", required=True, help="nombre del modelo en MODELS/, sin .json ni .joblib")
    p.add_argument("--regiones", required=True, nargs="+", type=int, help="números de región, p. ej. 11 13 14")
    p.add_argument("--meses", required=True, nargs="+", help="meses como AAAA_MM, p. ej. 2026_01 2026_02")
    p.add_argument("--umbral", type=float, help="por defecto, el que se guardó con el modelo")
    p.add_argument("--hilos", type=int, default=os.cpu_count(), help="por defecto, todos los núcleos")
    p.add_argument("--reemplazar", action="store_true",
                   help="reemplaza una imagen que ya está en GEE hecha con otro modelo")
    p.add_argument("--prueba", action="store_true",
                   help="no sube nada: clasifica ~25 km dentro de la primera región en el primer mes")
    p.add_argument("--proyecto", default=m0.PROYECTO_EE, help="proyecto de Cloud con que se llama a GEE")
    p.add_argument("--registros", type=Path, default=AQUI / "registros", help="carpeta de los logs")
    a = p.parse_args(argv)
    malos = [m for m in a.meses if not MES.fullmatch(m)]
    if malos:
        p.error(f"los meses van como AAAA_MM (p. ej. 2026_03): {malos}")
    if a.hilos < 1:
        p.error("--hilos va desde 1")
    if a.umbral is not None and not 0 < a.umbral < 1:
        p.error("--umbral va entre 0 y 1")
    return a


def buscar_modelo(nombre, modelos):
    """El json de `nombre` entre `modelos` (los de m3.modelos()). Si no está, el error lista los que hay."""
    for meta in modelos:
        if meta["modelo"] == nombre:
            return meta
    hay = "\n  ".join(sorted(m["modelo"] for m in modelos))
    raise SystemExit(f"No hay un modelo {nombre!r} en MODELS/. Los que hay:\n  {hay}")


def validar_regiones(meta, regiones, biomas):
    """Corta si una región no es del bioma del modelo. Devuelve las que el modelo no vio al entrenar (solo se avisa:
    hoy r05 y r31 se clasifican con el modelo de su bioma, sin muestras propias)."""
    del_bioma = {int(r) for r in biomas[meta["bioma"]]}
    ajenas = [r for r in regiones if r not in del_bioma]
    if ajenas:
        raise SystemExit(f"{meta['modelo']} es de {meta['bioma']} y estas regiones no: {ajenas}")
    return [r for r in regiones if r not in meta["regiones"]]


def decidir(previo, modelo, umbral, reemplazar):
    """Qué hacer con una región y mes según la imagen que ya está en GEE. `previo` es None si no hay imagen, o
    (modelo o "", umbral o None) si la hay. Otro umbral es otro mapa, igual que otro modelo."""
    if previo is None:
        return "clasificar"
    if previo[0] == modelo and previo[1] is not None and abs(previo[1] - umbral) < 1e-6:
        return "ya estaba"
    return "reemplazar" if reemplazar else "saltada"


def con_reintentos(fn, intentos=INTENTOS, espera=ESPERA_S, aviso=print):
    """fn() hasta `intentos` veces, con `espera` segundos entre uno y otro. Devuelve lo que devuelva fn o relanza el
    último error."""
    for k in range(1, intentos + 1):
        try:
            return fn()
        except Exception as e:      # noqa: BLE001  corte de red, GEE ocupado, un COG resubido: el siguiente retoma
            if k == intentos:
                raise
            aviso(f"    intento {k} de {intentos} falló ({type(e).__name__}: {e}); el siguiente en {espera // 60} min")
            time.sleep(espera)


def aviso_a(archivo):
    """Una función que escribe en la consola y agrega la línea, con la hora, al log de la región y mes."""
    archivo.parent.mkdir(parents=True, exist_ok=True)

    def aviso(texto):
        with open(archivo, "a", encoding="utf-8") as f:     # primero el log: si print falla, la línea no se pierde
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {texto}\n")
        print(texto, flush=True)
    return aviso


def resumen(resultados):
    """Una línea por estado, p. ej. 'hecha: r11 2026_01, r13 2026_01'."""
    por = {}
    for (region, mes), estado in resultados.items():
        por.setdefault(estado, []).append(f"r{region:02d} {mes}")
    return "\n".join(f"{estado}: {', '.join(v)}" for estado, v in por.items())


def modelo_previo(region, mes):
    """None si la imagen de esa región y mes no está en GEE; si está, (modelo o "", umbral o None) de sus propiedades.
    getInfo devuelve None solo ante un 404; cualquier otro error (permisos, cuota, 5xx) sube y con_reintentos reintenta
    en vez de dar la imagen por inexistente."""
    import ee
    info = ee.data.getInfo(f"{m0.RF_MENSUAL}/{m3.nombre_imagen(region, mes)}")
    if info is None:
        return None
    props = info.get("properties", {})
    u = props.get("umbral")
    return props.get("model", ""), None if u is None else float(u)


def una(modelo, meta, umbral, region, mes, reemplazar, hilos, aviso):
    """Clasifica y sube una región en un mes. Devuelve el estado: hecha, ya estaba o saltada."""
    previo = modelo_previo(region, mes)
    que = decidir(previo, meta["modelo"], umbral, reemplazar)
    if que in ("ya estaba", "saltada"):
        m, u = previo
        u = "sin dato" if u is None else f"{u:.2f}"
        if que == "ya estaba":
            aviso(f"r{region:02d} {mes}: ya está en GEE con {m} (umbral {u})")
        else:
            aviso(f"r{region:02d} {mes}: saltada, ya está en GEE hecha con {m or 'otro modelo'} (umbral {u}); "
                  "--reemplazar la pisa")
        return que
    geom = m3.geometria_region(region)
    aviso(f"r{region:02d} {mes} con {meta['modelo']} (umbral {umbral:.2f}): {len(m3.tiles_region(geom))} tiles")
    t0 = time.perf_counter()
    with m0.paso("clasificar", modelo=meta["modelo"], region=region, mes=mes, umbral=umbral):
        # firma no se pasa a propósito: cada intento la recalcula, y un COG regenerado entre intentos abre carpeta nueva
        r = m3.clasificar_region(modelo, meta, umbral, region, geom, mes, hilos=hilos, aviso=aviso)
        aviso(f"    {r['ha']:,.0f} ha de fuego (aprox.), {(time.perf_counter() - t0) / 60:.0f} min")
        # subir() no pisa una imagen que alguien subió mientras tanto: entonces queda como saltada
        subio = m3.subir(r["objetos"], meta, umbral, region, mes, reemplazar=que == "reemplazar", aviso=aviso)
    return "hecha" if subio else "saltada"


def faltan_cogs(mes):
    """El mensaje si al bucket le faltan mosaicos de `mes` (no se puede clasificar), o None."""
    faltan = m3.insumos_faltantes(mes)
    if faltan:
        return f"{mes}: faltan {len(faltan)} COG en el bucket (p. ej. {faltan[:3]}); no se clasifica ese mes"
    return None


def prueba(modelo, umbral, region, mes, hilos):
    """~25 km dentro de la región sin subir nada: comprueba permisos, mosaicos, mín./máx. de GEE y el modelo."""
    punto = m3.geometria_region(region).representative_point()
    t0 = time.perf_counter()
    b, _ = m3.vista_rapida(modelo, umbral, mes, punto.y, punto.x, hilos=hilos)
    fuego, con_dato = int((b[0] == 1).sum()), int((b[0] != m3.SIN_DATO).sum())
    print(f"Prueba OK: r{region:02d} {mes} alrededor de ({punto.y:.3f}, {punto.x:.3f}): {fuego * 0.01:,.0f} ha de "
          f"fuego en {con_dato * 0.01:,.0f} ha con dato, {(time.perf_counter() - t0) / 60:.1f} min. No se subió nada.")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):      # un carácter raro en un error no debe tumbar print con la salida redirigida
        sys.stdout.reconfigure(errors="replace")
    a = argumentos(argv)
    try:
        m0.autenticar(a.proyecto)
    except RuntimeError as e:      # falta el login: una línea clara, no un traceback
        raise SystemExit(str(e)) from None
    meta = buscar_modelo(a.modelo, m3.modelos())
    no_vistas = validar_regiones(meta, a.regiones, m0.config("biomas"))
    if no_vistas:
        print(f"Ojo: {meta['modelo']} no vio estas regiones al entrenar: {no_vistas}")
    umbral = meta["umbral"] if a.umbral is None else a.umbral
    if not a.prueba and m0.ESTADO.get("ingesta_ok") is False:      # mejor saberlo antes de horas de clasificar
        raise SystemExit("GEE no podrá leer los tiles con tu cuenta: pide el rol Storage Object Viewer en "
                         "gs://mapbiomas-fire y vuelve a correr.")
    modelo = m3.cargar_modelo(meta, a.hilos)
    if a.prueba:
        error = faltan_cogs(a.meses[0])
        if error:
            raise SystemExit(error)
        prueba(modelo, umbral, a.regiones[0], a.meses[0], a.hilos)
        if m0.ESTADO.get("ingesta_ok") is False:
            print("La prueba clasificó bien, pero las corridas reales fallarán hasta que tu cuenta tenga el rol "
                  "Storage Object Viewer en gs://mapbiomas-fire.")
            return 1
        return 0
    resultados = {}
    for mes in a.meses:
        error = faltan_cogs(mes)
        if error:
            for r in a.regiones:
                aviso_a(a.registros / f"r{r:02d}_{mes}.log")(error)      # imprime y deja en el log de cada región el porqué
                resultados[(r, mes)] = "falló"
            continue
        rec = cog.recientes(va.claves(mes))
        if rec:
            print(f"Ojo: {len(rec)} COG de {mes} se subieron hace menos de 2 h (p. ej. {rec[0]}). Si uno cambia "
                  "mientras se lee, ese intento falla y el siguiente empieza en una carpeta nueva.", flush=True)
        for region in a.regiones:
            aviso = aviso_a(a.registros / f"r{region:02d}_{mes}.log")
            try:
                resultados[(region, mes)] = con_reintentos(
                    functools.partial(una, modelo, meta, umbral, region, mes, a.reemplazar, a.hilos, aviso),
                    aviso=aviso)
            except Exception as e:      # noqa: BLE001  una región que falla no frena las demás
                aviso(f"r{region:02d} {mes}: falló tras {INTENTOS} intentos ({type(e).__name__}: {e})")
                resultados[(region, mes)] = "falló"
    print("\nResumen\n" + resumen(resultados), flush=True)
    return 1 if "falló" in resultados.values() else 0


if __name__ == "__main__":
    sys.exit(main())
