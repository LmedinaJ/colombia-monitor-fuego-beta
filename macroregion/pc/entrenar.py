"""Entrena en el PC un modelo por macroregión con el mismo código del cuaderno de Colab (macroregion/colab) y lo
guarda en MODELS/ con el umbral de mayor F1. El json lleva la curva entera: al clasificar se puede usar otro umbral.

    python macroregion/pc/entrenar.py Orinoquia                  # todas las regiones del bioma con muestras
    python macroregion/pc/entrenar.py r11-r13-r14 --hilos 8       # un grupo de regiones de un mismo bioma
    python macroregion/pc/entrenar.py r01 --prueba               # ensayo: guarda en MODELS/_pruebas/

Usa las versiones de muestras que el Colab marca por defecto: todas menos las excluidas en config/versiones.json.
Se retoma solo: las tablas ya extraídas y los bosques de grupo ya guardados no se rehacen.
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))            # macroregion/, donde vive el paquete colab del cuaderno
from colab import M_0_parametros_autenticacion as m0  # noqa: E402
from colab import M_1_muestras as m1  # noqa: E402
from colab import M_2_entrenar as m2  # noqa: E402
from colab.nucleo import rf  # noqa: E402

# Una zona que falla (corte de red, mosaicos que se están resubiendo) se reintenta: 3 rondas, cada 30 min.
RONDAS, ESPERA_S = 3, 30 * 60
ZONA = re.compile(r"r\d{1,2}(-r\d{1,2})*")


def argumentos(argv=None):
    p = argparse.ArgumentParser(description="Entrena y guarda un modelo por macroregión en MODELS/.")
    p.add_argument("zonas", nargs="+", help="un bioma (p. ej. Orinoquia) o regiones de un bioma (p. ej. r11-r13-r14)")
    # 4 hilos: con 16, Andes llegó a 8,5 GB; Caribe con 2 pide de 7 a 9 GB. Con más RAM se puede subir.
    p.add_argument("--hilos", type=int, default=4, help="núcleos para extraer y entrenar (por defecto 4, por la RAM)")
    p.add_argument("--proyecto", default=m0.PROYECTO_EE, help="proyecto de Cloud con que se llama a GEE")
    p.add_argument("--prueba", action="store_true", help="guarda en MODELS/_pruebas/, que no aparece al clasificar")
    a = p.parse_args(argv)
    if a.hilos < 1:
        p.error("--hilos tiene que ser 1 o más")
    return a


def zona(nombre, biomas):
    """(bioma, regiones) de un bioma de config/biomas.json o de un grupo como r11-r13-r14, de un mismo bioma."""
    if nombre in biomas:
        return nombre, sorted(int(r) for r in biomas[nombre])
    if not ZONA.fullmatch(nombre):
        raise SystemExit(f"{nombre!r} no es un bioma ({', '.join(biomas)}) ni un grupo de regiones como r11-r13-r14")
    regiones = sorted({int(x) for x in nombre[1:].split("-r")})
    bioma_de = {int(r): b for b, rs in biomas.items() for r in rs}
    sin = [r for r in regiones if r not in bioma_de]
    if sin:
        raise SystemExit(f"{nombre}: estas regiones no existen: {sin}")
    bs = sorted({bioma_de[r] for r in regiones})
    if len(bs) > 1:
        raise SystemExit(f"{nombre}: las regiones de una zona tienen que ser de un mismo bioma, y estas son de {bs}")
    return bs[0], regiones


def versiones(t, regiones, excluidas):
    """Las versiones de muestras que hay en las tablas de esas regiones, menos las excluidas: la regla por defecto del
    formulario del Colab. Se unen, no se reemplazan (las 0004 traen solo agua)."""
    presentes = t[t["region"].isin(regiones)]["version"].dropna().unique()
    return sorted(v for v in presentes if v not in excluidas)


def seleccion(nombre, t):
    """Las tablas de la zona y lo que hace falta para nombrar el modelo: (bioma, tablas, regiones con tablas,
    regiones del bioma con tablas). Si son iguales, el modelo se nombra sin regiones (el bioma completo)."""
    biomas, excluidas = m0.config("biomas"), m0.config("versiones")["excluidas"]
    bioma, regiones = zona(nombre, biomas)
    sel = m1.de_la_zona(t, regiones, versiones(t, regiones, excluidas))
    del_bioma = sorted(int(r) for r in biomas[bioma])
    todas = m1.de_la_zona(t, del_bioma, versiones(t, del_bioma, excluidas))
    return (bioma, sel, sorted(int(r) for r in sel["region"].unique()),
            sorted(int(r) for r in todas["region"].unique()))


def a_pruebas():
    """--prueba: el modelo y sus bosques de grupo van a MODELS/_pruebas/, que m3.modelos() no lista (solo mira
    MODELS/rf_macro_*). M_2 arma sus rutas con m0.MODELOS al llamar, así que basta cambiarla; BORRABLE también, para
    que guardar() pueda borrar los bosques de grupo de la prueba al terminar."""
    m0.MODELOS = f"{m0.MODELOS}/_pruebas"
    m0.BORRABLE = (m0.BORRABLE[0], f"{m0.MODELOS}/_parciales/")


def entrenar_zona(nombre, t, hilos):
    """Extrae lo que falte, entrena, elige el umbral de mayor F1 y guarda. Devuelve el nombre del modelo."""
    bioma, sel, con, todas = seleccion(nombre, t)
    print(f"\n=== {nombre}: {bioma}, regiones {con}, {len(sel)} tablas de {sel['mes'].nunique()} meses ===", flush=True)
    m0.ESTADO.update(seleccion=sel, zona={"bioma": bioma, "regiones": con})
    t0 = time.perf_counter()
    m1.preparar(hilos=hilos)
    print(f"extracción: {(time.perf_counter() - t0) / 60:.0f} min", flush=True)
    t0 = time.perf_counter()
    with m0.paso("entrenar", regiones=con, tablas=len(sel), hiper=rf.HIPER_GEE):
        r = m2.entrenar(sel, bioma, rf.HIPER_GEE, hilos=hilos)
    ref = m0.config("recomendaciones").get(bioma, {}).get("umbral")
    if r["curva"] is None:       # un solo mes: sin curva; como en el Colab, el umbral arranca en la referencia del estudio
        u = round(ref if ref is not None else 0.5, 2)
        calidad = "un solo mes, sin curva"
    else:
        u = rf.umbral_inicial(r["curva"])
        c = r["curva"].loc[u]
        calidad = f"F1 {c['f1']:.3f}, fuego perdido {c['perdido']:.1%}"
    with m0.paso("guardar", regiones=con, umbral=u):
        modelo = m2.guardar(r, sel, con, bioma, u, completo=con == todas)
    print(f"modelo {modelo} en {m0.MODELOS}: {(time.perf_counter() - t0) / 60:.0f} min; umbral {u:.2f} ({calidad}; "
          f"referencia del estudio {ref})", flush=True)
    return modelo


def main(argv=None):
    a = argumentos(argv)
    if hasattr(sys.stdout, "reconfigure"):          # salida redirigida en Windows: un carácter raro no tumba el print
        sys.stdout.reconfigure(errors="replace")
    biomas = m0.config("biomas")
    for z in a.zonas:               # un nombre mal escrito corta aquí, no tras horas de extracción
        zona(z, biomas)
    try:
        m0.autenticar(a.proyecto)
    except RuntimeError as e:      # falta el login: una línea clara, no un traceback
        raise SystemExit(str(e)) from None
    if a.prueba:
        a_pruebas()
    t = m1.tablas()
    for z in a.zonas:
        if seleccion(z, t)[1].empty:
            raise SystemExit(f"{z}: no hay tablas de muestras en versiones no excluidas.")
    pendientes, fallos = list(a.zonas), []
    for ronda in range(1, RONDAS + 1):
        fallos = []
        for z in pendientes:
            try:
                entrenar_zona(z, t, a.hilos)
            except Exception:       # noqa: BLE001  una zona que falla no frena las demás; lo hecho queda guardado
                traceback.print_exc()
                fallos.append(z)
        if not fallos or ronda == RONDAS:
            break
        print(f"\nronda {ronda}: fallaron {fallos}; se reintentan en {ESPERA_S // 60} min (lo ya extraído y "
              "entrenado no se rehace)", flush=True)
        pendientes = fallos
        time.sleep(ESPERA_S)
        t = m1.tablas()             # por si alguien resubió un CSV mientras tanto
    print(f"\nFIN. Fallaron: {fallos or 'ninguna'}", flush=True)
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
