"""Parámetros, autenticación y registro del cuaderno por macroregión del Monitor de Fuego Colombia.

Todo el código habla con el bucket por listar/leer/escribir/borrar de aquí. Así se puede correr en el PC contra una
carpeta local con la misma estructura (pruebas y simulación) sin tocar el bucket: usar_carpeta_local(ruta).
"""
import datetime as dt
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from .nucleo import cog, variables

# Proyecto de Cloud al que se cobra GEE (y el cliente del bucket): el del monitor, sin límite de cuota.
PROYECTO_EE = "mapbiomas-fire-485203"
CUENTA_SERVICIO = "mapbiomas-fire@mapbiomas.iam.gserviceaccount.com"     # la de la v1 para el bucket
BUCKET = cog.BUCKET
MONITOR = "sudamerica/colombia/CATALOG_01/MONITOR_01"
MUESTRAS = f"{MONITOR}/LIBRARY_SAMPLES"            # un CSV por tabla, exportado por el toolkit
# La biblioteca: un parquet por tabla. Va en una carpeta por versión de variables: la vieja (las _mos del usuario,
# TRAINING_PIXELS/*.parquet) no se mezcla con la de las variables de Luis.
PIXELES = f"{MONITOR}/TRAINING_PIXELS/{variables.VERSION}"
MODELOS = f"{MONITOR}/MODELS"
SUBIDAS = f"{MONITOR}/_classification_uploads"
REGISTROS = f"{MONITOR}/_logs/colab"
# Lo único que este Colab borra del bucket: parquet de tablas reemplazadas y bosques de grupo ya unidos.
BORRABLE = (f"{PIXELES}/", f"{MODELOS}/_parciales/")
# Assets de GEE (límites de las regiones y mapas mensuales). Desde el 18-dic en mapbiomas-fire-485203, no en
# mapbiomas-colombia, al que muchos intérpretes no tienen acceso. Las copias viejas siguen allá, sin usarse.
ASSETS = "projects/mapbiomas-fire-485203/assets/FIRE"
REGIONES_FC = f"{ASSETS}/AUXILIARY_DATA/regiones_fuego_colombia_v1"
# Clasificación mensual: una imagen por región y mes (rNN_AAAA-MM). Colección propia: el visor 06 de Luis junta todas
# las imágenes de una región y mes de su colección, y se mezclarían con las de su 05.
RF_MENSUAL = f"{ASSETS}/CATALOG_01/MONITOR_01/RF_MONTHLY/rf_macroregion_monthly"
CONFIG = Path(__file__).resolve().parent / "config"

ESTADO = {}             # lo que una celda deja a la siguiente: zona, seleccion, tablas, hiper, entrenado, umbral, modelo,
                        # clasificacion
_local = None           # carpeta que reemplaza al bucket (pruebas y simulación en el PC)
_registro = {"entradas": []}
_quien = None


# --- Configuración ----------------------------------------------------------------------------------------------------
def config(nombre):
    return json.loads((CONFIG / f"{nombre}.json").read_text(encoding="utf-8"))


def regiones():
    """{número: (region_nam, bioma)} de las 31 regiones del monitor."""
    return {int(n): (nombre, bioma) for bioma, rs in config("biomas").items() for n, nombre in rs.items()}


def prevalencia(bioma, mes):
    """Fracción del bioma quemada en `mes` según la Colección 1. Si aún no lo tiene, el promedio 2021-2025 de ese mes
    calendario (la regla del ajuste)."""
    p = config("prevalencias")[bioma]
    return p[mes] if mes in p else p[mes[5:]]


# --- Almacén: el bucket o una carpeta local con la misma estructura ---------------------------------------------------
def usar_carpeta_local(ruta):
    global _local
    if not ruta:
        _local = None
        return
    ruta = Path(ruta)
    if os.name == "nt":
        # Windows corta en 259 caracteres; la biblioteca llega a 280. El prefijo \\?\ quita ese límite.
        texto = str(ruta.resolve())
        ruta = Path(texto if texto.startswith("\\\\?\\") else "\\\\?\\" + texto)
    _local = ruta


def listar(prefijo):
    """[(nombre, generation, updated)] de los objetos cuyo nombre empieza por `prefijo` (como GCS: el prefijo puede ser
    parcial), ordenados por nombre. En la carpeta local, la generation es la hora de la última escritura en
    microsegundos, la misma idea que la generation de GCS."""
    if _local:
        base = _local / prefijo.rsplit("/", 1)[0] if "/" in prefijo else _local
        salida = []
        for p in (base.rglob("*") if base.is_dir() else []):
            nombre = p.relative_to(_local).as_posix()
            if p.is_file() and nombre.startswith(prefijo):
                salida.append((nombre, p.stat().st_mtime_ns // 1000,
                               dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc)))
        return sorted(salida)
    return [(b.name, b.generation, b.updated) for b in cog.cliente().list_blobs(BUCKET, prefix=prefijo)]


def leer(objeto):
    if _local:
        return (_local / objeto).read_bytes()
    return cog.cliente().bucket(BUCKET).blob(objeto).download_as_bytes()


def escribir(objeto, datos, tipo="application/octet-stream", nuevo=False):
    """`nuevo=True`: no pisa un objeto que ya existe, lanza FileExistsError (en GCS, precondición generation=0)."""
    if _local:
        p = _local / objeto
        if nuevo and p.exists():
            raise FileExistsError(objeto)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Atómico: un corte a mitad no deja un archivo truncado con el nombre final (la biblioteca lo daría por extraído).
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(datos)
        os.replace(tmp, p)
        return
    from google.cloud.storage.retry import DEFAULT_RETRY       # la versión de Colab puede no reintentar subidas
    from google.api_core.exceptions import PreconditionFailed
    try:
        cog.cliente().bucket(BUCKET).blob(objeto).upload_from_string(
            datos, content_type=tipo, retry=DEFAULT_RETRY, if_generation_match=0 if nuevo else None)
    except PreconditionFailed as e:
        raise FileExistsError(objeto) from e


def borrar(prefijo):
    """Con `prefijo` terminado en '/', borra todo lo que hay bajo esa carpeta; si no, SOLO el objeto de ese nombre exacto.
    En el bucket real (compartido entre países) solo dentro de BORRABLE. Lo que ya no existe no falla."""
    # En la biblioteca (TRAINING_PIXELS) solo archivos exactos: una carpeta se llevaría ~15 h de extracción.
    if _local is None and not (prefijo.startswith(BORRABLE[0]) and not prefijo.endswith("/")
                               or prefijo.startswith(BORRABLE[1])):
        raise ValueError(f"borrar solo dentro de TRAINING_PIXELS/ o MODELS/_parciales/: {prefijo!r}")
    objetos = [n for n, _, _ in listar(prefijo)] if prefijo.endswith("/") else [prefijo]
    for nombre in objetos:
        if _local:
            (_local / nombre).unlink(missing_ok=True)
        else:
            from google.api_core.exceptions import NotFound
            try:
                cog.cliente().bucket(BUCKET).blob(nombre).delete()
            except NotFound:
                pass


# --- Autenticación (Colab y PC) ------------------------------------------------------------------------------------
def autenticar(proyecto=PROYECTO_EE):
    """GEE con la cuenta del intérprete, como la v1. Para el bucket, la cuenta de servicio de la v1 si el intérprete
    puede suplantarla; si no, su propia cuenta. En Colab pide el inicio de sesión; en el PC usa las credenciales que
    dejan, una sola vez, `earthengine authenticate` (GEE) y `gcloud auth application-default login` (bucket).
    `proyecto`: el proyecto de Cloud con que se llama a GEE; los assets están en ASSETS."""
    import ee
    import google.auth
    from google.auth import impersonated_credentials
    from google.auth.exceptions import DefaultCredentialsError, RefreshError
    from google.auth.transport.requests import Request
    from google.api_core.exceptions import Forbidden, NotFound, Unauthorized
    from google.cloud import storage
    global _quien
    try:                          # en Colab el módulo existe; en el PC no
        from google.colab import auth
        en_colab = True
    except ImportError:
        en_colab = False
    if en_colab:
        auth.authenticate_user()
        ee.Authenticate()
    try:
        ee.Initialize(project=proyecto)
    except Exception as e:      # noqa: BLE001  sin credenciales, ee lanza EEException o un error de google.auth
        if en_colab:
            raise
        raise RuntimeError(f"GEE no inicia en {proyecto} ({type(e).__name__}: {e}). Si nunca te autenticaste en "
                           "este equipo, corre una vez: earthengine authenticate") from None
    alcance = ["https://www.googleapis.com/auth/cloud-platform"]
    try:
        fuente, _ = google.auth.default(scopes=alcance)
    except DefaultCredentialsError:
        raise RuntimeError("No hay credenciales para el bucket en este equipo. Corre una vez: "
                           "gcloud auth application-default login") from None
    # Para el bucket, el token suplantado solo necesita objetos de Storage (mínimo privilegio).
    sa = impersonated_credentials.Credentials(source_credentials=fuente, target_principal=CUENTA_SERVICIO,
                                              target_scopes=["https://www.googleapis.com/auth/devstorage.read_write"])
    aviso = ""
    try:
        sa.refresh(Request())
        credenciales, quien = sa, f"la cuenta de servicio {CUENTA_SERVICIO}"
    except RefreshError as e:
        credenciales, quien = fuente, "tu cuenta (no tienes permiso para suplantar la cuenta de servicio)"
        motivo = str(e.args[0]) if e.args else str(e)
        try:    # args[1] suele ser la respuesta JSON de Google, con el mensaje claro en error.message
            motivo += f" ({json.loads(e.args[1])['error']['message']})"
        except (IndexError, KeyError, TypeError, ValueError):
            pass
        aviso = f" Motivo: {motivo}"
        if "iam.serviceAccounts.getAccessToken" in str(e):
            aviso += (". Para usar la cuenta de servicio, pide que te agreguen al grupo "
                      "mapbiomas-net-fire@googlegroups.com (como en la v1)")
    cog.configurar(credenciales, PROYECTO_EE)
    _quien = None
    if usuario() == "desconocido":
        candidatos = (getattr(fuente, "service_account_email", None), getattr(fuente, "account", None))
        _quien = next((c for c in candidatos if isinstance(c, str) and "@" in c), "desconocido")
    print(f"Conectado como {usuario()}. Bucket con {quien}; GEE con tu cuenta en {proyecto}.{aviso}")

    # Sonda (a): las credenciales elegidas leen el bucket.
    try:
        blob = next(iter(cog.cliente().list_blobs(BUCKET, prefix=MUESTRAS + "/", max_results=1)), None)
    except Exception as e:      # noqa: BLE001
        raise RuntimeError(f"No se puede leer el bucket {BUCKET} con {quien}: {type(e).__name__}: {e}") from None
    # Sonda (b): GEE ingiere los mapas leyendo el gs:// con la cuenta PROPIA del intérprete (storage.objects.get).
    # No se usa bucket.exists(): pide un permiso de bucket que un rol de objetos no da.
    if credenciales is fuente or blob is None:
        ESTADO["ingesta_ok"] = True
    else:
        try:
            storage.Client(project=PROYECTO_EE, credentials=fuente).bucket(BUCKET).get_blob(blob.name)
            ESTADO["ingesta_ok"] = True
        except (Forbidden, Unauthorized, NotFound):
            ESTADO["ingesta_ok"] = False
            print("Ojo: tu cuenta no puede leer el bucket. GEE sube los mapas con tu cuenta, así que la última celda "
                  "fallará. Pide el rol 'Storage Object Viewer' en gs://mapbiomas-fire.")
    registrar("autenticar", bucket=quien, ingesta_ok=ESTADO["ingesta_ok"])


def usuario():
    """Correo de la cuenta activa de gcloud (Colab lo fija al autenticar); 'desconocido' si no se puede saber."""
    global _quien
    if _quien is None:
        import shutil
        try:
            r = subprocess.run([shutil.which("gcloud") or "gcloud", "config", "get-value", "account"],
                               capture_output=True, text=True, timeout=60)
            _quien = r.stdout.strip() or "desconocido"
        except (OSError, subprocess.SubprocessError):
            _quien = "desconocido"
    return _quien


# --- Registro: un json por sesión en _logs/colab/ ---------------------------------------------------------------------
def registrar(paso, **datos):
    """Agrega una entrada (quién, cuándo, qué paso, con qué parámetros) y sube el json de la sesión. Nunca lanza: el
    registro no debe tumbar el trabajo que registra ni tapar el error real de un paso."""
    try:
        if "archivo" not in _registro:
            ahora = dt.datetime.now(dt.timezone.utc)
            quien = usuario()
            _registro.update(usuario=quien, inicio=ahora.isoformat(timespec="seconds"),
                             archivo=f"{REGISTROS}/{ahora:%Y-%m-%d_%H%M%S}_{quien.split('@')[0]}.json")
        hora = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        try:    # se serializa al agregar: una entrada mala no envenena el resto de la sesión
            entrada = json.loads(json.dumps({"hora": hora, "paso": paso, **datos}, default=str))
        except (TypeError, ValueError):
            entrada = {"hora": hora, "paso": paso, "datos": repr(datos)}
        _registro["entradas"].append(entrada)
        escribir(_registro["archivo"], json.dumps(_registro, ensure_ascii=False, indent=1).encode("utf-8"),
                 "application/json")
    except Exception as e:      # noqa: BLE001
        print(f"(no se pudo guardar el registro: {type(e).__name__}: {e})")


@contextmanager
def paso(nombre, **parametros):
    """Registra un paso: inicio (queda rastro si Colab muere por RAM), y fin o error con la duración. Deja pasar el error."""
    t0 = time.perf_counter()
    registrar(nombre, estado="inicio", parametros=parametros)
    try:
        yield
    except BaseException as e:
        registrar(nombre, estado="error", parametros=parametros, segundos=round(time.perf_counter() - t0, 1),
                  error=f"{type(e).__name__}: {e}")
        raise
    registrar(nombre, estado="fin", parametros=parametros, segundos=round(time.perf_counter() - t0, 1))
