import json
import os
import sys
import types

import pytest
from google.auth.exceptions import RefreshError

from colab import M_0_parametros_autenticacion as m0
from colab.nucleo import cog


def test_almacen_local(almacen):
    m0.escribir("a/b/uno.txt", b"1")
    m0.escribir("a/b/dos.txt", b"22")
    assert m0.leer("a/b/dos.txt") == b"22"
    assert [n for n, _, _ in m0.listar("a/")] == ["a/b/dos.txt", "a/b/uno.txt"]
    m0.borrar("a/b/uno.txt")
    assert [n for n, _, _ in m0.listar("a/")] == ["a/b/dos.txt"]
    assert m0.listar("no/existe/") == []


def test_listar_con_prefijo_parcial_como_gcs(almacen):
    m0.escribir("a/b/uno.txt", b"1")
    m0.escribir("a/b/otro.txt", b"2")
    assert [n for n, _, _ in m0.listar("a/b/u")] == ["a/b/uno.txt"]


def test_escribir_local_no_deja_temporales(almacen):
    m0.escribir("a/x.bin", b"1")
    m0.escribir("a/x.bin", b"22")
    assert m0.leer("a/x.bin") == b"22" and [n for n, _, _ in m0.listar("a/")] == ["a/x.bin"]


def test_borrar_nombre_exacto_o_carpeta(almacen):
    m0.escribir("a/b/uno.txt", b"1")
    m0.escribir("a/b/uno.txt2", b"2")
    m0.borrar("a/b/uno.txt")
    assert [n for n, _, _ in m0.listar("a/")] == ["a/b/uno.txt2"]
    m0.borrar("a/b/uno.txt")                      # ya no existe: no falla
    m0.escribir("a/b/uno.txt", b"1")
    m0.borrar("a/b/")
    assert m0.listar("a/") == []


@pytest.mark.parametrize("prefijo", ["", "sudamerica/otro_pais/", m0.MONITOR + "/", m0.MODELOS + "/modelo.joblib",
                                     m0.PIXELES + "/", m0.PIXELES + "/r19/"])
def test_borrar_en_el_bucket_solo_lo_borrable(prefijo):
    m0.usar_carpeta_local(None)
    with pytest.raises(ValueError, match="TRAINING_PIXELS"):     # y no el RuntimeError de sin_bucket
        m0.borrar(prefijo)


@pytest.mark.parametrize("prefijo", [m0.PIXELES + "/r19/x.parquet", m0.MODELOS + "/_parciales/abc/"])
def test_borrar_en_el_bucket_deja_pasar_lo_borrable(prefijo):
    m0.usar_carpeta_local(None)
    with pytest.raises(RuntimeError, match="bucket real"):       # pasó el guardia y llegó a cog.cliente
        m0.borrar(prefijo)


@pytest.mark.skipif(os.name != "nt", reason="el límite de 259 caracteres es de Windows")
def test_rutas_largas_en_windows(almacen):
    objeto = "c" * 150 + "/" + "f" * 120 + ".parquet"
    assert len(str(almacen)) + len(objeto) > 300
    m0.escribir(objeto, b"datos")
    assert m0.leer(objeto) == b"datos"
    assert [n for n, _, _ in m0.listar("c")] == [objeto]
    m0.borrar(objeto)
    assert m0.listar("c") == []


def _simular_colab(monkeypatch, fuente, suplantada, cliente_propio=None):
    """Dobles de Colab/EE/google.auth para correr autenticar() en el PC. Devuelve la lista de credenciales configuradas."""
    import google.auth
    from google.auth import impersonated_credentials
    from google.cloud import storage
    configuradas = []

    class ClienteFalso:
        def list_blobs(self, bucket, prefix=None, max_results=None):
            return [types.SimpleNamespace(name=f"{m0.MUESTRAS}/x.csv")]

    colab = types.ModuleType("google.colab")
    colab.auth = types.SimpleNamespace(authenticate_user=lambda: None)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.auth", colab.auth)
    monkeypatch.setitem(sys.modules, "ee", types.SimpleNamespace(Authenticate=lambda: None, Initialize=lambda **k: None))
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (fuente, None))
    monkeypatch.setattr(impersonated_credentials, "Credentials", suplantada)
    if cliente_propio:
        monkeypatch.setattr(storage, "Client", cliente_propio)
    monkeypatch.setattr(cog, "configurar", lambda cred, proyecto: configuradas.append(cred))
    monkeypatch.setattr(cog, "cliente", lambda: ClienteFalso())
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    return configuradas


def test_autenticar_con_suplantacion_pero_sin_lectura_propia_avisa(almacen, monkeypatch, capsys):
    from google.api_core.exceptions import Forbidden
    fuente = types.SimpleNamespace(nombre="fuente")

    class SuplantadaOK:
        def __init__(self, **kw):
            pass

        def refresh(self, request):
            pass

    class ClientePropio:
        def __init__(self, project=None, credentials=None):
            assert credentials is fuente, "la sonda (b) debe usar la cuenta PROPIA"

        def bucket(self, nombre):
            return self

        def get_blob(self, nombre):
            raise Forbidden("sin storage.objects.get")

    configuradas = _simular_colab(monkeypatch, fuente, SuplantadaOK, ClientePropio)
    m0.autenticar()
    assert isinstance(configuradas[0], SuplantadaOK)
    assert m0.ESTADO["ingesta_ok"] is False
    assert "Storage Object Viewer" in capsys.readouterr().out
    assert _entradas()["entradas"][-1]["ingesta_ok"] is False


@pytest.mark.parametrize("cuenta, esperado", [("ana@ejemplo.org", "ana@ejemplo.org"), ("default", "desconocido")])
def test_respaldo_de_usuario_exige_arroba(almacen, monkeypatch, cuenta, esperado):
    class SinPermiso:
        def __init__(self, **kw):
            pass

        def refresh(self, request):
            raise RefreshError("x")

    _simular_colab(monkeypatch, types.SimpleNamespace(account=cuenta), SinPermiso)
    monkeypatch.setattr(m0, "usuario", lambda: m0._quien or "desconocido")     # gcloud no sabe quién es
    m0.autenticar()
    assert m0._quien == esperado


def _entradas():
    [(nombre, _, _)] = m0.listar(m0.REGISTROS + "/")
    return json.loads(m0.leer(nombre))


def test_registro_va_al_almacen(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    with m0.paso("probar", zona="r19"):
        pass
    r = _entradas()
    assert r["usuario"] == "ana@ejemplo.org"
    inicio, fin = r["entradas"]
    assert inicio["estado"] == "inicio" and fin["estado"] == "fin" and fin["paso"] == "probar"
    assert fin["parametros"] == {"zona": "r19"} and "segundos" in fin


def test_paso_que_falla_registra_el_error_y_lo_deja_salir(almacen):
    with pytest.raises(ValueError, match="roto"):
        with m0.paso("malo"):
            raise ValueError("roto")
    ultima = _entradas()["entradas"][-1]
    assert ultima["estado"] == "error" and "ValueError: roto" in ultima["error"]


def test_entrada_no_serializable_no_envenena_la_sesion(almacen):
    m0.registrar("raro", datos={(1, 2): 3})                  # clave que json no admite
    m0.registrar("normal")
    assert [e["paso"] for e in _entradas()["entradas"]] == ["raro", "normal"]


def test_autenticar_sin_permiso_de_suplantar(almacen, monkeypatch, capsys):
    import google.auth
    from google.auth import impersonated_credentials
    fuente = types.SimpleNamespace(nombre="fuente")
    configuradas = []

    class SuplantadaSinPermiso:
        def __init__(self, **kw):
            pass

        def refresh(self, request):
            raise RefreshError("Permission 'iam.serviceAccounts.getAccessToken' denied", '{"error": {"message": "el mensaje claro"}}')

    class ClienteFalso:
        def list_blobs(self, bucket, prefix=None, max_results=None):
            return [types.SimpleNamespace(name="x.csv")]

    colab = types.ModuleType("google.colab")
    colab.auth = types.SimpleNamespace(authenticate_user=lambda: None)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.auth", colab.auth)
    monkeypatch.setitem(sys.modules, "ee", types.SimpleNamespace(Authenticate=lambda: None, Initialize=lambda **k: None))
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (fuente, None))
    monkeypatch.setattr(impersonated_credentials, "Credentials", SuplantadaSinPermiso)
    monkeypatch.setattr(cog, "configurar", lambda cred, proyecto: configuradas.append((cred, proyecto)))
    monkeypatch.setattr(cog, "cliente", lambda: ClienteFalso())
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")

    m0.autenticar()

    assert configuradas == [(fuente, m0.PROYECTO_EE)]
    assert m0.ESTADO["ingesta_ok"] is True
    salida = capsys.readouterr().out
    assert "mapbiomas-net-fire@googlegroups.com" in salida and "el mensaje claro" in salida
    assert _entradas()["entradas"][-1]["ingesta_ok"] is True


def test_rutas_de_la_version_de_variables():
    assert m0.PIXELES.endswith("/MONITOR_01/TRAINING_PIXELS/v2_luis") and m0.BORRABLE[0] == m0.PIXELES + "/"
    assert m0.RF_MENSUAL == "projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_MONTHLY/rf_macroregion_monthly"
    assert not hasattr(m0, "REGIONAL")


def test_computo_en_mapbiomas_fire_y_assets_en_mapbiomas_colombia():
    # GEE se cobra a mapbiomas-fire-485203 (sin límite de cuota), pero los assets siguen viviendo en mapbiomas-colombia:
    # cambiar el proyecto de cómputo no debe mover la ruta de los assets.
    assert m0.PROYECTO_EE == "mapbiomas-fire-485203"
    assert m0.ASSETS == "projects/mapbiomas-colombia/assets/FIRE"


def test_escribir_nuevo_no_pisa(almacen):
    m0.escribir("a/x.bin", b"1", nuevo=True)
    with pytest.raises(FileExistsError):
        m0.escribir("a/x.bin", b"2", nuevo=True)
    assert m0.leer("a/x.bin") == b"1"


def _simular_pc(monkeypatch, sin_adc=False):
    """Fuera de Colab: sin google.colab; ee y google.auth de mentira, y sin permiso de suplantar la cuenta de servicio.
    Devuelve las llamadas a ee."""
    import google.auth
    from google.auth import impersonated_credentials
    from google.auth.exceptions import DefaultCredentialsError
    llamadas = []

    class SinPermiso:
        def __init__(self, **kw):
            pass

        def refresh(self, request):
            raise RefreshError("x")

    class ClienteFalso:
        def list_blobs(self, bucket, prefix=None, max_results=None):
            return [types.SimpleNamespace(name=f"{m0.MUESTRAS}/x.csv")]

    def default(scopes=None):
        if sin_adc:
            raise DefaultCredentialsError("no hay ADC")
        return types.SimpleNamespace(nombre="fuente"), None

    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    monkeypatch.setitem(sys.modules, "ee", types.SimpleNamespace(
        Authenticate=lambda: llamadas.append("Authenticate"), Initialize=lambda **k: llamadas.append(("Initialize", k))))
    monkeypatch.setattr(google.auth, "default", default)
    monkeypatch.setattr(impersonated_credentials, "Credentials", SinPermiso)
    monkeypatch.setattr(cog, "configurar", lambda cred, proyecto: None)
    monkeypatch.setattr(cog, "cliente", lambda: ClienteFalso())
    monkeypatch.setattr(m0, "usuario", lambda: "miguel@ejemplo.org")
    return llamadas


def test_autenticar_en_el_pc_no_pide_inicio_de_sesion(almacen, monkeypatch, capsys):
    llamadas = _simular_pc(monkeypatch)
    m0.autenticar("otro-proyecto")
    assert llamadas == [("Initialize", {"project": "otro-proyecto"})]       # ni Colab ni ee.Authenticate()
    assert "GEE con tu cuenta en otro-proyecto" in capsys.readouterr().out
    assert m0.ESTADO["ingesta_ok"] is True


def test_autenticar_en_el_pc_sin_credenciales_del_bucket_dice_que_correr(almacen, monkeypatch):
    _simular_pc(monkeypatch, sin_adc=True)
    with pytest.raises(RuntimeError, match="gcloud auth application-default login"):
        m0.autenticar()


def test_autenticar_en_el_pc_sin_credenciales_de_gee_dice_que_correr(almacen, monkeypatch):
    _simular_pc(monkeypatch)

    def sin_credenciales(**k):
        raise Exception("Please authorize access to your Earth Engine account")
    monkeypatch.setitem(sys.modules, "ee", types.SimpleNamespace(Authenticate=lambda: None, Initialize=sin_credenciales))
    with pytest.raises(RuntimeError, match="earthengine authenticate"):
        m0.autenticar()
