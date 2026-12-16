import io
import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from colab import M_0_parametros_autenticacion as m0
from colab import M_2_entrenar as m2
from colab import M_3_clasificar as m3
from colab.nucleo import cog, rf
from colab.nucleo import variables as va


def _caja_tile(tr, tc, margen=0.5):
    T, S = va.TILE, cog.S
    o, n = cog.TX + tc * T * S, cog.TY - tr * T * S
    return box(o + margen * S, n - (T - margen) * S, o + (T - margen) * S, n - margen * S)


def test_codificar():
    prob = np.array([0.9, 0.85, 0.3, np.nan])
    doy = np.array([280, 281, 282, 0], np.int16)
    b = m3.codificar(prob, doy, 0.85)
    assert b.dtype == np.int16 and b.shape == (3, 4)
    assert b[0].tolist() == [1, 0, 0, 255]               # fuego = probabilidad MAYOR que el umbral (como la curva)
    assert b[1].tolist() == [90, 85, 30, 255] and b[2].tolist() == [280, 281, 282, 0]


def test_tiles_region():
    assert m3.tiles_region(_caja_tile(179, 282)) == [(179, 282)]
    grande = _caja_tile(179, 282).union(_caja_tile(180, 283)).envelope
    assert m3.tiles_region(grande) == [(179, 282), (179, 283), (180, 282), (180, 283)]


def test_nombre_y_propiedades_para_el_06():
    assert m3.nombre_imagen(19, "2026_03") == "r19_2026-03"
    meta = {"modelo": "rf_macro_Andes_20261210-v1", "umbral": 0.93, "bioma": "Andes", "variables_version": "v2_luis",
            "fecha": "2026-12-10T12:00:00+00:00"}
    p = m3.propiedades(meta, 19, "2026_03", umbral=0.9)
    assert (p["region"], p["year"], p["month"], p["date"]) == (19, 2026, 3, "2026-03")
    assert p["model"] == "rf_macro_Andes_20261210-v1" and p["umbral"] == 0.9 and p["minmax_al_vuelo"] == "true"


def test_entrenamiento_por_region_y_mes():
    # Los JSON del 11-dic no traen 'region' en cada tabla: todo sale del nombre. El 0004 (solo agua) repite el mes.
    meta = {"tablas": [{"tabla": "samples_0001_colombia_r10_piedemonte_meta_macarena_2024_01", "generation": 1},
                       {"tabla": "samples_0004_colombia_r10_piedemonte_meta_macarena_2024_01", "generation": 2},
                       {"tabla": "samples_0001_colombia_r10_piedemonte_meta_macarena_2022_02", "generation": 3},
                       {"tabla": "samples_0001_colombia_r08_amazonia_nororiental_guainia_2022_10", "generation": 4},
                       {"tabla": "otra_tabla_sin_formato", "generation": 5}]}
    assert m3.entrenamiento(meta) == ("r08: 2022-10\nr10: 2022-02, 2024-01\notras: otra_tabla_sin_formato")
    assert m3.entrenamiento({}) == ""
    assert "r10: 2022-02, 2024-01" in m3.propiedades(dict(meta, modelo="m", bioma="b", variables_version="v",
                                                          fecha="2026-12-14"), 10, "2026_03", 0.5)["entrenamiento"]


def test_manifiesto():
    man = m3.manifiesto(["a/t1.tif", "a/t2.tif"], "projects/p/assets/c", "r19_2026-12", "2026_12", {"region": 19})
    assert man["name"] == "projects/p/assets/c/r19_2026-12"
    assert man["tilesets"][0]["sources"] == [{"uris": ["gs://mapbiomas-fire/a/t1.tif"]},
                                             {"uris": ["gs://mapbiomas-fire/a/t2.tif"]}]
    assert [b["id"] for b in man["bands"]] == ["fire", "probability", "dayOfYear"]
    assert man["bands"][0]["pyramidingPolicy"] == "MODE" and man["bands"][0]["missingData"] == {"values": [255]}
    assert man["startTime"] == "2026-12-01T00:00:00Z" and man["endTime"] == "2027-01-01T00:00:00Z"


def test_geotiff_tile_en_la_grilla():
    import tifffile
    b = np.zeros((3, 512, 512), np.int16)
    b[0, 0, 0], b[2, 0, 0] = 1, 280
    tif = m3.geotiff_tile(b, 179, 282)
    with tifffile.TiffFile(io.BytesIO(tif)) as f:
        d = f.asarray()
    assert d.shape == (3, 512, 512) and d[0, 0, 0] == 1 and d[2, 0, 0] == 280
    rasterio = pytest.importorskip("rasterio")              # lo que verá GDAL, el lector del ingestor de GEE
    with rasterio.MemoryFile(tif) as mf, mf.open() as ds:
        assert ds.count == 3 and ds.crs.to_epsg() == 4326
        assert np.isclose(ds.transform.c, cog.TX + 282 * 512 * cog.S)
        assert np.isclose(ds.transform.f, cog.TY - 179 * 512 * cog.S)
        assert np.isclose(ds.transform.a, cog.S) and np.isclose(ds.transform.e, -cog.S)


def test_meses_completos():
    disp = set(va.claves("2026_10")) | set(va.claves("2026_09"))
    assert m3.meses_completos(disp)[:2] == ["2026_10", "2026_09"]
    disp.discard(("2026_01", "nir"))
    assert m3.meses_completos(disp) == []


def _extremos_falsos(mes, tr, tc):
    return {k: np.full((va.TILE, va.TILE), v, np.float32) for k, v in zip(va.EXTREMOS, (0.1, -0.2, 50.0))}


class _Modelo:
    """"Fuego" donde NBR_min < 0,8 (en los datos falsos vale 0,5/0,7 ≈ 0,71)."""
    def predict_proba(self, X):
        p = np.where(X[:, va.VARIABLES.index("NBR_min")] < 0.8, 0.9, 0.1)
        return np.column_stack([1 - p, p])


def _modelo_chico(umbral=0.6):
    X = np.random.default_rng(0).normal(size=(200, 13)).astype(np.float32)
    y = (X[:, 4] < 0).astype(int)
    r = {"modelo": rf.modelo(arboles=5, hilos=1).fit(X, y), "curva": None, "huella": "x", "meses": ["2024_01"],
         "px_fuego": int(y.sum()), "px_no_fuego": int(200 - y.sum()), "hiper": rf.HIPER_GEE}
    t = pd.DataFrame({"tabla": ["samples_0001_colombia_r19_x_2024_01"], "region": [19], "generation": [1]})
    return m2.guardar(r, t, [19], "Andes", umbral, completo=False, hoy="2026-12-10")


def test_modelos_y_cargar(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    m0.escribir(f"{m0.MODELOS}/rf_r01_multi.json", b'{"features": 8}')            # modelo de Luis: no se lista
    nombre = _modelo_chico()
    [meta] = m3.modelos()
    assert meta["modelo"] == nombre and len(m3.cargar_modelo(meta, hilos=1).estimators_) == 5
    with pytest.raises(RuntimeError, match="v1_otra"):
        m3.cargar_modelo({**meta, "variables_version": "v1_otra"}, hilos=1)


def test_clasificar_tile(cog_falso):
    dentro = np.zeros(512 * 512, bool)
    dentro[:1000] = True
    b = m3.clasificar_tile(_Modelo(), 0.85, "2025_10", 179, 282, dentro, _extremos_falsos, hilos=4)
    doy = int((np.datetime64("2025-10-10") - np.datetime64("2025-01-01")).astype(int)) + 1
    assert b.shape == (3, 512, 512)
    plano = b.reshape(3, -1)
    assert (plano[0, :1000] == 1).all() and (plano[0, 1000:] == 255).all()
    assert (plano[1, :1000] == 90).all() and (plano[2, :1000] == doy).all() and (plano[2, 1000:] == 0).all()


def test_clasificar_region_retoma(almacen, cog_falso, monkeypatch):
    llamadas, original = [], m3.clasificar_tile
    monkeypatch.setattr(m3, "clasificar_tile", lambda *a, **k: llamadas.append(a[3:5]) or original(*a, **k))
    meta = {"modelo": "rf_macro_Andes_20261210-v1"}
    geom = _caja_tile(179, 282, margen=100)
    r = m3.clasificar_region(_Modelo(), meta, 0.85, 19, geom, "2025_10", extremos=_extremos_falsos, hilos=4,
                             aviso=lambda *_: None, firma="1")
    assert llamadas == [(179, 282)] and len(r["objetos"]) == 1 and r["ha"] > 0
    r2 = m3.clasificar_region(_Modelo(), meta, 0.85, 19, geom, "2025_10", extremos=_extremos_falsos, hilos=4,
                              aviso=lambda *_: None, firma="1")
    assert llamadas == [(179, 282)] and r2["objetos"] == r["objetos"] and r2["ha"] == r["ha"]


def test_clasificar_region_procesa_tiles_a_la_vez(almacen, cog_falso, monkeypatch):
    # Cada tile espera ~18 s a GEE con el CPU quieto: en serie, r14 (2.201 tiles) iba a ~7 h. La barrera solo deja
    # pasar a dos tiles que están en vuelo al mismo tiempo; en serie se vence y lanza BrokenBarrierError.
    import threading
    barrera = threading.Barrier(2, timeout=10)

    def tile(*a, **k):
        barrera.wait()
        return np.zeros((3, 512, 512), np.int16)

    monkeypatch.setattr(m3, "clasificar_tile", tile)
    geom = _caja_tile(179, 282).union(_caja_tile(179, 283))
    r = m3.clasificar_region(_Modelo(), {"modelo": "rf_macro_Andes_20261210-v1"}, 0.85, 19, geom, "2025_10",
                             extremos=_extremos_falsos, hilos=4, aviso=lambda *_: None, firma="1")
    assert len(r["objetos"]) == 2 and r["ha"] == 0


class _EE:
    """Lo que usa subir() de ee.data, de mentira: la colección no existe y la ingesta termina bien."""
    class EEException(Exception):
        pass

    def __init__(self, imagen_existe=False):
        self.creados, self.ingestas, self.imagen_existe = [], [], imagen_existe
        outer = self

        class Data:
            def getAsset(self, aid):
                if aid.endswith("rf_macroregion_monthly") and not outer.creados:
                    raise _EE.EEException("not found")
                if not aid.endswith("rf_macroregion_monthly") and not outer.imagen_existe:
                    raise _EE.EEException("not found")
                return {"id": aid}

            def createAsset(self, cuerpo, aid):
                outer.creados.append(aid)

            def newTaskId(self):
                return ["t1"]

            def startIngestion(self, tid, man, allow_overwrite=False):
                outer.ingestas.append((man, allow_overwrite))
                return {"id": tid}

            def getTaskStatus(self, tid):
                return [{"state": "COMPLETED"}]

        self.data = Data()


def test_subir_crea_la_coleccion_y_no_pisa(almacen):
    meta = {"modelo": "rf_macro_Andes_20261210-v1", "bioma": "Andes", "variables_version": "v2_luis",
            "fecha": "2026-12-10T12:00:00+00:00"}
    ee = _EE()
    assert m3.subir(["a/t.tif"], meta, 0.9, 19, "2026_03", reemplazar=False, ee=ee, espera=0, aviso=lambda *_: None)
    man, pisa = ee.ingestas[0]
    assert ee.creados == [m0.RF_MENSUAL] and man["name"] == f"{m0.RF_MENSUAL}/r19_2026-03" and pisa is False
    ya = _EE(imagen_existe=True)
    ya.creados.append(m0.RF_MENSUAL)
    assert not m3.subir(["a/t.tif"], meta, 0.9, 19, "2026_03", reemplazar=False, ee=ya, espera=0, aviso=lambda *_: None)
    assert ya.ingestas == []


def test_formulario_de_clasificacion(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    monkeypatch.setattr(cog, "disponibles", lambda: set(va.claves("2026_10")))
    nombre = _modelo_chico(umbral=0.6)
    f = m3.formulario()
    assert f.modelo.value == nombre and f.mes.value == "2026_10" and f.umbral.value == 0.6
    f.regiones[19].value = True
    f.punto.value = "4.5, -74.1"
    c = m0.ESTADO["clasificacion"]
    assert c["regiones"] == [19] and c["punto"] == (4.5, -74.1) and c["umbral"] == 0.6 and c["reemplazar"] is False


def test_insumos_faltantes_lista_el_bucket_una_vez(monkeypatch):
    claves = va.claves("2026_10")
    llamadas = []
    monkeypatch.setattr(cog, "disponibles", lambda: llamadas.append(1) or set(claves) - {claves[7]})
    assert m3.insumos_faltantes("2026_10") == [claves[7]]
    assert len(llamadas) == 1


def test_clasificar_region_no_reusa_tiles_de_otra_version(almacen, cog_falso, monkeypatch):
    llamadas, original = [], m3.clasificar_tile
    monkeypatch.setattr(m3, "clasificar_tile", lambda *a, **k: llamadas.append(a[3:5]) or original(*a, **k))
    meta = {"modelo": "rf_macro_Andes_20261210-v1"}
    geom = _caja_tile(179, 282, margen=100)

    def corre(firma):
        return m3.clasificar_region(_Modelo(), meta, 0.85, 19, geom, "2025_10", extremos=_extremos_falsos, hilos=4,
                                    aviso=lambda *_: None, firma=firma)
    r1 = corre("1")
    r2 = corre("2")                                         # COG regenerados: tiles nuevos, otra carpeta
    assert len(llamadas) == 2 and r1["objetos"] != r2["objetos"] and "_g2/" in r2["objetos"][0]
    corre("2")
    assert len(llamadas) == 2                               # misma versión: retoma


def test_tile_de_y_tiles_region_en_el_borde_oeste_norte():
    assert m3.tile_de(cog.TX - cog.S, cog.TY + cog.S) == (-1, -1)
    S = cog.S
    cruza = box(cog.TX - 10 * S, cog.TY - 10 * S, cog.TX + 10 * S, cog.TY + 10 * S)
    assert m3.tiles_region(cruza) == [(0, 0)]


def test_formulario_con_punto_invalido_actualiza_el_resto(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    monkeypatch.setattr(cog, "disponibles", lambda: set(va.claves("2026_10")))
    _modelo_chico(umbral=0.6)
    f = m3.formulario()
    f.punto.value = "4.5, -74.1"
    f.punto.value = "4.5,"
    f.umbral.value = 0.7
    c = m0.ESTADO["clasificacion"]
    assert c["umbral"] == 0.7 and c["punto"] is None
    assert "lat, lon" in f.raiz.children[-1].value


def test_clasificar_y_subir_avisa_antes_si_gee_no_podra_leer(almacen, monkeypatch):
    m0.ESTADO["ingesta_ok"] = False
    meta = {"modelo": "m"}
    monkeypatch.setattr(m3, "_elegido", lambda: ({"regiones": [19], "mes": "2026_10"}, meta))
    monkeypatch.setattr(m3, "insumos_faltantes", lambda mes: pytest.fail("no debía llegar a revisar los COG"))
    with pytest.raises(RuntimeError, match="Storage Object Viewer"):
        m3.clasificar_y_subir()


def test_cargar_modelo_rechaza_otras_columnas_y_elegido_sin_json(almacen, monkeypatch):
    monkeypatch.setattr(m0, "usuario", lambda: "ana@ejemplo.org")
    nombre = _modelo_chico()
    [meta] = m3.modelos()
    with pytest.raises(RuntimeError, match="otro orden"):
        m3.cargar_modelo({**meta, "variables": list(reversed(va.VARIABLES))}, hilos=1)
    m0.ESTADO["clasificacion"] = {"modelo": "rf_macro_no_existe-v1"}
    with pytest.raises(RuntimeError, match="ya no está"):
        m3._elegido()


def test_mosaico_vista_falso_color_y_sin_dato_en_negro(cog_falso):
    rgb = m3.mosaico_vista("2026_10", 0, 0, lado=1)
    assert rgb.shape == (512, 512, 3) and rgb.min() >= 0 and rgb.max() <= 1

    class ConHueco(cog_falso):                       # el 0 de los mosaicos es "sin dato": va en negro
        def ventana(self, fila, col, alto, ancho):
            a = super().ventana(fila, col, alto, ancho).copy()
            a[:10] = 0
            return a
    cog.Cog = ConHueco
    rgb = m3.mosaico_vista("2026_10", 0, 0, lado=1)
    assert (rgb[:10] == 0).all()
