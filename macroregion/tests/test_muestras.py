import io
import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box, mapping

from colab import M_0_parametros_autenticacion as m0
from colab import M_1_muestras as m1
from colab.nucleo import cog
from colab.nucleo import variables as va


def _csv(tabla, filas):
    """Un CSV como los que exporta el toolkit: fire y la geometría en .geo (GeoJSON)."""
    d = pd.DataFrame({"system:index": [f"{k}_0" for k in range(len(filas))], "fire": [f for _, f in filas],
                      ".geo": [json.dumps(mapping(g)) for g, _ in filas]})
    m0.escribir(f"{m0.MUESTRAS}/{tabla}.csv", d.to_csv(index=False).encode())


def test_tablas_biblioteca_y_pendientes(almacen):
    for t in ["samples_0001_colombia_r19_cordillera_central_2024_03",
              "samples_0004_colombia_r19_cordillera_central_2024_03", "samples_000013_multi_2_regiones2020_2022_10",
              "samples_0002_multi_3_regiones_2025_01"]:
        m0.escribir(f"{m0.MUESTRAS}/{t}.csv", b"fire,.geo\n")
    t = m1.tablas()
    ok = t[t["region"].eq(19).fillna(False)]
    assert len(t) == 5 and set(ok["version"]) == {"0001", "0004"} and len(ok) == 2
    # la conjunta registrada en config/conjuntas.json sale una vez por región; la que no está, sin región
    conj = t[t["tabla"] == "samples_000013_multi_2_regiones2020_2022_10"]
    assert sorted(conj["region"]) == [10, 12] and set(conj["version"]) == {"000013"} and set(conj["mes"]) == {"2022_10"}
    assert t[t["region"].isna()]["tabla"].tolist() == ["samples_0002_multi_3_regiones_2025_01"]
    f = ok.iloc[0]
    m0.escribir(m1.objeto_pixeles(f["tabla"], 19, f["generation"]), b"x")       # ya extraída, CSV sin cambios
    assert m1.objeto_pixeles(f["tabla"], 19, f["generation"]) in m1.biblioteca()
    assert m1.pendientes(ok, m1.biblioteca())["tabla"].tolist() == [ok.iloc[1]["tabla"]]
    assert m1.de_la_zona(t, [19], ["0004"])["tabla"].tolist() == ["samples_0004_colombia_r19_cordillera_central_2024_03"]
    # unión de versiones
    assert len(m1.de_la_zona(t, [19], ["0001", "0004"])) == 2


def test_biblioteca_casos_borde(almacen):
    t0 = "samples_0001_colombia_r19_x_2024_03"
    m0.escribir(f"{m0.MUESTRAS}/{t0}.csv", b"fire,.geo\n")
    m0.escribir(f"{m0.MUESTRAS}/viejas/x.csv", b"fire,.geo\n")           # subcarpeta: no es una tabla
    t = m1.tablas()
    assert t["tabla"].tolist() == [t0]
    g = int(t.iloc[0]["generation"])
    # archivo ajeno con ".g" en el nombre: no rompe nada
    m0.escribir(f"{m0.PIXELES}/r19/datos.geo.parquet", b"x")
    assert len(m1.pendientes(t, m1.biblioteca())) == 1
    # el CSV cambió: el parquet es de una generation vieja
    m0.escribir(m1.objeto_pixeles(t0, 19, g - 1), b"x")
    assert len(m1.pendientes(t, m1.biblioteca())) == 1
    # parquet en otra carpeta rNN: sigue pendiente
    m0.escribir(m1.objeto_pixeles(t0, 20, g), b"x")
    assert len(m1.pendientes(t, m1.biblioteca())) == 1
    # el correcto: ya no
    m0.escribir(m1.objeto_pixeles(t0, 19, g), b"x")
    assert len(m1.pendientes(t, m1.biblioteca())) == 0


def test_tablas_vacio_conserva_tipos(almacen):
    t = m1.tablas()
    assert t.empty and str(t["generation"].dtype) == "int64"
    assert m1.pendientes(t, m1.biblioteca()).empty


def _esquina(tr, tc):
    T, S = va.TILE, cog.S
    return cog.TX + tc * T * S, cog.TY - tr * T * S


def _extremos_falsos(mes, tr, tc):
    return {k: np.full((va.TILE, va.TILE), v, np.float32) for k, v in zip(va.EXTREMOS, (0.1, -0.2, 50.0))}


def test_rasterizar_por_centro_de_pixel():
    S, T = cog.S, va.TILE
    x0, y0 = _esquina(179, 282)
    a = box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S)     # centros de columnas 10-19, filas 5-9
    b = box(x0 + 15 * S, y0 - 10 * S, x0 + 25 * S, y0 - 5 * S)     # se monta con `a` en las columnas 15-19
    ids, choque = m1.rasterizar([(a, 1), (b, 0)], 179, 282)
    ids, choque = ids.reshape(T, T), choque.reshape(T, T)
    assert (ids[5:10, 10:15] == 1).all() and (ids[5:10, 15:25] == 2).all()    # si se tapan, gana el último
    assert choque[5:10, 15:20].all() and choque.sum() == 25 and (ids > 0).sum() == 75


def test_tiles_de():
    S, T = cog.S, va.TILE
    x0, y0 = _esquina(179, 282)
    dentro = box(x0 + S, y0 - 2 * S, x0 + 2 * S, y0 - S)
    cruza = box(x0 + (T - 1) * S, y0 - (T + 1) * S, x0 + (T + 1) * S, y0 - (T - 1) * S)
    assert m1.tiles_de([(dentro, 1)]) == [(179, 282)]
    assert m1.tiles_de([(cruza, 0)]) == [(179, 282), (179, 283), (180, 282), (180, 283)]


def test_extraer_tabla(almacen, cog_falso):
    S, T = cog.S, va.TILE
    x0, y0 = _esquina(179, 282)
    tabla = "samples_0004_colombia_r14_x_2025_10"
    _csv(tabla, [(box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S), 0),     # 50 px de no fuego
                 (box(x0 + 30 * S, y0 - 3 * S, x0 + 32 * S, y0 - S), 1)])          # 4 px de fuego
    m0.escribir(m1.objeto_pixeles(tabla, 14, 3), b"version vieja")
    assert m1.extraer_tabla(tabla, 14, 7, hilos=4, extremos=_extremos_falsos) == 54
    d = pd.read_parquet(io.BytesIO(m0.leer(m1.objeto_pixeles(tabla, 14, 7))))
    assert list(d.columns) == ["pol", "fila", "col", "fire"] + va.VARIABLES
    assert d.groupby("pol")["fire"].first().to_dict() == {0: 0, 1: 1} and d["fila"].min() == 179 * T + 1
    assert np.isfinite(d[va.VARIABLES].to_numpy()).all() and (d["BAI_max"] == 50).all()
    assert m1.biblioteca() == {m1.objeto_pixeles(tabla, 14, 7)}             # la versión vieja se borró


def _regiones_muestras(cajas):
    """El geojson de las regiones de las muestras, con {región: caja}."""
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"region": float(r)},
                                                     "geometry": mapping(g)} for r, g in cajas.items()]}
    m0.escribir(m1.REGIONES_MUESTRAS, json.dumps(fc).encode())


def test_extraer_tabla_conjunta_reparte_por_region(almacen, cog_falso):
    S = cog.S
    x0, y0 = _esquina(179, 282)
    tabla = "samples_0001_multi_2_regiones_2022_02"               # en config/conjuntas.json: r10 y r12
    _regiones_muestras({10: box(x0, y0 - 100 * S, x0 + 100 * S, y0), 12: box(x0 + 100 * S, y0 - 100 * S, x0 + 200 * S, y0)})
    _csv(tabla, [(box(x0 + 110 * S, y0 - 10 * S, x0 + 120 * S, y0 - 5 * S), 0),     # r12: 50 px de no fuego
                 (box(x0 + 10 * S, y0 - 3 * S, x0 + 12 * S, y0 - S), 1),             # r10: 4 px de fuego
                 (box(x0 + 130 * S, y0 - 3 * S, x0 + 132 * S, y0 - S), 1)])          # r12: 4 px de fuego
    assert m1.extraer_tabla(tabla, 10, 5, hilos=4, extremos=_extremos_falsos) == 4
    assert m1.extraer_tabla(tabla, 12, 5, hilos=4, extremos=_extremos_falsos) == 54
    d10, d12 = (pd.read_parquet(io.BytesIO(m0.leer(m1.objeto_pixeles(tabla, r, 5)))) for r in (10, 12))
    # pol sigue siendo la posición en el CSV completo (no en la parte de la región): 1 en r10; 0 y 2 en r12
    assert set(d10["pol"]) == {1} and d12.groupby("pol")["fire"].first().to_dict() == {0: 0, 2: 1}


def test_extraer_tabla_cuenta_los_pixeles_sin_extremos(almacen, cog_falso, capsys):
    S, T = cog.S, va.TILE
    x0, y0 = _esquina(179, 282)
    tabla = "samples_0004_colombia_r14_x_2025_11"

    def extremos(mes, tr, tc):
        d = _extremos_falsos(mes, tr, tc)
        for v in d.values():
            v[:, :256] = np.nan                       # GEE sin escena en la mitad izquierda del tile
        return d

    _csv(tabla, [(box(x0 + 250 * S, y0 - 10 * S, x0 + 260 * S, y0 - 5 * S), 0)])    # columnas 250-259, filas 5-9
    n = m1.extraer_tabla(tabla, 14, 8, hilos=4, extremos=extremos)
    d = pd.read_parquet(io.BytesIO(m0.leer(m1.objeto_pixeles(tabla, 14, 8))))
    assert n == len(d) == 4 * 5                       # solo las columnas 256-259
    assert ((d["col"] - 282 * T) >= 256).all() and (d["BAI_max"] == 50).all()
    assert "sin alguna variable del mes" in capsys.readouterr().out


def test_formulario_arma_la_macroregion(almacen):
    for t in ["samples_0001_colombia_r19_cordillera_central_2024_03",
              "samples_0004_colombia_r19_cordillera_central_2024_03", "samples_0023_colombia_r21_paramos_2025_10",
              "samples_0001_colombia_r10_x_2024_01"]:
        m0.escribir(f"{m0.MUESTRAS}/{t}.csv", b"fire,.geo\n")
    f = m1.formulario()
    assert set(f.regiones) == {10, 19, 21}
    f.regiones[19].value = True
    assert m0.ESTADO["zona"] == {"bioma": "Andes", "regiones": [19]} and len(m0.ESTADO["seleccion"]) == 2
    assert "umbral 0.93" in f.info.value                    # la referencia del estudio para los Andes
    f.regiones[21].value = True                             # r21 también es Andes; su 0023 viene desmarcada
    assert len(m0.ESTADO["seleccion"]) == 2 and f.versiones["0023"].value is False
    f.regiones[10].value = True                             # r10 es Orinoquía: un modelo es de un solo bioma
    assert "seleccion" not in m0.ESTADO and "zona" not in m0.ESTADO


def test_preparar_extrae_solo_lo_que_falta(almacen, cog_falso, capsys, monkeypatch):
    S = cog.S
    x0, y0 = _esquina(179, 282)
    tabla = "samples_0004_colombia_r14_x_2025_10"
    _csv(tabla, [(box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S), 0)])
    m0.ESTADO["seleccion"] = m1.de_la_zona(m1.tablas(), [14], ["0004"])
    monkeypatch.setattr(cog, "disponibles", lambda: set(va.claves("2025_10")))
    m1.preparar(hilos=4, extremos=_extremos_falsos)
    assert "1 por extraer" in capsys.readouterr().out and len(m0.ESTADO["tablas"]) == 1
    m1.preparar(hilos=4, extremos=_extremos_falsos)
    assert "0 por extraer" in capsys.readouterr().out


def test_cambiar_la_seleccion_olvida_las_tablas_viejas(almacen):
    for t in ["samples_0001_colombia_r19_cordillera_central_2024_03",
              "samples_0004_colombia_r19_cordillera_central_2024_03", "samples_0023_colombia_r21_paramos_2025_10",
              "samples_0001_colombia_r10_x_2024_01"]:
        m0.escribir(f"{m0.MUESTRAS}/{t}.csv", b"fire,.geo\n")
    m0.ESTADO["tablas"] = "vieja"
    f = m1.formulario()
    f.regiones[19].value = True
    assert "tablas" not in m0.ESTADO


def test_preparar_distingue_sin_formulario_de_sin_tablas(almacen):
    with pytest.raises(RuntimeError, match="Primero elige"):
        m1.preparar()
    m0.ESTADO["seleccion"] = m1.de_la_zona(m1.tablas(), [14], ["0004"])          # no hay ninguna tabla escrita
    with pytest.raises(RuntimeError, match="no tiene tablas"):
        m1.preparar()


def test_cambiar_la_seleccion_invalida_el_modelo_entrenado(almacen):
    m0.escribir(f"{m0.MUESTRAS}/samples_0001_colombia_r19_cordillera_central_2024_03.csv", b"fire,.geo\n")
    f = m1.formulario()
    m0.ESTADO.update(entrenado="viejo", umbral=0.5)
    f.regiones[19].value = True
    assert "entrenado" not in m0.ESTADO and "umbral" not in m0.ESTADO


def test_preparar_revisa_los_insumos_antes_de_extraer(almacen, cog_falso, monkeypatch, capsys):
    S = cog.S
    x0, y0 = _esquina(179, 282)
    tabla = "samples_0004_colombia_r14_x_2025_10"
    _csv(tabla, [(box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S), 0)])
    m0.ESTADO["seleccion"] = m1.de_la_zona(m1.tablas(), [14], ["0004"])
    monkeypatch.setattr(cog, "disponibles", lambda: set(va.claves("2025_10")) - {("2025_03", "nir")})
    with pytest.raises(RuntimeError, match="faltan mosaicos"):
        m1.preparar(hilos=4, extremos=_extremos_falsos)
    assert tabla in capsys.readouterr().out and m1.biblioteca() == set()
    with pytest.raises(RuntimeError, match="Faltan mosaicos"):       # y la defensa de extraer_tabla
        m1.extraer_tabla(tabla, 14, 1, hilos=4, extremos=_extremos_falsos,
                         disp=set(va.claves("2025_10")) - {("2025_03", "nir")})


def test_preparar_salta_la_tabla_cuyo_cog_cambia_durante_la_lectura(almacen, cog_falso, monkeypatch, capsys):
    # Desde el 3-dic alguien resube los mosaicos mes por mes (~10 h cada uno). Un COG reciente no frena nada; solo si
    # uno cambia MIENTRAS se lee (la lectura fija la generación y da 404) se salta esa tabla y se retoma al volver a
    # correr. Las demás no esperan.
    S = cog.S
    x0, y0 = _esquina(179, 282)
    cambia, libre = "samples_0004_colombia_r14_x_2025_10", "samples_0004_colombia_r14_x_2025_06"
    for t in (cambia, libre):
        _csv(t, [(box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S), 0)])
    m0.ESTADO["seleccion"] = m1.de_la_zona(m1.tablas(), [14], ["0004"])
    monkeypatch.setattr(cog, "disponibles", lambda: set(va.claves("2025_10")) | set(va.claves("2025_06")))
    monkeypatch.setattr(cog, "recientes", lambda *a, **k: ["todo recién subido"])     # ya no frena la extracción

    class CambiaEn2025_09(cog_falso):
        def ventana(self, *a):
            if (self.mes, self.banda) == ("2025_09", "nir"):
                raise cog.Cambio("nir_2025_09.tif cambió en el bucket durante la lectura")
            return super().ventana(*a)
    monkeypatch.setattr(cog, "Cog", CambiaEn2025_09)
    with pytest.raises(RuntimeError, match="1 tablas saltadas"):
        m1.preparar(hilos=4, extremos=_extremos_falsos)
    assert cambia in capsys.readouterr().out and "tablas" not in m0.ESTADO
    assert [t for t in (cambia, libre) if t in str(m1.biblioteca())] == [libre]
    monkeypatch.setattr(cog, "Cog", cog_falso)
    m1.preparar(hilos=4, extremos=_extremos_falsos)
    assert "1 por extraer" in capsys.readouterr().out and len(m0.ESTADO["tablas"]) == 2


def test_extraer_tabla_avisa_el_avance(almacen, cog_falso, capsys):
    S = cog.S
    x0, y0 = _esquina(179, 282)
    tabla = "samples_0004_colombia_r14_x_2025_12"
    _csv(tabla, [(box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S), 0)])
    m1.extraer_tabla(tabla, 14, 1, hilos=4, extremos=_extremos_falsos)
    assert "1/1 tiles" in capsys.readouterr().out


def test_extraer_tabla_con_tiles_en_paralelo_no_mezcla_datos(almacen, cog_falso):
    # Varios tiles en vuelo a la vez (uno por pedido a GEE) y terminando en desorden: cada fila tiene que quedarse con
    # los extremos de SU tile, y el parquet en el orden de los tiles, como en serie.
    import threading
    import time
    S, T = cog.S, va.TILE
    tabla = "samples_0001_colombia_r14_x_2025_10"
    cols = (282, 283, 284)
    pols = []
    for tc in cols:
        x0, y0 = _esquina(179, tc)
        pols.append((box(x0 + 10 * S, y0 - 10 * S, x0 + 20 * S, y0 - 5 * S), 1))
    _csv(tabla, pols)
    en_vuelo, maximo, candado = [0], [0], threading.Lock()

    def extremos(mes, tr, tc):
        with candado:
            en_vuelo[0] += 1
            maximo[0] = max(maximo[0], en_vuelo[0])
        time.sleep(0.05 * (cols[-1] - tc + 1))      # el primer tile es el más lento
        with candado:
            en_vuelo[0] -= 1
        return {k: np.full((T, T), v, np.float32) for k, v in zip(va.EXTREMOS, (0.1, -0.2, float(tc)))}

    assert m1.extraer_tabla(tabla, 14, 1, hilos=4, extremos=extremos) == 150
    d = pd.read_parquet(io.BytesIO(m0.leer(m1.objeto_pixeles(tabla, 14, 1))))
    assert (d["BAI_max"] == d["col"] // T).all()            # ningún tile tomó los extremos de otro
    assert (d["col"] // T).is_monotonic_increasing and maximo[0] > 1
