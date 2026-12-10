import numpy as np

from colab.nucleo import variables as va

EXT = {"NBR2_min": np.array([[0.1, 0.2]]), "AWEInsh_min": np.array([[-0.3, -0.4]]), "BAI_max": np.array([[50.0, 60.0]])}


def _leido(mes, especiales=(), sin_dato=()):
    """Todos los meses el día 10, con las bandas de base. `especiales`: {(mes, banda): valor del píxel 1}; `sin_dato`:
    meses en que el píxel 1 no tiene observación. El píxel 0 no tiene observación en el mes que se clasifica."""
    base = {"green": 10, "red": 20, "nir": 60, "swir1": 30, "swir2": 10}
    especiales, leido = dict(especiales), {}
    for m, bs in va.lecturas(mes).items():
        doy = int((np.datetime64(f"{m[:4]}-{m[5:]}-10") - np.datetime64(f"{m[:4]}-01-01")).astype(int)) + 1
        for b in bs:
            if b == "dayOfYear":
                leido[(m, b)] = np.array([[0 if m == mes else doy, 0 if m in sin_dato else doy]], np.int16)
            else:
                leido[(m, b)] = np.array([[base[b], especiales.get((m, b), base[b])]], np.uint8)
    return leido


def test_lecturas_del_mes():
    lec = va.lecturas("2026_10")
    # el mes, los 12 de la ventana (oct-2025 a sep-2026) y el año 2025 completo: 2025_01..2026_10
    assert list(lec) == [f"2025_{m:02d}" for m in range(1, 13)] + [f"2026_{m:02d}" for m in range(1, 11)]
    assert lec["2026_10"] == va.DEL_MES and lec["2025_10"] == va.VENT and lec["2025_09"] == va.ANT
    assert len(va.claves("2026_10")) == 93 and len(va.claves("2026_01")) == 66 and len(va.claves("2026_12")) == 99
    assert va.ventana("2026_01")[0] == "2025_01" and va.ventana("2026_01")[-1] == "2025_12"
    assert va.mes_mas("2026_01", -1) == "2025_12" and va.mes_mas("2025_12", 1) == "2026_01"


def test_ventanas_de_calendario():
    """Mes 2026_10. swir2 20 en 2026_08 y 2026_09 (NBR 0,5): la ventana de 3 meses (jul-sep) los toma enteros, aunque
    el 10-sep esté a 30 días del 10-oct (la regla por fecha del fuego lo dejaba fuera). swir2 40 en 2025_03: NBR 0,2, el
    mínimo del año anterior; 2025_03 no está en la ventana de 12 meses."""
    nbr = 0.5 / 0.7
    v = va.variables_bloque(_leido("2026_10", {("2026_08", "swir2"): 20, ("2026_09", "swir2"): 20,
                                                ("2025_03", "swir2"): 40}), "2026_10", EXT)
    assert set(v) == set(va.VARIABLES) and all(x.shape == (1, 2) for x in v.values())
    assert all(np.isnan(x[0, 0]) for x in v.values())                 # sin observación en el mes: todo NaN
    assert np.isclose(v["NBR_3m_pre"][0, 1], 0.5) and np.isclose(v["NBR_12m_pre"][0, 1], nbr)
    assert np.isclose(v["NBR_min_anterior"][0, 1], 0.2) and np.isclose(v["NDVI_12m_pre"][0, 1], 0.4 / 0.8)
    assert np.isclose(v["MIRBI_12m_pre"][0, 1], 10 * 0.1 - 9.8 * 0.3 + 2)
    assert np.isclose(v["MIRBI_3m_pre"][0, 1], 10 * 0.2 - 9.8 * 0.3 + 2)
    assert v["nir_qualityNBR"][0, 1] == 60 and v["green_qualityNBR"][0, 1] == 10
    assert np.isclose(v["NDMI_qualityNBR"][0, 1], 0.3 / 0.9) and np.isclose(v["NBR_min"][0, 1], nbr)
    assert v["NBR2_min"][0, 1] == 0.2 and v["BAI_max"][0, 1] == 60.0


def test_mes_sin_dato_no_cuenta_y_ventana_vacia_es_nan():
    v = va.variables_bloque(_leido("2026_10", {("2026_08", "swir2"): 20, ("2026_09", "swir2"): 20},
                                   sin_dato=("2026_07",)), "2026_10", EXT)
    assert np.isclose(v["NBR_3m_pre"][0, 1], 0.5)                       # julio sin dato: ago y sep
    v = va.variables_bloque(_leido("2026_10", sin_dato=tuple(va.ventana("2026_10"))), "2026_10", EXT)
    assert np.isnan(v["NBR_12m_pre"][0, 1]) and np.isnan(v["NBR_3m_pre"][0, 1])
    assert np.isfinite(v["NBR_min"][0, 1]) and np.isfinite(v["NBR_min_anterior"][0, 1])   # ene-sep 2025 sí


def test_matriz_utiles_y_orden():
    leido = _leido("2026_10")
    x = va.matriz(leido, "2026_10", EXT)
    assert x.shape == (2, 13) and x.dtype == np.float32 and np.isnan(x[0]).all() and np.isfinite(x[1]).all()
    assert np.array_equal(va.matriz(leido, "2026_10", EXT, filas=[1]), x[[1]], equal_nan=True)
    # el orden literal de VARIABLES en gee/04_train_rf_regions.js de Luis
    assert va.VARIABLES == ["nir_qualityNBR", "NBR_min_anterior", "NDMI_qualityNBR", "green_qualityNBR", "NBR_min",
                            "NBR2_min", "AWEInsh_min", "BAI_max", "NDVI_12m_pre", "NBR_12m_pre", "MIRBI_12m_pre",
                            "MIRBI_3m_pre", "NBR_3m_pre"]
    assert va.VERSION == "v2_luis"
    y = np.ones((3, 13), np.float32)
    y[1, va.VARIABLES.index("NBR_3m_pre")] = np.nan          # ventana vacía: sirve
    y[2, va.VARIABLES.index("BAI_max")] = np.nan             # extremo del mes vacío: no sirve
    assert va.utiles(y).tolist() == [True, True, False]


def test_ventana_de_12_meses_exacta():
    """swir2 distinto y creciente mes a mes (NBR decreciente) de 2025_08 a 2026_09: si la ventana de 12 meses se
    corriera un mes (m−13 … m−2 o m−11 … m), su mediana cambiaría."""
    meses = [va.mes_mas("2026_10", -k) for k in range(14, 0, -1)]     # 2025_08 … 2026_09
    sw = {m: 5 + i for i, m in enumerate(meses)}                      # 2025_10 (m−12) = 7 … 2026_09 (m−1) = 18
    v = va.variables_bloque(_leido("2026_10", {(m, "swir2"): s for m, s in sw.items()}), "2026_10", EXT)

    def nbr(s):
        return (60 - s) / (60 + s)

    assert np.isclose(v["NBR_12m_pre"][0, 1], (nbr(12) + nbr(13)) / 2)    # swir2 7 … 18
    assert np.isclose(v["NBR_3m_pre"][0, 1], nbr(17))                      # swir2 16, 17, 18


def test_nbr_min_anterior_dentro_de_la_ventana_y_enero():
    # nov-2025 es del año anterior a oct-2026 y también de su ventana de 12 meses (se lee con las bandas de VENT)
    v = va.variables_bloque(_leido("2026_10", {("2025_11", "swir2"): 40}), "2026_10", EXT)
    assert np.isclose(v["NBR_min_anterior"][0, 1], 0.2)
    # enero: la ventana de 12 meses es el año anterior completo
    v = va.variables_bloque(_leido("2026_01", {("2025_06", "swir2"): 40}), "2026_01", EXT)
    assert np.isclose(v["NBR_min_anterior"][0, 1], 0.2)
    assert np.isclose(v["NBR_12m_pre"][0, 1], 0.5 / 0.7) and np.isclose(v["NBR_3m_pre"][0, 1], 0.5 / 0.7)


def test_filas_tile_filtra_por_mascara_observacion_y_extremos():
    leido = {k: np.tile(v, (1, 2)) for k, v in _leido("2026_10", sin_dato=()).items()}   # bloque de 1 x 4
    leido[("2026_10", "dayOfYear")] = np.array([[100, 100, 0, 100]], np.int16)           # el píxel 2 sin observación
    ext = {k: np.array([[0.1, np.nan, 0.1, 0.1]]) for k in va.EXTREMOS}                  # el píxel 1 sin extremos
    mascara = np.array([True, True, True, False])
    k, x, sin = va.filas_tile(leido, "2026_10", mascara, lambda *a: ext, 0, 0)
    assert k.tolist() == [0] and sin == 1
    assert np.array_equal(x, va.matriz(leido, "2026_10", ext, filas=[0]))

    def prohibido(*a):
        raise AssertionError("no debía pedir extremos")
    k, x, sin = va.filas_tile(leido, "2026_10", np.zeros(4, bool), prohibido, 0, 0)
    assert len(k) == 0 and x.shape == (0, 13) and sin == 0
