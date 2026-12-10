import re

from colab import M_0_parametros_autenticacion as m0


def test_regiones():
    reg = m0.regiones()
    assert len(reg) == 31 and reg[19] == ("Colombia_r19_Cordillera_Central", "Andes")
    assert {b for _, b in reg.values()} == {"Orinoquia", "Amazonia", "Pacifico", "Valles_Andinos", "Caribe", "Andes"}


def test_prevalencia_con_respaldo():
    p = m0.config("prevalencias")["Andes"]
    assert m0.prevalencia("Andes", "2099_03") == p["03"] and m0.prevalencia("Andes", "2024_03") == p["2024_03"]


def test_region_contra_bioma_y_versiones():
    r16 = next(f for f in m0.config("region_contra_bioma")["Andes"] if f["region"] == "r16")
    assert abs(r16["region_menos_bioma"] - 0.091) < 0.002            # +9,1 ± 4,1 (spec 2.2)
    assert set(m0.config("versiones")["excluidas"]) == {"0000", "0023", "0003", "0024", "0030"}


def test_invariantes_config():
    """Atrapa una regeneración rota: biomas renombrados, regiones perdidas o prevalencias en cero."""
    b, p, r = (m0.config(n) for n in ("biomas", "prevalencias", "region_contra_bioma"))
    assert set(b) == set(p) == set(r) and len(m0.regiones()) == sum(map(len, b.values())) == 31
    for d in p.values():
        assert min(d.values()) > 0
        assert all(f"{y}_{k:02d}" in d for y in range(2021, 2026) for k in range(1, 13))
        assert all(f"{k:02d}" in d for k in range(1, 13))
    assert all(str(int(f["region"][1:])) in b[bio] for bio, fs in r.items() for f in fs)


def test_escenas_excluidas():
    ids = m0.config("escenas_excluidas")["ids"]
    assert ids and all(re.fullmatch(r"\d{8}T\d{6}_\d{8}T\d{6}_T\d{2}[A-Z]{3}", i) for i in ids)


def test_recomendaciones():
    r = m0.config("recomendaciones")
    assert set(r) == set(m0.config("biomas"))
    assert all(0.05 <= v["umbral"] <= 0.95 for v in r.values()) and r["Andes"]["umbral"] == 0.93
