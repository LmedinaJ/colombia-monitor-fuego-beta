import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")                     # gráficos sin pantalla
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def almacen(tmp_path, monkeypatch):
    """El bucket reemplazado por una carpeta temporal: las pruebas no tocan la red."""
    from colab import M_0_parametros_autenticacion as m0
    m0.usar_carpeta_local(tmp_path)
    m0.ESTADO.clear()
    yield tmp_path
    m0.usar_carpeta_local(None)
    m0.ESTADO.clear()


class CogFalso:
    """COG de mentira: cada banda con un valor fijo en todo el mes; dayOfYear = el día 10 del mes."""
    VALORES = {"green": 10, "red": 20, "nir": 60, "swir1": 30, "swir2": 10}

    def __init__(self, mes, banda):
        self.mes, self.banda = mes, banda

    def ventana(self, fila, col, alto, ancho):
        if self.banda == "dayOfYear":
            a = self.mes[:4]
            doy = int((np.datetime64(f"{a}-{self.mes[5:]}-10") - np.datetime64(f"{a}-01-01")).astype(int)) + 1
            return np.full((alto, ancho), doy, np.int16)
        return np.full((alto, ancho), self.VALORES[self.banda], np.uint8)


@pytest.fixture
def cog_falso(monkeypatch):
    """Los COG del bucket reemplazados por CogFalso, y el bucket "quieto" (sin COG recién subidos)."""
    from colab.nucleo import cog
    monkeypatch.setattr(cog, "Cog", CogFalso)
    monkeypatch.setattr(cog, "recientes", lambda claves, horas=2: [])
    return CogFalso


@pytest.fixture(autouse=True)
def sin_bucket(monkeypatch):
    """Ninguna prueba toca el bucket de verdad: si alguna olvida `almacen`, falla en vez de escribir en el bucket."""
    from colab import M_0_parametros_autenticacion as m0
    from colab.nucleo import cog
    # El registro de la sesión queda aislado y el usuario fijo: ninguna prueba llama a gcloud ni arrastra registro.
    monkeypatch.setattr(m0, "_registro", {"entradas": []})
    monkeypatch.setattr(m0, "_quien", "prueba@local")

    def prohibido():
        raise RuntimeError("una prueba intentó usar el bucket real: usa el fixture `almacen` (archivos) o `cog_falso` (COG)")
    monkeypatch.setattr(cog, "cliente", prohibido)
