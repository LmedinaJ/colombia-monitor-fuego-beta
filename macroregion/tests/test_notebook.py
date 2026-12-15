import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "herramientas"))
import armar_notebook  # noqa: E402


def test_cuaderno():
    nb = armar_notebook.armar("https://github.com/x/monitor-fuego-colombia.git")
    json.dumps(nb)
    codigo = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "https://github.com/x/monitor-fuego-colombia.git" in codigo
    for llamada in ["m0.autenticar()", "m1.formulario()", "m1.preparar()", "m2.formulario_hiperparametros()",
                    "m2.entrenar_zona()", "m2.elegir_umbral()", "m3.formulario()", "m3.vista()",
                    "m3.clasificar_y_subir()"]:
        assert llamada in codigo, llamada


def test_cuaderno_con_el_codigo_en_una_subcarpeta():
    nb = armar_notebook.armar("https://github.com/x/colombia-monitor-fuego-beta.git", "macroregion")
    codigo = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "git clone -q https://github.com/x/colombia-monitor-fuego-beta.git /content/colombia-monitor-fuego-beta " in codigo
    assert "sys.path.insert(0, '/content/colombia-monitor-fuego-beta/macroregion')" in codigo


def test_cuaderno_instala_el_scikit_learn_de_los_modelos():
    # Los modelos de MODELS/ se guardaron con la versión de pc/requirements.txt: el Colab tiene que leerlos con la misma.
    req = (Path(__file__).resolve().parents[1] / "pc" / "requirements.txt").read_text(encoding="utf-8")
    [fija] = [linea.strip() for linea in req.splitlines() if linea.startswith("scikit-learn==")]
    nb = armar_notebook.armar("https://github.com/x/colombia-monitor-fuego-beta.git", "macroregion")
    codigo = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert f"!pip install -q {fija} tifffile imagecodecs" in codigo
