"""Arma colab/Monitor_Fuego_Macroregion.ipynb.
Uso: python herramientas/armar_notebook.py <url .git del repo> [subcarpeta donde vive este código dentro del repo]"""
import json
import sys
from pathlib import Path

def celdas(repo, sub=""):
    clon = "/content/" + repo.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    codigo = f"{clon}/{sub}" if sub else clon      # en el repo de Luis el código vive en una subcarpeta
    return [
        ("markdown", "# Monitor de Fuego Colombia — clasificadores por macroregión\n\n"
                     "Entrena un random forest con todo el fuego y todo el no fuego de las regiones que elijas (una o "
                     "varias de un mismo bioma), elige el umbral mirando la curva y guarda el modelo en `MODELS/`. Las "
                     "celdas finales clasifican un mes con un modelo guardado y lo suben a GEE para el visor 06.\n\n"
                     "Variables: las 13 de Luis (`v2_luis`). Si Colab se desconecta, vuelve a correr desde la primera "
                     "celda: lo hecho (muestras, bosques, tiles) queda en el bucket y se retoma."),
        ("code", "# 1. Código del repositorio (se actualiza en cada sesión), el scikit-learn con que se guardaron los\n"
                 "# modelos (con otra versión pueden no leerse bien) y dos librerías que Colab no trae.\n"
                 "# Si el repositorio cambió después de importar los módulos en esta sesión, o si scikit-learn ya estaba importado,\n"
                 "# reinicia el entorno (Entorno de ejecución → Reiniciar): Python no recarga lo ya importado.\n"
                 f"!git clone -q {repo} {clon} 2>/dev/null || git -C {clon} pull -q\n"
                 "!pip install -q scikit-learn==1.5.2 tifffile imagecodecs\n"
                 f"import sys\nsys.path.insert(0, '{codigo}')"),
        ("code", "# 2. Autenticación: GEE con tu cuenta; el bucket con la cuenta de servicio del equipo\n"
                 "from colab import M_0_parametros_autenticacion as m0\n"
                 "m0.autenticar()"),
        ("markdown", "## Entrenar\nLas muestras se dibujan y exportan con el toolkit del Monitor en GEE, como siempre."),
        ("code", "# 3. Muestras (1/2): la macroregión y las versiones de muestras\n"
                 "from colab import M_1_muestras as m1\n"
                 "_ = m1.formulario()"),
        ("code", "# 3. Muestras (2/2): extrae las tablas que falten en la biblioteca (los 3 mín./máx. se piden a GEE)\n"
                 "m1.preparar()"),
        ("code", "# 4. Hiperparámetros (por defecto, los de GEE)\n"
                 "from colab import M_2_entrenar as m2\n"
                 "_ = m2.formulario_hiperparametros()"),
        ("code", "# 5. Entrenar (zonas grandes: más de 1 h)\n"
                 "m2.entrenar_zona()"),
        ("code", "# 6. Umbral: mira la curva, elige y guarda el modelo\n"
                 "_ = m2.elegir_umbral()"),
        ("markdown", "## Clasificar un mes\nSe puede correr en otra sesión: corre las celdas 1 y 2 y sigue aquí."),
        ("code", "# 7. Modelo, mes, regiones y umbral\n"
                 "from colab import M_3_clasificar as m3\n"
                 "_ = m3.formulario()"),
        ("code", "# 8. (Opcional) Vista rápida de ~25 km alrededor del punto del formulario (~5 min)\n"
                 "m3.vista()"),
        ("code", "# 9. Clasificar las regiones y subirlas a GEE (horas por región; se retoma)\n"
                 "m3.clasificar_y_subir()"),
    ]


def armar(repo, sub=""):
    nb = {"cells": [], "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    for tipo, texto in celdas(repo, sub):
        c = {"cell_type": tipo, "metadata": {}, "source": texto.splitlines(keepends=True)}
        if tipo == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    return nb


if __name__ == "__main__":
    destino = Path(__file__).resolve().parents[1] / "colab" / "Monitor_Fuego_Macroregion.ipynb"
    destino.write_text(json.dumps(armar(*sys.argv[1:3]), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"listo: {destino}")
