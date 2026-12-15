# Monitor de Fuego Colombia — cuaderno por macroregión

Cuaderno de Colab (`colab/Monitor_Fuego_Macroregion.ipynb`, se arma con `herramientas/armar_notebook.py`) para entrenar
y aplicar un clasificador de fuego por macroregión (regiones de un mismo bioma) con las 13 variables de Luis (`v2_luis`).

- **Muestras → biblioteca `v2_luis`**: toma las tablas del toolkit (`LIBRARY_SAMPLES`), extrae los píxeles de sus
  polígonos con las 13 variables y los guarda en `TRAINING_PIXELS/v2_luis` (se retoma si Colab se corta).
- **Hiperparámetros**: los de GEE por defecto, ajustables en un formulario.
- **Entrenar y elegir umbral**: un bosque por grupo de meses (validación en meses que el bosque no vio), curva de
  F1 / fuego perdido y control del umbral.
- **Guardar** el modelo y su json (variables, tablas, umbral, curva) en `MODELS/`.
- **Clasificar un mes** con un modelo guardado, por tiles, y subirlo a `RF_MONTHLY/rf_macroregion_monthly` en GEE.
- **Ver el resultado** en el Code Editor con `gee/visor_macroregion.js`: eliges mes y región (o todas las del mes) y
  carga el mosaico en color verdadero con el fuego en rojo encima, más el falso color, el mes anterior, el fuego por
  día de observación, la probabilidad y los focos VIIRS; hectáreas por región, comparación con VIIRS y clic en un píxel.

## Uso

Abrir en Colab:
https://colab.research.google.com/github/LmedinaJ/colombia-monitor-fuego-beta/blob/main/macroregion/colab/Monitor_Fuego_Macroregion.ipynb

La primera celda clona la rama principal del repositorio y usa el código de esta carpeta (`macroregion/`). Para
rehacer el cuaderno: `python herramientas/armar_notebook.py https://github.com/LmedinaJ/colombia-monitor-fuego-beta.git macroregion`.

## En el PC

Los mismos pasos como dos comandos, `pc/entrenar.py` y `pc/clasificar.py`, con el mismo código del cuaderno: usan
todos los núcleos del equipo y no se cortan a las 12 h. Instalación y uso en [pc/README.md](pc/README.md).

## Estructura

- `colab/M_0_parametros_autenticacion.py`: rutas, autenticación, acceso al bucket y registro.
- `colab/M_1_muestras.py`: tablas, biblioteca de píxeles y extracción.
- `colab/M_2_entrenar.py`: hiperparámetros, entrenamiento, umbral y guardado.
- `colab/M_3_clasificar.py`: clasificación por tiles y subida a GEE.
- `colab/nucleo/`: variables (`variables.py`), COG del bucket (`cog.py`), mín./máx. de GEE (`minmax_gee.py`), random forest (`rf.py`).
- `colab/config/`: JSON con biomas, recomendaciones y prevalencias por bioma, versiones y escenas excluidas.
- `gee/visor_macroregion.js`: visor de `rf_macroregion_monthly` para el Code Editor.
- `herramientas/`: `armar_notebook.py` y `separar_conjuntas.py`, que separa una tabla `multi_N_regiones` del toolkit en una tabla por región (asset y CSV), porque el cuaderno solo usa tablas de una región.
- `pc/`: entrenar y clasificar en el PC (comandos, versiones fijas de las librerías y guía de instalación).
- `tests/`: pruebas.

Pruebas sin red: `python -m pytest -q`
