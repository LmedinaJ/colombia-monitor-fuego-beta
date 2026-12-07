# Corrida automática de un mes (monitor de fuego de Colombia)

Parte del módulo descrito en el [README principal](../README.md). El flujo interactivo equivalente está en
`notebooks/FuegoMonitor_RF.ipynb` (secciones 5 a 8); las muestras y los mosaicos vienen de los scripts de `gee/`.

`monitor.py` toma un mes y unas regiones y, por cada escena: la baja si falta, la clasifica con un modelo ya
entrenado, la sube a GCS y crea su imagen en GEE. Todo se define en `monitor.toml`.

## Primera vez en Windows

1. Descomprime el zip y abre PowerShell en la carpeta.
2. Instala `uv` (una sola vez): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
3. Entra con tu cuenta de Google (una sola vez): `gcloud auth application-default login`
4. Solo para crear imágenes en GEE (una sola vez): `uv run python -c "import ee; ee.Authenticate()"`

`uv` baja solo las librerías la primera vez que corre.

## Probar

```
uv run python monitor.py --modelos
uv run python monitor.py --plan
uv run python monitor.py
uv run python monitor.py --gee crear
```

1. `--modelos` lista los modelos que hay en GCS.
2. `--plan` muestra por región cuántas escenas hay, cuántas ya están clasificadas y si el modelo existe. No hace nada.
3. Sin opciones corre lo que dice `monitor.toml`. Con `gee = "prueba"` no crea nada en GEE.
4. `--gee crear` crea las imágenes en la colección de GEE.

La configuración que viene es febrero 2025, región 1 y una sola escena.

## Opciones de la línea de comandos

Cambian lo que dice `monitor.toml` solo en esa corrida: `--mes 2026-11`, `--regiones 1 3` o `--regiones todas`,
`--max-escenas 5`, `--gee prueba|crear`, `--reemplazar` (clasifica otra vez lo que ya está en GCS), `--config otro.toml`.

## Qué hace con el modelo

- **modo = "unico":** un modelo para todas las regiones (`nombre`).
- **modo = "por_region":** uno por región, en `por_region = { 1 = "rf_r01_2025-02", ... }`.
- **entrenar_si_falta = true:** si el modelo no está en GCS, lo entrena con los CSV de la carpeta `muestras` y lo guarda.
  Con `false` se detiene y dice qué modelos hay.

## Dónde queda cada cosa

- Resultados: `gs://.../MONITOR_01/RF_DAILY/r01_2025-02/`, un GeoTIFF por escena.
- Imágenes de GEE: la colección de `gee_coleccion`, con el nombre `r01_18NWF_2025-02-01`.
- Informe de cada corrida: `trabajo/informes/corrida_<mes>_<fecha>.csv`, una fila por escena.

Si una escena falla, la corrida sigue con la siguiente y el informe dice el error. Al final el programa
termina con código 1 si hubo algún error.

## Cómo consigue las escenas

Las baja de la fuente (`fuente = "earth-search"` o `"planetary-computer"` en `[descarga]`), no de GCS: busca en el
catálogo las escenas del mes que tocan la región, baja las 13 bandas de cada una a `trabajo\descarga`, las clasifica
de disco, sube el resultado a GCS, crea la imagen de GEE y borra los archivos locales. Si el resultado de una escena
ya está en GCS no la baja. Con `guardar_en_gcs = true` también sube la escena al archivo de GCS, como `run.py`.
Los tiles salen de las escenas de `mes_referencia`, o se ponen a mano en `tiles`.

## Repetir una corrida

Se puede repetir: lo que ya está en GCS se salta (`reemplazar = true` lo clasifica otra vez) y las imágenes de
GEE que ya existen no se vuelven a crear.

## Si algo falla

- **"No hay credenciales de Google":** falta el paso 3.
- **Aviso "without a quota project" de Google:** no es un error. Para quitarlo, una sola vez:
  `gcloud auth application-default set-quota-project mapbiomas-fire-485203`
- **Aviso "Failed to hardlink files" de uv:** no es un error. Para quitarlo: `$env:UV_LINK_MODE="copy"` antes de `uv run`.
- **"No se pudo iniciar Earth Engine":** falta el paso 4, o `gee_proyecto` no es tuyo.
- **"No existe el modelo ...":** corre `--modelos` y copia el nombre en `monitor.toml`, o pon `entrenar_si_falta = true`.
