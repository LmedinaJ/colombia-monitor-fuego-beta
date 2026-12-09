# Monitor de fuego de Colombia (MapBiomas Fuego)

Detecta fuego en imágenes diarias Sentinel-2 L2A de Colombia. Las escenas se guardan en GCS, se clasifican con un Random
Forest entrenado con muestras de GEE y los resultados se publican como imágenes de GEE. Se usa desde el notebook de
Colab o con `monitor.py` (un mes por corrida).

Textos y comentarios en español; funciones y claves de configuración en inglés.

## Flujo

```
GEE   gee/01_export_monthly_mosaics.js  → mosaicos mensuales (assets y GCS)
GEE   gee/02_export_context_windows.js → ventanas de 12 y 3 meses y año anterior de un mes (assets y GCS)
GEE   gee/03_samples_fromMosaic.js      → muestras con las variables (assets y CSV en Drive)
Colab scripts/run.py                    → escenas diarias L2A en GCS (SINGLE_MOSAICS)
Colab panel de entrenamiento            → modelo RF (.joblib + .json) en GCS (MODELS)
Colab classify_scenes / monitor.py      → un GeoTIFF por escena en GCS (RF_DAILY)
Colab ingest_to_gee / monitor.py        → una imagen de GEE por escena (colección rf_monitor_fuego)
```

## 1. Notebook `notebooks/FuegoMonitor_RF.ipynb`

### Cómo correrlo

1. Una sola vez, para que Colab pueda leer el repo (es privado): en GitHub crea un token fine-grained con permiso **Contents: read** sobre este repo. En Colab, panel **Secretos** (llave), crea `GITHUB_TOKEN` con ese token y activa "Acceso desde el cuaderno".
2. Abre `notebooks/FuegoMonitor_RF.ipynb` en Colab (desde GitHub: Archivo → Abrir cuaderno → GitHub, o súbelo).
3. Sección 1: la celda clona el repo en `/content/s2_gcs_pipeline` (la siguiente vez hace `pull`). Si el repo cambió y ya habías importado el código, reinicia el entorno.
4. Sección 3: autoriza Drive y Google Cloud cuando lo pida. Hace falta acceso de lectura a `gs://mapbiomas-fire` y, para guardar modelos y resultados, de escritura.
5. Necesitas en Drive `FuegoMonitor/samples_gee_deltas/` con los `samples_minnbr_*.csv` que exporta `gee/03_samples_fromMosaic.js` (los datos no están en el repo).
6. Corre las secciones en orden. La 2 (descarga) y la 8 (GEE) son opcionales y vienen apagadas (`# %run ...`, `DRY_RUN = True`). Para crear imágenes en GEE hace falta autenticar Earth Engine y permiso de escritura en el proyecto `mapbiomas-colombia`.

El ZIP (`uv run python package.py`) ya no es necesario para el notebook; sirve solo para llevar el código a un equipo sin acceso a GitHub.

| Sección | Qué hace |
|---|---|
| 1. Preparación | clona (o actualiza) el repo de GitHub en `/content/s2_gcs_pipeline` |
| 2. Mosaicos, auditoría y descarga | tabla de mosaicos mensuales que hay en GCS (`mosaic_catalogue`); auditoría (`scripts/audit.py`); descarga de escenas del catálogo a GCS (`scripts/run.py`) |
| 3. Configuración | rutas, proyecto, cliente de GCS, montaje de Drive |
| 4. Muestras | de dónde salen los CSV de muestras |
| 5. Modelo | `TrainingPanel`: cargar un modelo guardado o entrenar uno nuevo; se eligen los CSV, las **bandas/variables** y los parámetros del RF |
| 6. Región y mes | `TargetPicker`: elige región, año y mes; revisa escenas en GCS; opcionalmente descarga las que faltan; mosaico rápido de vista previa |
| 7. Clasificar | `classify_scenes`: un GeoTIFF por escena (bandas `fire` 0/1/255 y `probability` 0–100) en GCS; mapa del fuego (`fire_map`) |
| 8. Imágenes de GEE | `ingest_to_gee`: una imagen por GeoTIFF en una sola colección (`DRY_RUN = True` por defecto) |
| 9. Ver y borrar | `s2gcs/cleanup.py`: lista los modelos, las clasificaciones por carpeta y las imágenes de GEE; borra los que se elijan (modo de prueba por defecto, se confirma con `BORRAR`) |

`notebooks/FuegoMonitor_RF_comparacion.ipynb` compara los valores de las muestras (GEE) con los de las escenas diarias.

## 2. Scripts de GEE (`gee/`)

| Script | Qué hace |
|---|---|
| `01_export_monthly_mosaics.js` | Exporta mosaicos mensuales con la misma lógica de M1 (`S2_SR_HARMONIZED` + Cloud Score+ ≥ 0,40, `qualityMosaic('nbr')`, lista de escenas excluidas). Panel con años, meses, bandas y destino (asset de GEE y/o GCS `CHUNKS`). Bandas: `blue green red nir swir1 swir2 dayOfYear` (byte ×0,01) más `NBR2_min`, `AWEInsh_min`, `BAI_max` (int16 con escala; mínimo/máximo entre todas las escenas del mes, que el mosaico no guarda). Tareas `MONITOR_ASSET_*` / `MONITOR_GCS_*`. |
| `02_export_context_windows.js` | Para el mes que se elija calcula, con los mosaicos mensuales ya exportados, las ventanas de contexto: `NDVI_12m_pre`, `NBR_12m_pre`, `MIRBI_12m_pre` (mediana de los 12 meses anteriores), `MIRBI_3m_pre`, `NBR_3m_pre` (mediana de los 3 últimos) y `NBR_min_anterior`, `NDVI_mediana_anterior` (año calendario anterior). Exporta una imagen por variable y mes en int16 con factor de escala, a assets (`MONTHLY/MINNBR_WINDOWS/<variable>`) y a GCS (`MONTHLY/MINNBR_WINDOWS/<AAAA_MM>/CHUNKS`). Así la clasificación lee siete bandas ya hechas en vez de recalcularlas con 24 mosaicos. |
| `03_samples_fromMosaic.js` | Visor y exportador de muestras. Elige una tabla de muestras (`LIBRARY_SAMPLES`, p. ej. `r03_..._2025_04`), arma el mosaico del mes y exporta un CSV a Drive (`FuegoMonitor`) con los valores de las bandas por píxel. `BAND_SET`: `v3` (actual: bandas del mosaico mensual + ventanas `*_12m_pre` y `*_3m_pre` como mediana de los 12/3 mosaicos mensuales previos + `NBR_min_anterior` y `NDVI_mediana_anterior` (mínimo del NBR y mediana del NDVI de los 12 mosaicos del año calendario anterior) + `NBR2_min`, `AWEInsh_min`, `BAI_max`), `v2`, `legacy`. `MOSAIC_SOURCE`: `scenes` (calcula los mosaicos al vuelo como M1) o `assets`. `SCALE` (10 o 20 m) queda en la columna `scale_m`. |

Los CSV se nombran `samples_minnbr_<id>_<fecha>_r<región>_<área>_<AAAA>_<MM>.csv`. El modelo RF solo puede
clasificar escenas diarias con variables que una escena da por sí sola (`SCENE_FEATURES`: 6 bandas, NDVI, NBR, NDMI,
NBR2, AWEInsh, BAI, MIRBI), con las del mes (`NBR2_min`, `AWEInsh_min`, `BAI_max`, de las escenas del mes) y con las
ventanas `*_12m_pre`/`*_3m_pre` y `NBR_min_anterior`/`NDVI_mediana_anterior` (de los mosaicos mensuales de GCS). Los CSV anteriores al v4 no traen las dos del año anterior: hay que re-exportarlos para entrenar con ellas.

## 3. `monitor.py` y `monitor.toml`

Para un mes y unas regiones, por cada escena: la baja si falta, la clasifica con un modelo entrenado, sube el GeoTIFF a GCS y crea la imagen en GEE. Detalle en [docs/README_monitor.md](docs/README_monitor.md).

```
uv run python monitor.py --modelos     # modelos que hay en GCS
uv run python monitor.py --plan        # qué haría, sin hacerlo
uv run python monitor.py               # corre lo que dice monitor.toml
uv run python monitor.py --mes 2026-11 --regiones 1 3 --max-escenas 1 --gee crear --reemplazar
```

Secciones de `monitor.toml`: `[corrida]` mes, regiones, máx. escenas · `[descarga]` fuente (`earth-search` o
`planetary-computer`), tiles, mes de referencia · `[modelo]` modo `unico`/`por_region`, nombre, `entrenar_si_falta` ·
`[entrenamiento]` árboles, profundidad, mínimo por hoja · `[clasificacion]` clases SCL excluidas, umbral, reemplazar ·
`[salida]` `gee = "prueba"|"crear"` · `[rutas]` GCS, GEE y carpetas locales. Las opciones de la línea de comandos solo
cambian esa corrida. Informe por corrida: `trabajo/informes/corrida_<mes>_<fecha>.csv`. Una escena con error no detiene
la corrida (código de salida 1 al final).

## 4. Scripts de escenas y mosaicos (`scripts/`)

Detalle en [docs/REFERENCIA_ESCENAS_MOSAICOS.md](docs/REFERENCIA_ESCENAS_MOSAICOS.md).

| Script | Qué hace |
|---|---|
| `scripts/run.py` | descarga los COG L2A (12 bandas + SCL) de Earth Search / Planetary Computer a GCS con manifiesto; salta las escenas completas |
| `scripts/audit.py` | solo lectura: cuenta escenas, archivos, problemas, meses y tamaños; `--vs-catalog`, `--verify` |
| `scripts/mosaic.py` | compuesto mensual por tile MGRS desde las escenas archivadas (`minnbr` o `median`), chunks a GCS |
| `scripts/region_mosaic.py`, `scripts/panel.py` | recorta una región del compuesto / panel con mapa para dibujar muestras y clasificar |
| `scripts/migrate_mosaics.py` | copia mosaicos de tile del archivo antiguo `MONITOR_01` |
| `scripts/verificar_truncado.py` | solo lectura: compara las bandas de las muestras `v3` con las de la escena diaria truncada (confirma que `quantize` coincide con el byte de GEE) |
| `scripts/masks.py`, `scripts/masks_batch.py` | máscaras de nubes (SCL, CloudSEN12, OmniCloudMask) por escena o lista |

## Rutas (GCS y GEE)

Base GCS: `gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/` — proyecto de GCS/GEE: `mapbiomas-fire-485203`.

| Qué | Dónde |
|---|---|
| Escenas diarias L2A | `LIBRARY_IMAGES/SENTINEL2/MONTHLY/SINGLE_MOSAICS/<tile>/<AAAA-MM-DD>/<fuente>/L2A/<product_id>/<banda>.tif` + `manifest.json` (14 archivos por escena) |
| Mosaicos mensuales M1/M2 | `LIBRARY_IMAGES/SENTINEL2/MONTHLY/<MÉTODO>/<AAAA_MM>/{CHUNKS,COG}` (M2 junta `CHUNKS` en `COG`); tiles de este pipeline en `_month_tiles/` |
| Mosaicos en GEE | `projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/<banda>/image_colombia_fire_sentinel2_minnbr_<banda>_<AAAA_MM>` |
| Muestras (polígonos) | GEE `projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES`; copia en GCS `MONITOR_01/LIBRARY_SAMPLES` |
| Muestras con valores (CSV) | Drive `FuegoMonitor/samples_gee_deltas/` (en `monitor.toml`: carpeta local `muestras`) |
| Regiones y malla de tiles | `MONITOR_01/AUXILIARY_DATA/regiones_samples_fuego_colombia_v1.geojson`, `colombia_tiles.geojson`; asset de regiones `projects/mapbiomas-colombia/assets/FIRE/AUXILIARY_DATA/regiones_fuego_colombia_v1` |
| Modelos RF | `MONITOR_01/MODELS/rf_r<región>_<AAAA-MM>.joblib` (+ `.json` con metadatos) |
| Resultados diarios | `MONITOR_01/RF_DAILY/r<región>_<AAAA-MM>/` (un GeoTIFF por escena) |
| Imágenes GEE de resultado | `projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_DAILY/rf_monitor_fuego`, imágenes `r01_18NWF_2025-02-01` (propiedades: `region`, `date`, `tile`, `model`, `pixel_m`, ...) |

## Estructura del repositorio

```
monitor.py, monitor.toml   corrida automática (usa s2gcs/monitor.py y s2gcs/monitor_config.py)
package.py                 arma s2_gcs_pipeline.zip para Colab (incluye s2gcs/_canvas_core.py)
pyproject.toml, uv.lock    dependencias (uv)
notebooks/                 FuegoMonitor_RF.ipynb (principal), FuegoMonitor_RF_comparacion.ipynb, fuegomonitor_test.py
gee/                       scripts de Earth Engine (01 mosaicos, 02 muestras)
scripts/                   run, audit, mosaic, region_mosaic, panel, migrate_mosaics, masks, masks_batch
config/                    config.toml (Colab), config.local.toml (local), colombia_tiles.txt/.geojson
docs/                      README_monitor.md, REFERENCIA_ESCENAS_MOSAICOS.md, DOWNLOAD_DAILY_IMAGES.md
s2gcs/                     paquete Python (ver abajo)
tests/, validation/        pruebas y verificación de modelos de máscara
```

Módulos de `s2gcs/`: `fire_rf.py` (variables, entrenamiento y modelo RF) · `train_ui.py` (panel de
entrenamiento) · `daily_classify.py` (clasificación de escenas) · `rf_export.py` (ingesta a GEE) · `fire_map.py` (mapa) ·
`samples.py`, `sample_files.py` (CSV de muestras) · `region_scenes.py`, `target_picker.py` (región y mes) ·
`mosaic_catalogue.py` (qué mosaicos hay) · `monitor.py`, `monitor_config.py` (corrida automática) · `gcs.py`, `stac.py`,
`download.py`, `scene_job.py`, `batch.py` (descarga) · `mosaic/`, `masks/` (mosaicos y máscaras).

## Decisiones vigentes

- Mosaico mensual de referencia (igual que M1): `S2_SR_HARMONIZED`, máscara de nubes con Cloud Score+ ≥ 0,40 (sin SCL), `qualityMosaic('nbr')` con puntaje (1 − NBR) × 1000 en int16, NBR = (nir − swir2)/(nir + swir2), nir = B08.
- Mosaicos de GEE: bandas en reflectancia % (0–100, byte); `dayOfYear` int16.
- Las **escenas diarias no tienen la máscara de Cloud Score+** (en GCS solo están las 12 bandas y SCL). Se clasifican enmascarando con SCL (`EXCLUDE`, por defecto clases 0, 1, 3, 8, 9, 10), mientras que las muestras de entrenamiento salen de mosaicos con Cloud Score+. Las dos máscaras no coinciden.
- Las columnas del CSV `v3` `red/nir/swir1/swir2/green_qualityNBR`, `NDMI_qualityNBR` y `NBR_min` se renombran al cargarlas a `red`, `nir`, `swir1`, `swir2`, `green`, `ndmi` y `nbr` (`rename_columns` en `s2gcs/fire_rf.py`), y los índices se calculan desde las bandas. Así un modelo `v3` se puede usar en la clasificación diaria. `blue` no está en el CSV `v3`. `NBR2_min`, `AWEInsh_min`, `BAI_max` y las ventanas se calculan en la clasificación diaria (ver abajo).
- Los modelos entrenados con CSV `v3` guardan `quantized = True` y la clasificación diaria trunca entonces las bandas de la escena a enteros (reflectancia %, 0–255), como el byte ×0,01 de M1 (`quantize` en `s2gcs/scene_access.py`). Los modelos de tablas `v2` o antiguas no se truncan.
- `NBR2_min`, `AWEInsh_min` y `BAI_max` en la clasificación diaria (`s2gcs/month_stats.py`): con reflectancia sin truncar y el redondeo del int16 exportado, igual que el entrenamiento. El parámetro `minmax` elige con qué escenas: `"escena"` (solo la propia), `"acumulado"` (la escena y las anteriores del mismo mes y tile) o `"mes"` (todas las del mismo mes y tile que haya en GCS). Con una sola escena los tres dan lo mismo. `classify_scenes` usa `"mes"` por defecto y el notebook `"acumulado"`; `classify_downloaded` (la que usa `monitor.py`) usa `"escena"`, porque no tiene las otras escenas del mes.
- El offset de las escenas diarias se corrige según los datos del archivo, no según el manifiesto (`corrected_calibration` en `s2gcs/scene_access.py`): algunas escenas guardan `offset = -0.1` aunque el archivo ya trae el offset restado (salen 10 puntos más bajas que GEE), y otras sí lo traen. Si el percentil 1 de B04 está por debajo de 700 DN se usa offset 0; si no, -0,1. Se vio en febrero de 2025 (13, 16 y 18 mal; 3, 6, 11, 26 y 28 bien). Las clasificaciones guardadas antes de este cambio con escenas de ese tipo hay que repetirlas.
- `NBR_min_anterior` y `NDVI_mediana_anterior`: no son móviles; son el mínimo del NBR y la mediana del NDVI de los 12 mosaicos mensuales de enero a diciembre del año anterior al del mes (para julio de 2026, 2025). Solo se leen si el modelo las usa.
- Ventanas `*_12m_pre` / `*_3m_pre`: relativas al mes de la muestra (12 y 3 meses previos). En la clasificación diaria se leen de los mosaicos mensuales COG de GCS (`s2gcs/month_windows.py`): NDVI, NBR y MIRBI de cada mes sobre la malla de la escena, sin dato donde `dayOfYear = 0`, y la mediana de los 12 y de los 3 últimos. Para diciembre 2026: dic 2025 a nov 2026, y sep a nov 2026. Un mes sin mosaico cuenta como sin dato. Los valores se guardan en `rf_work/ventanas_<forma>` y se reutilizan entre escenas del mismo tile y mes. `monitor.py` también las usa.
- El panel de entrenamiento lista las variables con los nombres de la lista del proyecto (`red_qualityNBR`, `NBR_min`, `NDMI_qualityNBR`, ...), en su orden y con su descripción como ayuda al pasar el cursor, en varias columnas. Una variable que la clasificación diaria no puede calcular se puede elegir igual, con un aviso; las de 3 y 12 meses, las del año anterior y las de mínimo y máximo del mes sí se pueden usar.
- Etiquetas: 0 = no fuego, 1 = fuego, 255 = enmascarado.
- `AWEInsh_min` y `BAI_max` se exportan pero no entran al RF por ahora.

## Pendientes

- Verificar con `scripts/verificar_ventanas_colab.py` (se pega en Colab) que las ventanas leídas de los mosaicos mensuales coinciden con las de los CSV, y qué forma de la mediana de 12 meses usa GEE (`VENTANAS_MEDIANA`: `estandar`, `inferior` o `superior`; las tres son medianas y solo difieren con 12 meses, que tienen dos valores en el medio). Sin verificar.
- Leer los 12 mosaicos mensuales es lo más lento de la clasificación (60 COG por franja): probar con una región pequeña y `LIMITE = 3`.
- Medir el efecto de enmascarar con SCL en lugar de Cloud Score+ (cuaderno `FuegoMonitor_RF_comparacion.ipynb`).
- `NBR_min_anterior` y `NDVI_mediana_anterior`: implementadas desde los mosaicos mensuales del año calendario anterior (enero a diciembre de año−1, para cualquier mes del año). Falta re-exportar las muestras con `03_samples_fromMosaic.js` (v4) y verificarlas con `scripts/verificar_ventanas_colab.py`. Con ellas el diario lee 12 mosaicos más por franja.
- Extender M2 para ensamblar los `CHUNKS` de las 3 bandas nuevas (`NBR2_min`, `AWEInsh_min`, `BAI_max`); `mosaic_catalogue` espera 7 bandas.
- Revisar o reexportar el mosaico `2026-11` (la mitad de tamaño, posiblemente incompleto) y limpiar sobrantes en GCS (`CHUNKS` en 2025_12 y 2026_10, `_month_tiles` en 2024_01 y 2024_03).
- Probar `01_export_monthly_mosaics.js` y la versión al vuelo de `03_samples_fromMosaic.js` en el Code Editor (tiempos, `require` de la lista de exclusión, nombres de tareas).
- Escanear otros meses con `verificar_truncado_colab.py` para saber qué escenas tienen el offset del manifiesto mal, y reclasificar lo ya guardado en `RF_DAILY` que dependa de ellas. Los mosaicos de tile de `scripts/mosaic.py` usan la calibración del manifiesto sin corregir.

## Ejecutar y probar

```
uv sync                                  # entorno local (uv sync --extra masks para máscaras)
gcloud auth application-default login    # credenciales de GCS
uv run python scripts/audit.py --config config/config.local.toml
uv run --with pytest python -m pytest tests -q
```

`config.local.toml` es `config.toml` con rutas locales (`work/...`). `panel.py` y el montaje de Drive solo funcionan en
Colab. Las pruebas usan almacenamiento simulado; las de ráster necesitan `rasterio` y se saltan sin él.
