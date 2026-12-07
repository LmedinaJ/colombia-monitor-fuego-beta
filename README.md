# Monitor de fuego de Colombia (MapBiomas Fuego)

Detecta fuego en imágenes diarias Sentinel-2 L2A de Colombia. Las escenas se guardan en GCS, se clasifican con un Random
Forest entrenado con muestras de GEE y los resultados se publican como imágenes de GEE. Se usa desde el notebook de
Colab o con `monitor.py` (un mes por corrida).

Textos y comentarios en español; funciones y claves de configuración en inglés.

## Flujo

```
GEE   gee/01_export_monthly_mosaics.js  → mosaicos mensuales (assets y GCS)
GEE   gee/02_samples_fromMosaic.js      → CSV de muestras en Drive
Colab scripts/run.py                    → escenas diarias L2A en GCS (SINGLE_MOSAICS)
Colab panel de entrenamiento            → modelo RF (.joblib + .json) en GCS (MODELS)
Colab classify_scenes / monitor.py      → un GeoTIFF por escena en GCS (RF_DAILY)
Colab ingest_to_gee / monitor.py        → una imagen de GEE por escena (colección rf_monitor_fuego)
```

## 1. Notebook `notebooks/FuegoMonitor_RF.ipynb`

### Cómo correrlo

1. En local, arma el ZIP: `uv run python package.py` (genera `s2_gcs_pipeline.zip` en la raíz del repo).
2. Abre `notebooks/FuegoMonitor_RF.ipynb` en Colab (Archivo → Subir cuaderno, o desde Drive).
3. Sección 1: corre la celda que borra restos, sube `s2_gcs_pipeline.zip` al panel de archivos de Colab y corre la celda que lo descomprime en `/content/s2_gcs_pipeline`. Si cambias el ZIP, reinicia el entorno de Colab.
4. Sección 3: autoriza Drive y Google Cloud cuando lo pida. Hace falta acceso de lectura a `gs://mapbiomas-fire` y, para guardar modelos y resultados, de escritura.
5. Necesitas en Drive `FuegoMonitor/samples_gee/` con los `samples_minnbr_*.csv` que exporta `gee/02_samples_fromMosaic.js`.
6. Corre las secciones en orden. La 2 (descarga) y la 8 (GEE) son opcionales y vienen apagadas (`# %run ...`, `DRY_RUN = True`). Para crear imágenes en GEE hace falta autenticar Earth Engine y permiso de escritura en el proyecto `mapbiomas-colombia`.

| Sección | Qué hace |
|---|---|
| 1. Preparación | borra restos, sube y descomprime el zip |
| 2. Mosaicos, auditoría y descarga | tabla de mosaicos mensuales que hay en GCS (`mosaic_catalogue`); auditoría (`scripts/audit.py`); descarga de escenas del catálogo a GCS (`scripts/run.py`) |
| 3. Configuración | rutas, proyecto, cliente de GCS, montaje de Drive |
| 4. Muestras | de dónde salen los CSV de muestras |
| 5. Modelo | `TrainingPanel`: cargar un modelo guardado o entrenar uno nuevo; se eligen los CSV, las **bandas/variables** y los parámetros del RF |
| 6. Región y mes | `TargetPicker`: elige región, año y mes; revisa escenas en GCS; opcionalmente descarga las que faltan; mosaico rápido de vista previa |
| 7. Clasificar | `classify_scenes`: un GeoTIFF por escena (bandas `fire` 0/1/255 y `probability` 0–100) en GCS; mapa del fuego (`fire_map`) |
| 8. Imágenes de GEE | `ingest_to_gee`: una imagen por GeoTIFF en una sola colección (`DRY_RUN = True` por defecto) |

`notebooks/FuegoMonitor_RF_comparacion.ipynb` compara los valores de las muestras (GEE) con los de las escenas diarias.

## 2. Scripts de GEE (`gee/`)

| Script | Qué hace |
|---|---|
| `01_export_monthly_mosaics.js` | Exporta mosaicos mensuales con la misma lógica de M1 (`S2_SR_HARMONIZED` + Cloud Score+ ≥ 0,40, `qualityMosaic('nbr')`, lista de escenas excluidas). Panel con años, meses, bandas y destino (asset de GEE y/o GCS `CHUNKS`). Bandas: `blue green red nir swir1 swir2 dayOfYear` (byte ×0,01) más `NBR2_min`, `AWEInsh_min`, `BAI_max` (int16 con escala; mínimo/máximo entre todas las escenas del mes, que el mosaico no guarda). Tareas `MONITOR_ASSET_*` / `MONITOR_GCS_*`. |
| `02_samples_fromMosaic.js` | Visor y exportador de muestras. Elige una tabla de muestras (`LIBRARY_SAMPLES`, p. ej. `r03_..._2025_04`), arma el mosaico del mes y exporta un CSV a Drive (`FuegoMonitor`) con los valores de las bandas por píxel. `BAND_SET`: `v3` (actual: bandas del mosaico mensual + ventanas `*_12m_pre` y `*_3m_pre` como mediana de los 12/3 mosaicos mensuales previos + `NBR2_min`, `AWEInsh_min`, `BAI_max`), `v2`, `legacy`. `MOSAIC_SOURCE`: `scenes` (calcula los mosaicos al vuelo como M1) o `assets`. `SCALE` (10 o 20 m) queda en la columna `scale_m`. |

Los CSV se nombran `samples_minnbr_<id>_<fecha>_r<región>_<área>_<AAAA>_<MM>.csv`. El modelo RF solo puede
clasificar escenas diarias con variables que una escena da por sí sola (`SCENE_FEATURES`: 6 bandas, NDVI, NBR, NDMI,
NBR2, AWEInsh, BAI, MIRBI). Columnas como `NBR_12m_pre` se pueden entrenar, pero `daily_classify` las rechaza hasta
implementar la lectura de mosaicos mensuales en Python (pendiente).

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
| `scripts/masks.py`, `scripts/masks_batch.py` | máscaras de nubes (SCL, CloudSEN12, OmniCloudMask) por escena o lista |

## Rutas (GCS y GEE)

Base GCS: `gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/` — proyecto de GCS/GEE: `mapbiomas-fire-485203`.

| Qué | Dónde |
|---|---|
| Escenas diarias L2A | `LIBRARY_IMAGES/SENTINEL2/MONTHLY/SINGLE_MOSAICS/<tile>/<AAAA-MM-DD>/<fuente>/L2A/<product_id>/<banda>.tif` + `manifest.json` (14 archivos por escena) |
| Mosaicos mensuales M1/M2 | `LIBRARY_IMAGES/SENTINEL2/MONTHLY/<MÉTODO>/<AAAA_MM>/{CHUNKS,COG}` (M2 junta `CHUNKS` en `COG`); tiles de este pipeline en `_month_tiles/` |
| Mosaicos en GEE | `projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/MINNBR/<banda>/image_colombia_fire_sentinel2_minnbr_<banda>_<AAAA_MM>` |
| Muestras (polígonos) | GEE `projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES`; copia en GCS `MONITOR_01/LIBRARY_SAMPLES` |
| Muestras con valores (CSV) | Drive `FuegoMonitor/samples_gee/` (en `monitor.toml`: carpeta local `muestras`) |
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
- Ventanas `*_12m_pre` / `*_3m_pre`: relativas al mes de la muestra (12 y 3 meses previos).
- Etiquetas: 0 = no fuego, 1 = fuego, 255 = enmascarado.
- `AWEInsh_min` y `BAI_max` se exportan pero no entran al RF por ahora.

## Pendientes

- Clasificación diaria con variables de ventana (`*_12m_pre`, `*_3m_pre`, `NBR_min`, ...): leer los mosaicos mensuales desde GCS en Python y calcular las medianas igual que en el entrenamiento. Hasta entonces `daily_classify` rechaza esos modelos.
- Decidir qué bandas del mes usar al clasificar una escena diaria: las de la propia escena (`*_qualityNBR`, `NBR_min`) o las del mosaico mensual. Hoy el entrenamiento usa las del mosaico, lo que puede desplazar la distribución.
- Medir el efecto de enmascarar con SCL en lugar de Cloud Score+ (cuaderno `FuegoMonitor_RF_comparacion.ipynb`).
- `NBR_min_anterior` y `NDVI_mediana_anterior` (año calendario anterior): por hacer, por aparte.
- Extender M2 para ensamblar los `CHUNKS` de las 3 bandas nuevas (`NBR2_min`, `AWEInsh_min`, `BAI_max`); `mosaic_catalogue` espera 7 bandas.
- Revisar o reexportar el mosaico `2026-11` (la mitad de tamaño, posiblemente incompleto) y limpiar sobrantes en GCS (`CHUNKS` en 2025_12 y 2026_10, `_month_tiles` en 2024_01 y 2024_03).
- Probar `01_export_monthly_mosaics.js` y la versión al vuelo de `02_samples_fromMosaic.js` en el Code Editor (tiempos, `require` de la lista de exclusión, nombres de tareas).
- Si las escenas diarias tienen un desfase fijo respecto a los valores de GEE, `classify_scenes` acepta `shift=`; falta confirmarlo con el cuaderno de comparación.

## Ejecutar y probar

```
uv sync                                  # entorno local (uv sync --extra masks para máscaras)
gcloud auth application-default login    # credenciales de GCS
uv run python scripts/audit.py --config config/config.local.toml
uv run --with pytest python -m pytest tests -q
```

`config.local.toml` es `config.toml` con rutas locales (`work/...`). `panel.py` y el montaje de Drive solo funcionan en
Colab. Las pruebas usan almacenamiento simulado; las de ráster necesitan `rasterio` y se saltan sin él.
