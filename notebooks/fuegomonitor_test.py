# Notebook FuegoMonitor_test. Cada bloque "# %%" es una celda de Colab.
# Las líneas con ! o %run solo funcionan en Colab.

# %% Limpiar todo (correr primero y luego subir s2_gcs_pipeline.zip a /content)
!rm -rf /content/s2_gcs_pipeline /content/s2_gcs_pipeline.zip /content/sentinel2_masks /content/mask_scenes

# %% Descomprimir el pipeline (después de subirlo)
!unzip -oq /content/s2_gcs_pipeline.zip -d /content

# %% 0. Auditar lo que hay en GCS
# %run /content/s2_gcs_pipeline/scripts/audit.py --start-date 2025-01-01 --end-date 2026-12-01 --days

# %% 0. Descargar escenas a GCS (run.py)
# %run /content/s2_gcs_pipeline/scripts/run.py --start-date 2026-07-01 --end-date 2026-08-01 --scene-workers 5 --download-workers 16 --upload-workers 6 --chunk-mib 32

# %% Importaciones, Drive y cliente de GCS
import sys
sys.path.insert(0, "/content/s2_gcs_pipeline")

from google.colab import drive
drive.mount("/content/drive")

import pandas as pd
import geopandas as gpd
from s2gcs.gcs import authenticate
from s2gcs.samples import list_samples, SamplesBrowser
from s2gcs.region_scenes import (load_region, region_scenes, count_by_day, download_gcs_file,
                                 month_scenes, tile_footprints, overlapping_tiles)
from s2gcs.region_plot import plot_regions

PROJECT = "mapbiomas-fire-485203"
ROOT = "gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/SINGLE_MOSAICS"
REGIONS_GCS = "gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/MONITOR_01/AUXILIARY_DATA/regiones_samples_fuego_colombia_v1.geojson"
SAMPLES_DIR = "/content/drive/MyDrive/FuegoMonitor/samples_gee"
MODELS_GCS = "gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/MONITOR_01/MODELS"

client = authenticate(PROJECT, read_only=True)
write_client = authenticate(PROJECT)   # con permiso de escritura: guarda los modelos y los resultados
REGIONS = download_gcs_file(client, REGIONS_GCS, "/content/regions")   # las regiones se leen desde GCS

# %% 1. Menú de las muestras en GCS: archivo, área y fecha de la última actualización
all_samples = list_samples(client)
browser = SamplesBrowser(all_samples)
browser.show()

# %% 1. Lo elegido en el menú: región, mes y tabla de muestras
REGION_ID, MONTH = browser.region_id, browser.month
POLYGONS = browser.polygons_uri                 # polígonos de muestras (GCS)
GEE_CSV = browser.gee_csv(SAMPLES_DIR)          # valores de GEE de esa tabla (Drive)
print(f"Region {REGION_ID} {browser.area} | month {MONTH}")

# %% 2. Región y las escenas del mes que se traslapan con ella
regions = gpd.read_file(REGIONS)
geometry, name = load_region(REGIONS, REGION_ID)
print(REGION_ID, name)

scenes = region_scenes(client, ROOT, geometry, MONTH)
if not scenes:
    raise ValueError(f"No hay escenas completas de {MONTH} en GCS. Elija otra tabla o descargue ese mes con run.py.")
print(len(scenes), "escenas,", len({s["tile"] for s in scenes}), "tiles")
display(pd.DataFrame(count_by_day(scenes)))

# %% Mapa: regiones, región elegida y sus tiles
footprints = tile_footprints(client, ROOT, month_scenes(client, ROOT, MONTH))
fig, ax = plot_regions(regions, REGION_ID, footprints, overlapping_tiles(footprints, geometry))


# %% 4. Fuentes a comparar
# A: GEE minnbr. Valores de banda de los píxeles de muestra, del compuesto minnbr de Earth Engine (cs >= 0.40, B8), CSV de Drive.
# B: escenas de run.py. Valores de banda de las escenas L2A individuales de Earth Search en GCS, leídos en los polígonos de la misma tabla de muestras.
from s2gcs.range_check import load_polygons, scene_values, compare_ranges, plot_ranges


polygons = load_polygons(client, POLYGONS)
print(len(polygons), "polígonos", polygons["fire"].value_counts().to_dict(), "| mes", polygons.attrs.get("month"))
gee_df = pd.read_csv(GEE_CSV)
print("A GEE minnbr:", gee_df.shape)

# %% 4. B: valores de las escenas de run.py en los píxeles de los polígonos (descarga unas pocas bandas y luego las borra)
scene_df = scene_values(client, ROOT, polygons, "/content/range_work", scenes_per_tile=3)
print("B escenas run.py:", scene_df.shape)
scene_df.head()

# %% 4. Comparar rangos: B escenas de run.py vs A GEE minnbr
display(compare_ranges(scene_df, gee_df))
plot_ranges(scene_df, gee_df);

# %% 4. Mismo píxel, misma fecha: valor de GEE minnbr contra la escena de la que salió (usa dayOfYear, lon y lat)
from s2gcs.pair_check import pair_pixels, pair_summary, plot_pairs

footprints = tile_footprints(client, ROOT, month_scenes(client, ROOT, MONTH))
pairs = pair_pixels(client, ROOT, gee_df, scenes, footprints, max_points=4000)
print(len(pairs), "píxeles emparejados")
display(pair_summary(pairs))      # diff_median cerca de 0 y pendiente cerca de 1 significa los mismos valores
plot_pairs(pairs);

# %% 5. Mosaico mensual rápido de la región con las escenas de run.py (solo vistas generales, 500 m, se permiten traslapes)
from s2gcs.month_preview import month_preview, plot_preview

preview = month_preview(client, ROOT, scenes, geometry, pixel_m=500)
fig = plot_preview(preview, geometry, f"{name} {MONTH}")

# %% 6. Cada escena que cubre cada polígono de muestra, un recorte de cada una (lee ventanas pequeñas de los COG)
import matplotlib.pyplot as plt
from s2gcs.crops import polygon_series, plot_series

series = polygon_series(client, ROOT, polygons, scenes, footprints, context=4)   # todas las escenas, despejadas o no
print(len(series), "polígonos,", sum(len(s["images"]) for s in series), "recortes")

# %% 6. Polígonos de fuego (rojo). Escenas lado a lado en orden de fecha. kind="true" para color natural
plot_series(series, fire=1, kind="false", per_row=6, lines=4, out_dir="/content/crops")
plt.show()

# %% 6. Polígonos de no fuego (verde)
plot_series(series, fire=0, kind="false", per_row=6, lines=4, out_dir="/content/crops")
plt.show()

# %% 7. Random forest: un panel para usar un modelo guardado o entrenar uno nuevo (archivos de muestras, número de árboles, ...)
from s2gcs.fire_rf import model_name
from s2gcs.train_ui import TrainingPanel

# el modelo se guarda en GCS como rf_r<región>_<mes>, por ejemplo rf_r01_2025-02.joblib
panel = TrainingPanel(SAMPLES_DIR, MODELS_GCS, write_client, name=model_name(REGION_ID, MONTH))
panel.show()                     # usar un modelo guardado (Cargar modelo) o entrenar uno nuevo (Entrenar)

# %% 8. Clasificar las escenas diarias de la región, un GeoTIFF por escena guardado en GCS (todas; limit=3 para probar)
from s2gcs.daily_classify import classify_scenes
from s2gcs.rf_export import download_results, gcs_results, ingest_to_gee
from s2gcs.fire_map import fire_map

bundle = panel.require_bundle()   # el modelo cargado o entrenado en el panel

# Clases SCL que quedan sin clasificar: 0 sin datos, 1 saturado, 3 sombra de nube, 8 y 9 nube, 10 cirro.
# Pruebe (0, 1, 8, 9, 10) para conservar la clase de sombra, que puede esconder cicatrices de quema. Los nombres de archivo llevan la lista.
EXCLUDE = (0, 1, 3, 8, 9, 10)

# False: salta las escenas que ya están en GCS. True: las clasifica de nuevo y reemplaza el archivo.
OVERWRITE = False

TAG = f"r{REGION_ID:02d}_scl{''.join(map(str, EXCLUDE))}"
RESULTS_GCS = f"gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/MONITOR_01/RF_DAILY/r{REGION_ID:02d}_{MONTH}"
results = classify_scenes(client, ROOT, scenes, geometry, bundle, "/content/rf_work", RESULTS_GCS,
                          write_client=write_client, tag=TAG, limit=None, threshold=0.5, exclude=EXCLUDE,
                          overwrite=OVERWRITE)
results

# %% 8. Mapa del fuego clasificado: cualquier fecha, fecha de primera detección y una capa por escena
fire_files = download_results(client, RESULTS_GCS, "/content/rf_maps", tag=TAG)   # desde GCS
fmap, fire_table = fire_map(fire_files, geometry)
display(fire_table)
fmap

# %% 9. Assets de GEE hechos con los archivos de resultado en GCS (simulación hasta que DRY_RUN = False)
DRY_RUN = True

GEE_PROJECT = PROJECT   # el proyecto con el que se inicializa Earth Engine (cuota y tareas): fire
# adónde van las imágenes: la colección vive en el proyecto MapBiomas Colombia; una sola colección para todo
GEE_COLLECTION = "projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/RF_DAILY/rf_monitor_fuego"

upload = gcs_results(client, RESULTS_GCS, tag=TAG)   # los archivos de esta corrida en GCS

if not DRY_RUN:
    import ee
    ee.Authenticate()
    ee.Initialize(project=GEE_PROJECT)

assets = ingest_to_gee(upload, GEE_COLLECTION, dry_run=DRY_RUN)
assets
