# Referencia: descarga de escenas, máscaras y mosaicos mensuales (s2gcs)

Detalle de los scripts de `scripts/`. El resumen del módulo está en el [README principal](../README.md).

Descarga los COG L2A originales (12 bandas + SCL) de cada escena y los archiva en GCS con un manifiesto.
Las escenas que ya están completas en GCS se saltan, así que una corrida se puede reanudar.
La estructura en GCS y el manifiesto son los mismos de `sentinelhub_one_scene_test.py`.
El archivo de adquisiciones por defecto (`gcs.root`) es
`gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/SINGLE_MOSAICS`.
`run.py` escribe ahí las adquisiciones; `audit.py` y `mosaic.py` leen el mismo archivo configurado.
El panel lee directamente los mosaicos mensuales de tile ya completos. Los metadatos de adquisición disponibles pueden
identificar tiles sin construir, pero no hace falta copiar ni tener acceso a las adquisiciones originales para abrir
mosaicos mensuales existentes.
Los objetos se agrupan como `<tile>/<AAAA-MM-DD>/<fuente>/L2A/<product_id>/<banda>.tif`, con un manifiesto por adquisición.
Las exportaciones mensuales M1/M2 usan sus propios directorios `MINNBR/<AAAA_MM>/CHUNKS` y `COG`.
Cambiar `gcs.root` no migra las adquisiciones guardadas antes en `MONITOR_01`.

## Ejecutar

Colab, con esta carpeta en `/content/s2_gcs_pipeline`:

    %run /content/s2_gcs_pipeline/scripts/run.py
    %run /content/s2_gcs_pipeline/scripts/run.py --scene-workers 2 --end-date 2026-01-15

Local:

    python scripts/run.py --config config/config.toml

Toda la configuración está en `config.toml`. Los parámetros de la línea de comandos la reemplazan:
`--start-date --end-date --sources --tiles --tiles-file --output-dir --all-scenes/--no-all-scenes
--max-scenes --scene-workers --download-workers --upload-workers --chunk-mib
--save-to-gcs/--no-save-to-gcs --cleanup/--no-cleanup --plot-scl/--no-plot-scl`.

## Revisar qué hay en GCS

Solo lectura. Cuenta escenas y archivos, archivos por escena, problemas, meses, días y tamaños:

    %run /content/s2_gcs_pipeline/scripts/audit.py
    %run /content/s2_gcs_pipeline/scripts/audit.py --start-date 2026-01-01 --end-date 2026-02-01 --days

Una escena completa tiene 14 archivos: 13 bandas y `manifest.json`.

## Copiar mosaicos de tile desde la ubicación antigua

Solo para tiles que ya tienen las bandas necesarias: los tiles antiguos de `MONITOR_01` tienen los siete archivos
originales. Los tiles construidos con otras bandas (`mosaic.bands`) son compuestos distintos; reconstrúyalos con
`mosaic.py`.

Use el ayudante de migración en lugar de mover la carpeta: los manifiestos contienen rutas de objetos y números de
generación. Vista previa de los tiles completos en el archivo antiguo `MONITOR_01/.../MONTHLY_PIPELINE/<MÉTODO>/<AAAA_MM>/CHUNKS`:

    %run /content/s2_gcs_pipeline/scripts/migrate_mosaics.py --month 2026-01

Copiarlos al archivo configurado `mosaic.output_root/<MÉTODO>/<AAAA_MM>/_month_tiles`:

    %run /content/s2_gcs_pipeline/scripts/migrate_mosaics.py --month 2026-01 --apply

El ayudante copia los TIFF dentro de GCS, verifica tamaño, metadatos SHA256 y CRC32C, y publica los manifiestos
actualizados al final. Nunca borra originales ni sobrescribe contenido distinto en el destino; al repetir la corrida
se reutilizan las copias que coinciden. Solo se copian tiles completos con manifiestos válidos. `--tiles 18NYN` limita
la migración a los tiles indicados. Se conservan los enlaces de procedencia de las adquisiciones; este comando no
traslada el archivo de adquisiciones `SINGLE_MOSAICS`.

## Máscaras de nubes y sombras

SCL, CloudSEN12 L2A y OmniCloudMask para una escena. La entrada es una carpeta con los archivos de bandas y
`scene_inputs.json` (se conserva cuando `cleanup_after_upload = false`) o el manifiesto de una escena archivada:

    %run /content/s2_gcs_pipeline/scripts/masks.py --manifest gs://bucket/.../manifest.json
    %run /content/s2_gcs_pipeline/scripts/masks.py --scene-dir /content/scene --methods scl cloudsen12
    %run /content/s2_gcs_pipeline/scripts/masks.py --scene-dir /content/scene --crop 6000 6000 2040

Escribe `<método>_clear_mask_10m.tif` (1 conservado, 0 excluido, 255 sin datos), `<método>_classes_10m.tif`
para los dos modelos (0 despejado, 1 nube densa, 2 nube delgada, 3 sombra, 255 sin datos), `masks_summary.json`
y `masks_comparison.png`, en una fila: el original como compuesto SWIR (solo visualización), y luego SCL, CloudSEN12 y
OmniCloudMask dibujados encima. La configuración está en `[masks]` de `config.toml`.

| Método | Entrada | Notas |
|---|---|---|
| SCL | capa SCL | un resultado por perfil de `scl_profiles` (`--scl clouds=8,9 cirrus=10` para cambiarlos) |
| CloudSEN12 | 12 bandas como reflectancia 0-1 a 10 m | ventanas de 510 píxeles, paso 330, puntajes promediados |
| OmniCloudMask | B04, B03 y B8A (o B08) | modelo versión 4, parches de 1000 píxeles |

### Prueba con una lista de escenas

En un entorno de Colab con GPU, para una lista fija de escenas archivadas. Cada escena se descarga de GCS, se enmascara
con cada método, se grafica y se borra. El tiempo de cada paso va a `masks_test_report.md`, `.csv` y `.json`
(se reescriben después de cada escena), con un `masks_comparison.png` por escena:

    %run /content/s2_gcs_pipeline/scripts/masks_batch.py --scenes S2B_MSIL2A_20260105T153629_N0511_R068_T17NRG_20260105T205850.SAFE S2C_MSIL2A_20260118T145731_N0511_R039_T19NEC_20260118T174110.SAFE
    %run /content/s2_gcs_pipeline/scripts/masks_batch.py --list /content/scenes.txt --methods scl cloudsen12

Una escena es un product id, una URL `gs://.../manifest.json` o una carpeta local. También se pueden elegir escenas del
archivo, solo completas:

    %run /content/s2_gcs_pipeline/scripts/masks_batch.py --random 5
    %run /content/s2_gcs_pipeline/scripts/masks_batch.py --tile 19NEC --random 3
    %run /content/s2_gcs_pipeline/scripts/masks_batch.py --tile 19NEC --limit 4 --start-date 2026-01-01 --end-date 2026-01-15

`--random N` toma N al azar, `--tile` limita a esos tiles, `--limit N` toma las primeras N por fecha, `--seed` repite una
selección aleatoria (la semilla usada se imprime y queda en el reporte). Los modelos se cargan una vez y ese tiempo se
reporta aparte. `--crop FILA COL TAMAÑO` corre una ventana de cada escena, `--keep-scenes` conserva las descargas.

Por qué estas entradas y configuraciones: `validation/FINDINGS.md`. Una GPU es mucho más rápida que la CPU
(escena completa en CPU: CloudSEN12 unos 13 minutos, OmniCloudMask unos 11).

## Compuestos mensuales

Un compuesto por tile MGRS y mes a partir de las escenas archivadas, escrito como chunks para el ensamblaje M2 del
notebook (`VRT` + `COG` por banda). Por tile se descargan las bandas elegidas y SCL de sus escenas, y para cada
píxel se conserva la observación con el menor NBR (`minnbr`, el `qualityMosaic('nbr')` de la etapa M1), o la
mediana (`median`). Los píxeles en las clases SCL de `mosaic.mask_classes` (8, 9 por defecto; 0 siempre se excluye) no
participan.

    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 19NEC 18NYG
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --method median --mask-classes 8 9 10
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --bands core
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --bands red nir swir1 swir2
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --warp index
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 19NEC --compare-warp
    %run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 19NEC --crop 3800 3800 3072 --compare-warp

Bandas (`mosaic.bands` en la configuración, `--bands` en la línea de comandos): cualquiera de `blue green red rededge1
rededge2 rededge3 nir nir08 swir1 swir2`, o los grupos `all` (las diez, por defecto) y `core` (`blue green red nir
swir1 swir2`). `rededge1/2/3` son B05, B06, B07 y `nir08` es B8A. Las bandas de 60 m (B01, B09) no se ofrecen. NIR y
SWIR2 siempre se descargan para el puntaje NBR, aunque no se escriban. `dayOfYear` siempre se escribe.
El conjunto de bandas es parte de lo que identifica un tile publicado: un tile con bandas distintas a las pedidas cuenta
como otro compuesto y no se sobrescribe (borre antes sus chunks).

Warp (`mosaic.warp`, `--warp`): `gdal` (por defecto) llama a `rasterio.warp.reproject` para cada banda de cada escena y
ventana. `index` calcula una sola vez por ventana qué píxel de origen toma cada píxel de salida (todas las escenas de un
tile MGRS comparten una malla UTM, y cada banda está en la malla de 10 m o en la de 20 m, así que son dos mapeos por
ventana) y luego cada banda es una lectura por ventana y una búsqueda en arreglo. El píxel de origen que se toma es el
que contiene el centro del píxel de salida, calculado a partir de la proyección evaluada exactamente cada 32 píxeles e
interpolada entre ellos (un error de milímetros). El vecino más cercano de GDAL usa una transformación aproximada cuyo
error tiene un solo signo, así que en el 1 a 2,5 % de los píxeles (menos en las bandas de 20 m) toma el vecino de ese
píxel, una fila al norte o una columna al este y nunca más lejos. Por eso los dos métodos no escriben archivos
idénticos: no los mezcle dentro de un mismo mes. El manifiesto registra `warp_backend`; no forma parte de lo que hace
"distinto" a un tile publicado. `--compare-warp` compone un tile completo (o solo un `--crop`) con ambos, imprime el
tiempo por paso y la proporción de píxeles que difieren por banda, y no sube nada: córralo en un tile real antes de
cambiar el valor por defecto. Corre el tile dos veces, así que el tiempo es aproximadamente el de ambos métodos sumados.
Independientemente del método, una escena cuyo SCL no deja ningún píxel utilizable en una ventana no se lee más, y las
bandas se convierten a reflectancia solo para los píxeles que se escriben; ambos dan la misma salida que antes.
La lectura es el paso más grande una vez que el warp es rápido: los archivos de escena están comprimidos con DEFLATE en
bloques de 1024 x 1024 y cada ventana toca varios, así que `mosaic.py` y `region_mosaic.py` fijan `GDAL_CACHE_MAX` en
una cuarta parte de la RAM (máximo 16 GB) cuando no está definido, para que las ventanas vecinas reutilicen bloques ya
decodificados. Defina `GDAL_CACHE_MAX` usted mismo (por ejemplo `%env GDAL_CACHE_MAX=2048` en Colab) para elegir otro
tamaño. Solo surte efecto si GDAL aún no se ha usado en el proceso, así que reinicie el entorno de Colab después de
reemplazar el zip.
La salida también lista, por tile, en qué se fue el tiempo (`open`, `warp_*` o `map read gather`, `convert`, `score`,
`select`, `write`; segundos sumados entre los hilos de trabajo).

La salida imprime la utilización de CPU (%), la RAM del sistema, la utilización de GPU (%) y la memoria de GPU
usada/total (VRAM) al inicio, cada 10 minutos y al salir. El uso de CPU va de 0 a 100 % entre todos los núcleos,
promediado desde la impresión anterior (una muestra de 0,1 segundos al inicio), y cubre todo el entorno. Las lecturas de
GPU cubren todo el dispositivo. El mosaico usa NumPy/Rasterio en CPU, así que la utilización de GPU puede quedar en 0 %;
un entorno de Colab sin GPU imprime que las métricas de GPU no están disponibles.

Salida por tile: un GeoTIFF Int16 por banda (diez por defecto, más `dayOfYear`), como reflectancia x 10000 (escala
0,0001 en las etiquetas del archivo, así que los lectores la aplican) y `dayOfYear` (1-366), nodata -32768, DEFLATE con
predictor, en teselas. La malla es EPSG:4326 con un origen fijo y un píxel de 10 m / 111319,49 grados, la misma malla
para todos los tiles, así que los chunks se unen sin desplazamientos. Todas las bandas se escriben a 10 m: `blue green
red nir` son nativas de 10 m, y `rededge1 rededge2 rededge3 nir08 swir1 swir2` (20 m) y SCL se llevan a 10 m con vecino
más cercano, como hace GEE. Cada banda se reproyecta una sola vez, directamente desde la malla de su propia escena, a la
malla nacional. El vecino más cercano repite cada valor de 20 m en su bloque de 2 x 2 píxeles de 10 m, alineado con los
píxeles de 10 m de la misma escena, así que las bandas de una observación siguen co-registradas, no se inventa ningún
valor y los píxeles enmascarados no se mezclan con sus vecinos. El manifiesto lista `native_resolution_m` por banda, y
una prueba verifica que un ráster de 20 m y uno de 10 m con el mismo contenido caen en la malla de forma idéntica. Las
áreas en GEE deben salir de `ee.Image.pixelArea()`.

Los chunks van a `mosaic.output_root/<MÉTODO>/<AAAA_MM>/_month_tiles/image_<país>_fire_sentinel2_<método>_<banda>_<AAAA_MM>_<número de tile>.tif`
más `manifest_<tile>.json` (archivos con sha256 y generación, escenas usadas, parámetros). El número de tile es el
nombre MGRS en dígitos (`17NRG` es `17141807`). La raíz por defecto es
`gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY`.
Para enero de 2026, las tres carpetas hermanas son `MINNBR/2026_01/CHUNKS/` (exportaciones M1, entrada de M2),
`MINNBR/2026_01/COG/` (salida de M2) y `MINNBR/2026_01/_month_tiles/` (mosaicos de tile de este pipeline).
El panel y el ensamblaje regional leen `_month_tiles/`; M2 no lee esta carpeta.
Los archivos escritos antes en `MONITOR_01/.../MONTHLY_PIPELINE/.../CHUNKS/` no se migran automáticamente.
Un tile ya publicado con las mismas escenas y parámetros se salta, así que el mismo comando reanuda una corrida. Si las
escenas o los parámetros cambiaron, el tile se reporta como fallido y no se sobrescribe nada: borre antes sus chunks.
Los reportes van a `mosaic.work_dir/reports/` y a `<raíz>/_logs/`. El panel ensambla estos tiles en mosaicos regionales.

Los mosaicos regionales completos se guardan automáticamente en
`mosaic.output_root/<MÉTODO>/<AAAA_MM>/REGIONS/region_<id>/<resolución>m/<id_de_configuración>/`:
`fire_quality_mosaic.tif`, `fire_quality_mosaic.json` y `manifest.json`.
El ID de configuración incluye la geometría de la región, el CRS, la resolución, las bandas, la versión del algoritmo y
las versiones de los manifiestos de tile de entrada. Estas carpetas están separadas de `_month_tiles`, `CHUNKS` de M1 y
`COG` de M2.
La preparación reutiliza un mosaico local que coincida; si no, restaura un archivo GCS completo que coincida; si no,
construye y sube uno nuevo. Las restauraciones verifican generaciones de objetos, hashes SHA256 y metadatos del ráster
antes de instalar los archivos locales. Cada archivo publica su manifiesto al final y nunca sobrescribe contenido
distinto existente. Si falla una subida, el mosaico local sigue siendo utilizable y se muestra una advertencia; al
abrirlo de nuevo se reintenta la subida. Los mosaicos locales hechos antes de esta función de archivo se reconstruyen
una vez para establecer su identidad de geometría y entrada.

Velocidad: en una máquina de 10 núcleos, un tile con una escena toma unos 30 s (el costo crece con el número de
escenas, sobre todo por decodificar y reproyectar las bandas). `mosaic.workers = 0` usa todos los núcleos. Tamaño: unos
690 MB por tile y conjunto de escenas.

### Una región para el canvas de entrenamiento

`region_mosaic.py` recorta una región de monitoreo de los compuestos de tile y la escribe con el formato que lee
`workflow.training_canvas` del notebook de sentinel2 (reflectancia float32, bandas `red nir swir1 swir2 NDVI NBR nbr
month time scene_index` y un `.json` al lado), de modo que las muestras y la clasificación corren sobre este mosaico sin
cambios en ese código:

    %run /content/s2_gcs_pipeline/scripts/region_mosaic.py --month 2026-01 --region-id 7 --build-missing

Lee las regiones (`mosaic.regions` de la configuración, o `--regions` con un ZIP con shapefile, un GeoPackage o un id de
archivo de Drive; `--drive-auth` para los privados) y encuentra los tiles que se traslapan con la región a partir de los
límites de los tiles mensuales publicados (`--tiles-index` usa un índice de tiles). Las huellas de las adquisiciones
pueden identificar tiles adicionales sin construir cuando están disponibles. Compone los que faltan en GCS cuando se da
`--build-missing`, descarga sus chunks y escribe
`<out-dir>/region_<id>/fire_composite_<inicio>_<fin>/fire_quality_mosaic.tif` a `--resolution-m` (20 por defecto) en la
zona UTM de la región (`--crs` para elegir otra). Donde los tiles se traslapan, cada píxel viene del tile con el menor
NBR. El `MOSAIC_PATH` impreso va a `workflow.training_canvas(PARAMETERS, mosaic_path=MOSAIC_PATH, ...)`.
`--bands blue green rededge1 rededge2 rededge3 nir08` (cualquiera de ellas) agrega esas bandas como predictores; los
tiles deben haberse construido con ellas (`mosaic.bands`); de lo contrario el comando indica qué tiles reconstruir. La
resolución de la región (`--resolution-m`, 20 m por defecto) también es vecino más cercano, así que todas las bandas de
un píxel vienen de la misma observación y del mismo día.
`scene_index` queda vacío porque el compuesto mensual no conserva de qué escena viene cada píxel.

### Panel en el notebook

`panel.py` muestra un panel (ipywidgets, Colab) en lugar de la línea de comandos: elija la región, el año y el mes entre
lo que hay en GCS (cada mes muestra cuántos compuestos de tile existen, y el número de escenas cuando se conoce), la
resolución, las bandas extra y el CRS. Los mosaicos de tile existentes en `_month_tiles/` aportan sus propias extensiones;
el panel no exige trasladar `SINGLE_MOSAICS/` ni descargar adquisiciones originales para abrirlos.
El texto bajo los controles indica qué tiles necesita la región, qué compuestos faltan y si el archivo de la región está
listo. Hay dos botones de acción: *Actualizar datos* y *Preparar y abrir mapa*. El segundo compone los tiles que faltan
(si la casilla está marcada), prepara la región y abre el mapa de dibujo y clasificación. Un archivo de región que
coincida se reutiliza. El progreso aparece en una línea de estado y una barra de progreso; los diagnósticos ventana por
ventana se guardan en `panel.lines`, sin imprimirlos en la celda. Un temporizador aparte muestra el tiempo de
preparación transcurrido, incluidas descargas y compresión, y deja visible la duración final, incluido el guardado en
GCS. Al reabrir un mosaico local que coincide, el tiempo se rotula como verificación de reutilización; al restaurar
desde GCS se muestra la duración de la descarga.
Todos los controles de selección se deshabilitan durante la preparación. El mapa arranca centrado en la región elegida y
se ajusta a sus límites una vez que la salida del notebook es visible, sin reiniciar los desplazamientos o zoom
posteriores.

    %run /content/s2_gcs_pipeline/scripts/panel.py

El ZIP incluye el canvas de dibujo y clasificación con Folium ya existente, así que esto también funciona en el notebook
independiente `FuegoMonitor_test.ipynb`, sin definir `workflow` ni `PARAMETERS`. El mapa lee teselas ráster bajo
demanda en lugar de cargar todo el mosaico regional en RAM. El panel monta Google Drive y usa
`/content/drive/MyDrive/FuegoMonitor` por defecto, o el `DRIVE_ROOT` del notebook (`--drive-root` lo reemplaza).
Las muestras se guardan automáticamente en `samples/`, los modelos en `models/` y las clasificaciones completas en
`classification/`. Los mosaicos regionales se archivan en GCS y se restauran en Colab para mostrar el mapa y clasificar;
los intermedios de procesamiento quedan en el disco local de Colab.
El canvas puede dibujar y guardar muestras, y entrenar y aplicar clasificadores.
En *1. Muestras*, los selectores de color *No fuego* y *Fuego* actualizan de inmediato las muestras existentes y las
recién dibujadas, incluidos los puntos. Por defecto son azul para no fuego y rojo para fuego. El almacenamiento del
navegador recuerda la paleta cuando lo permite; cambiar los colores no cambia las etiquetas de las muestras ni los
resultados de la clasificación.
Cuando termina una clasificación, *Guardar resultado en Drive y GEE* guarda sus artefactos en Drive e inicia la
ingestión en GEE. El proyecto de GEE es por defecto `gcs.project` (`mapbiomas-fire-485203` en la configuración
suministrada). El destino regional es por defecto
`projects/mapbiomas-colombia/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_CLASSIFICATIONS/REGIONAL`,
siguiendo la jerarquía de `M6_publisher.upload_to_gee` (M5 escribe sus salidas intermedias en GCS).
Cada modelo recibe una ImageCollection con el nombre de su archivo de modelo, que contiene imágenes llamadas
`<region_id>_<AAAA_MM>_<hash_de_contenido>`. El hash conserva los resultados anteriores al reentrenar.
Ambos campos se pueden editar bajo el botón, con reemplazo mediante `GEE_PROJECT` / `GEE_ASSET_FOLDER` en el notebook o
`--gee-project` / `--gee-folder`. El reemplazo de la carpeta es el padre de las colecciones de modelos.
No se sube nada a GEE solo por abrir el panel o clasificar.
La autorización de GEE se pide en el primer guardado cuando hace falta. La clasificación se deja en GCS en
`mosaic.output_root/_classification_uploads/` y luego se ingesta con pirámides MODE y 255 enmascarado como sin datos.
El botón informa el estado de la ingestión: pendiente/en ejecución/completada/fallida. Un JSON de publicación en Drive
registra el asset, la tarea, el hash de origen y las ubicaciones de los archivos, incluso después de una desconexión.
Los datos idénticos ya publicados se reutilizan; los assets distintos nunca se sobrescriben. Las muestras y las
etiquetas del clasificador siguen siendo 0 = no fuego y 1 = fuego.
Si `workflow`, `PARAMETERS` y `RF_PARAMETERS` ya existen, el panel los usa. Cada canvas recibe la región y el mes
elegidos en el panel. El adaptador independiente maneja la fecha final exclusiva en los metadatos del mosaico mensual.
*Actualizar datos* vuelve a leer GCS cuando aparecen escenas o compuestos nuevos. Desde Python:
`from panel import show_panel; show_panel(workflow=workflow, parameters=PARAMETERS, rf_parameters=RF_PARAMETERS)`.
Los pasos largos corren dentro del manejador del clic, así que el notebook queda ocupado hasta que terminen; interrumpa
la celda para detenerlos.

Reconstruya el ZIP de subida con `python package.py`. El canvas de entrenamiento va dentro del ZIP como
`s2gcs/_canvas_core.py`, que es la fuente de ese código en esta carpeta.

Prueba local con escenas en disco (sin GCS): `python scripts/mosaic.py --month 2026-01 --local-scenes DIR1 DIR2 --out-dir SALIDA`,
y `--crop FILA COL TAMAÑO` para una ventana del tile.

## Estructura

| Archivo | Contenido |
|---|---|
| `monitor.py`, `monitor.toml` | corrida automática de un mes (escenas, modelo, clasificación, GCS y GEE) |
| `package.py` | arma el ZIP para Colab |
| `config/config.toml` | configuración |
| `config/config.local.toml` | configuración con rutas locales |
| `config/colombia_tiles.txt` | lista de tiles por defecto |
| `config/colombia_tiles.geojson` | malla de tiles de Colombia |
| `scripts/run.py` | entrada de línea de comandos |
| `scripts/audit.py` | resumen del archivo en GCS |
| `scripts/migrate_mosaics.py` | copia mosaicos de tile antiguos al archivo nuevo y actualiza manifiestos; conserva los originales |
| `scripts/masks.py` | máscaras de nubes para una escena |
| `scripts/masks_batch.py` | máscaras para una lista de escenas con tiempos |
| `scripts/mosaic.py` | compuesto mensual por tile, chunks a GCS |
| `scripts/region_mosaic.py` | una región recortada de los compuestos, para el canvas de entrenamiento |
| `scripts/panel.py` | panel del notebook: región, mes, mosaico y canvas |
| `notebooks/` | notebooks de Colab (`FuegoMonitor_RF.ipynb`) |
| `docs/` | documentación adicional |
| `gee/` | scripts de Google Earth Engine (muestras y exportación de mosaicos) |
| `s2gcs/config.py` | lectura y validación de la configuración |
| `s2gcs/stac.py` | búsqueda en el catálogo, emparejamiento de ítems, calibración |
| `s2gcs/download.py` | descarga paralela de archivos con reintentos |
| `s2gcs/gcs.py` | rutas de GCS, verificación del archivo, subida |
| `s2gcs/scene_job.py` | una escena: descarga, subida, limpieza |
| `s2gcs/batch.py` | cola de escenas, reanudación, progreso |
| `s2gcs/audit.py` | escaneo del archivo y reporte |
| `s2gcs/reports.py` | registro de eventos, CSV, resumen de tiempos, copias en GCS |
| `s2gcs/preview.py` | cuadrícula opcional original/SCL |
| `s2gcs/app.py` | una corrida completa |
| `s2gcs/fire_rf.py` | entrenamiento y aplicación del Random Forest de fuego |
| `s2gcs/daily_classify.py` | clasificación de escenas diarias |
| `s2gcs/masks/` | métodos de máscara, salidas, figura, obtención de escenas desde GCS |
| `s2gcs/mosaic/` | malla nacional, compuesto, archivos de chunks, publicación y lote mensual |
| `validation/` | verificación de entradas de los modelos y sus resultados |

## Salida

`output_dir/download_runs/<run_id>/` contiene `download_log.jsonl`, `download_summary.csv`,
`batch_state.json` y `upload_test_results.json`. Los mismos archivos se copian a
`GCS_ROOT/_logs/<run_id>/`, como máximo cada `report_every_s` segundos.

## Pruebas

    python -m unittest discover -s tests

Usan almacenamiento simulado y un servidor HTTP local. Necesitan `google-cloud-storage`;
las pruebas de ráster necesitan `rasterio` y se saltan si no está instalado.

## Ejecutar en local (Windows o Linux)

Preparación única, desde esta carpeta:

    uv sync
    uv sync --extra masks        # solo para máscaras de nubes, torch en CPU o CUDA
    gcloud auth application-default login

`config.local.toml` es `config.toml` con rutas locales (`work/...`) y sin `pip install` automático.
Ejecute con él en lugar del archivo de Colab:

    uv run python scripts/run.py --config config/config.local.toml
    uv run python scripts/audit.py --config config/config.local.toml
    uv run python scripts/mosaic.py --config config/config.local.toml --month 2026-01
    uv run python scripts/masks_batch.py --config config/config.local.toml --work-dir work/mask_scenes --random 5

`masks.py --work-dir` y `region_mosaic.py --out-dir` usan `/content/...` por defecto; pase una ruta local.
`panel.py` y el acceso a Drive solo funcionan en Colab.
