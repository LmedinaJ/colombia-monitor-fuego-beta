# Imágenes diarias Sentinel-2

Parte del [README principal](../README.md) del monitor de fuego de Colombia. Referencia completa de los scripts:
[REFERENCIA_ESCENAS_MOSAICOS.md](REFERENCIA_ESCENAS_MOSAICOS.md).

Tres scripts:

- `scripts/run.py`: descarga las escenas.
- `scripts/audit.py`: revisa lo que hay en GCS.
- `scripts/mosaic.py`: arma mosaicos mensuales por tile.

Todos leen `config/config.toml`, y los parámetros de la línea de comandos lo reemplazan.

## Fuente

- **Earth Search** (por defecto): catálogo STAC de Element 84 en AWS. Sin cuenta.
- **Planetary Computer**: catálogo STAC de Microsoft. Sin cuenta.

Se elige con `search.sources` en `config/config.toml`. Solo están estas dos. Otro catálogo STAC se agrega en
`s2gcs/stac.py`. Una fuente que no sea STAC necesita código nuevo.

## Lenguaje y librerías

Python 3.10 a 3.12. Librerías: `pystac-client` (catálogo), `requests` (descarga), `rasterio` (rasters),
`google-cloud-storage` (subida a GCS).

## run.py: descargar escenas

1. Busca las escenas del rango de fechas en los tiles de `config/colombia_tiles.txt`.
2. Salta las que ya están completas en GCS.
3. Descarga los 13 archivos de cada escena (12 bandas y `SCL`).
4. Los sube a GCS con su `manifest.json`.
5. Borra los archivos locales.

```
%run /content/s2_gcs_pipeline/scripts/run.py --start-date 2026-01-01 --end-date 2026-02-01
```

| Parámetro | Qué hace |
|---|---|
| `--start-date`, `--end-date` | rango de fechas (el final no se incluye) |
| `--sources` | `earth-search`, `planetary-computer` |
| `--tiles`, `--tiles-file` | tiles a descargar (por defecto `config/colombia_tiles.txt`) |
| `--all-scenes`, `--max-scenes` | todas las escenas, o solo un número |
| `--scene-workers` | escenas a la vez |
| `--download-workers` | archivos a la vez por escena |
| `--upload-workers`, `--chunk-mib` | subida a GCS |
| `--save-to-gcs` | subir o no a GCS |
| `--cleanup` | borrar o no los archivos locales |
| `--output-dir` | carpeta local temporal |

## audit.py: revisar GCS

Solo lee. Cuenta escenas, archivos por escena, problemas, meses y tamaños. Una escena completa tiene 14 archivos.

```
%run /content/s2_gcs_pipeline/scripts/audit.py --start-date 2026-01-01 --end-date 2026-02-01 --days
```

| Parámetro | Qué hace |
|---|---|
| `--start-date`, `--end-date` | rango de fechas |
| `--tiles` | solo estos tiles |
| `--days` | tabla de los días con problemas (`--all-days` lista todos) |
| `--verify` | compara cada escena con su manifiesto (tamaño y hash) |
| `--vs-catalog` | compara con las escenas que lista el catálogo |
| `--problems` | cuántas escenas con problemas listar |

## mosaic.py: mosaicos mensuales por tile

Para cada tile arma un mosaico del mes con las escenas de GCS. Por pixel deja la observación con menor NBR
(`minnbr`) o la mediana (`median`). Los pixeles con nube (`SCL` 8 y 9) no entran. Si el tile ya está publicado, lo salta.

```
%run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01
%run /content/s2_gcs_pipeline/scripts/mosaic.py --month 2026-01 --tiles 18NWF 18NWG --method median
```

| Parámetro | Qué hace |
|---|---|
| `--month` | mes, `YYYY-MM` (obligatorio) |
| `--tiles` | solo estos tiles (por defecto todos los del mes) |
| `--method` | `minnbr` o `median` |
| `--mask-classes` | clases de `SCL` que se dejan fuera (por defecto 8 9) |
| `--bands` | bandas a escribir, o `all` y `core` |
| `--workers` | ventanas a la vez |

Salida por tile: un GeoTIFF por banda, más `dayOfYear`. Reflectancia x 10000 en Int16, malla EPSG:4326 a 10 m,
igual para todos los tiles.

## Dónde se guardan

Escenas diarias:

```
gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/SINGLE_MOSAICS/
  <tile>/<YYYY-MM-DD>/<source>/L2A/<product_id>/
      B01.tif ... B12.tif, SCL.tif
      manifest.json
```

Mosaicos por tile:

```
gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/LIBRARY_IMAGES/SENTINEL2/MONTHLY/
  <METODO>/<YYYY_MM>/_month_tiles/
```

Los archivos temporales y los registros de `scripts/run.py` van en `run.output_dir` (`/content/sentinel2_source_comparison`
en Colab).
