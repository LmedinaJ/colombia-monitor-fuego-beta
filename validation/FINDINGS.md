# Modelos de máscara: verificación de entradas en una escena

Escena `S2C_MSIL2A_20260104T151731_N0511_R125_T18NYG_20260104T182712`, COG de Earth Search, nubosidad del catálogo
29,6 %. Bosque con un río, bruma delgada y algunas nubes brillantes. Corrida en CPU. Recorte = 2040 x 2040 píxeles
en la fila 6000, columna 6000. Scripts: `validate_models.py`, `compare_tilings.py`. Números crudos en `results/`.

Aquí no hay verdad de campo. Las verificaciones muestran que las entradas coinciden con lo que documenta cada modelo y
cuánto se mueve el resultado al cambiar la entrada o el teselado. No son una medida de exactitud.

## Los datos

| Verificación | Resultado |
|---|---|
| Tipo, sin datos | uint16, nodata 0, ningún píxel en cero en la escena |
| Reflectancia | DN x 0,0001. El percentil 1 de B02 es 0,009, la mediana 0,11 en el recorte, el percentil 99 0,52, el máximo 0,93 |
| Desplazamiento (offset) | 0. Los COG ya traen el offset BOA (`earthsearch:boa_offset_applied`). El `raster:bands` de STAC aún lista -0,1, que sería incorrecto para estos archivos |
| Malla | los 13 archivos comparten una extensión. Las bandas de 10 m, 20 m y 60 m se llevan a 10 m al leerlas |
| SCL | las clases excluidas (0, 1, 3, 8, 9, 10) cubren 29,7 %; el catálogo dice 29,6 % |

## CloudSEN12 L2A (`cloudsen12l2a`)

| Pregunta | Respuesta |
|---|---|
| Bandas y orden | 12 bandas: B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12. El pipeline lee exactamente `model.bands` y rechaza un modelo con otras bandas |
| Valores | reflectancia de 0 a 1. El ejemplo del paquete divide los números digitales por 10000 |
| Resolución | todas las bandas a 10 m. Las de 20 m y 60 m se remuestrean, por defecto con vecino más cercano. Con bilineal da 97,6 % de la misma clase |
| Salida | 0 despejado, 1 nube densa, 2 nube delgada, 3 sombra de nube |
| Tamaño de ventana | **importa**. La red tiene bloques squeeze-and-excitation que promedian sobre toda la entrada, así que el resultado depende de la ventana que se le da |

Tamaño de ventana, mismo recorte:

| Corrida | Nube densa | Sombra de nube | Misma clase que la corrida con ventanas |
|---|---|---|---|
| Una sola pasada sobre 2040 x 2040 | 13,3 % | 5,2 % | 78 % |
| Ventanas de 510 a 1020 con contexto | cerca de 1 % | cerca de 0,1 % a 0,2 % | 96 % entre ellas |

La pasada única marca mucha más nube densa y sombra que los otros dos métodos, así que se usan ventanas cercanas a los
parches de entrenamiento de 512 píxeles.

Teselado, medido en dos recortes que comparten un área pero empiezan en píxeles distintos (misma clase en el área
compartida):

| Teselado | Concordancia | Tiempo para ambos recortes |
|---|---|---|
| Bloques separados de 510 con 60 píxeles de contexto | 93,9 % | 24 s |
| Ventanas traslapadas de 510, paso 330, puntajes promediados | 97,3 % | 38 s |
| Ventanas traslapadas de 510, paso 258, puntajes promediados | 98,7 % | 53 s |
| Ventanas traslapadas de 630, paso 390, puntajes promediados | 96,9 % | 32 s |

Los bloques separados dejan parches de bordes rectos en los límites de bloque
(`results/full_scene_comparison_blocks.png`, `results/seams_zoom.png`). Promediar los puntajes de ventanas traslapadas
los elimina (`results/full_scene_comparison.png`). El valor por defecto es 510 / 330.

Controles, entradas que el modelo no debería recibir (proporción de píxeles con la misma clase que con la entrada
correcta): números digitales 0-10000: 73 %. Offset de -0,1 aplicado encima: 75 %, y el 96 % de los píxeles quedan
despejados. Azul y rojo intercambiados: 94 %. El modelo reacciona poco a algunos errores, así que la concordancia sola
no prueba que las entradas sean correctas. La entrada documentada es la que usa el pipeline.

## OmniCloudMask 1.8.0, modelo versión 4

| Pregunta | Respuesta |
|---|---|
| Bandas | Rojo, Verde, NIR. El cargador propio de Sentinel-2 del paquete usa B04, B03 y **B8A**, con B8A bilineal a 10 m. El script antiguo usaba B08. Ambos dan 99,2 % de la misma clase |
| Valores | cualquier escala. Cada parche se estandariza por banda. Valores crudos y reflectancia dan una salida 100,0 % idéntica |
| Sin datos | valor 0 |
| Parches | 1000 píxeles, traslape 300, manejado dentro del paquete |
| Salida | las mismas cuatro clases |

B8A con vecino más cercano en lugar de bilineal: 99,6 % de la misma clase. Azul en lugar de verde: 94,3 %.

## Entre métodos (recorte)

| Par | Misma decisión despejado / no despejado |
|---|---|
| OmniCloudMask y SCL | 97,5 % |
| CloudSEN12 y OmniCloudMask | 93,3 % |
| CloudSEN12 y SCL | 92,8 % |

Escena completa (10980 x 10980), proporción de píxeles que no están despejados:

| Método | No despejado | Nube densa | Nube delgada | Sombra |
|---|---|---|---|---|
| SCL | 29,7 % | | | |
| CloudSEN12, ventanas mezcladas | 31,4 % | 3,2 % | 27,4 % | 0,8 % |
| CloudSEN12, bloques separados | 31,6 % | | | |
| OmniCloudMask | 29,1 % | 4,9 % | 22,3 % | 1,9 % |

Concordancia despejado / no despejado con OmniCloudMask en la escena: bloques separados 92,0 %, mezcladas 92,9 %.
Tiempo de CPU para la escena completa: SCL 3 s, CloudSEN12 12 min con mezcla (8 min con bloques separados),
OmniCloudMask 11 min.

## Notas

- Los pesos de CloudSEN12 son CC BY-NC 4.0, no comerciales.
- Una escena, sobre todo bruma delgada sobre bosque. No se cubren otras condiciones (montañas, nieve, agua, nube
  convectiva densa).
