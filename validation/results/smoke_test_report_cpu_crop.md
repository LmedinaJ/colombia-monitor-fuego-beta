# Máscaras: prueba de tiempos

- Equipo: sin GPU · 10 CPU · ? GB RAM · torch 2.14.1
- Escenas: 1 correctas de 1 · métodos: scl, cloudsen12, omnicloudmask
- Carga de modelos (una vez, no incluida abajo): cloudsen12 4.8 s, omnicloudmask 0.9 s
- Tiempo total del lote: 0.5 min

## Tiempo por escena (segundos)

| # | Escena | GCS | MB/s | SCL | CloudSEN12 | OmniCloudMask | Figura | Total |
|---|---|---|---|---|---|---|---|---|
| 1 | S2C_MSIL2A_20260104T151731_N0511_R125_T18NYG_20260104T182712 | 0.0 |  | 0.0 | 7.1 | 18.1 | 1.4 | 26.7 |
| | **Suma** | 0.0 |  | 0.0 | 7.1 | 18.1 | 1.4 | 26.7 |
| | **Media** | 0.0 |  | 0.0 | 7.1 | 18.1 | 1.4 | 26.7 |

## Dentro de cada método (segundos, media por escena)

| Método | Lectura de bandas | Modelo | Mezcla | Escritura |
|---|---|---|---|---|
| SCL | 0.0 |  |  | 0.0 |
| CloudSEN12 | 2.1 | 4.9 | 0.0 | 0.0 |
| OmniCloudMask | 0.2 | 17.9 |  | 0.0 |

## Nubes y sombras (% de píxeles no claros)

| Escena | SCL | CloudSEN12 | OmniCloudMask |
|---|---|---|---|
| S2C_MSIL2A_20260104T151731_N0511_R125_T18NYG_20260104T182712 | 0.0 | 0.6 | 0.5 |

## Figuras

- S2C_MSIL2A_20260104T151731_N0511_R125_T18NYG_20260104T182712: `/private/tmp/claude-501/-Users-lujem-Documents-GAIA-Scripts-MBCOLOMBIA-GITHUB/98b918fc-42bd-456e-a20a-4ba5ab9bc3d8/scratchpad/batch_smoke/S2C_MSIL2A_20260104T151731_N0511_R125_T18NYG_20260104T182712/masks_comparison.png`
