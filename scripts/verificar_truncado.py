"""Verifica que las bandas de una escena diaria, truncadas como el byte x0,01 de M1, dan los mismos enteros que las muestras de GEE.

Colab (con acceso de lectura a GCS; el repo ya clonado en /content/s2_gcs_pipeline):
  %run /content/s2_gcs_pipeline/scripts/verificar_truncado.py --csv /content/drive/MyDrive/FuegoMonitor/samples_gee_deltas/samples_minnbr_0001_20261116_r01_arco_macarena_caguan_2025_02.csv
  %run /content/s2_gcs_pipeline/scripts/verificar_truncado.py --csv ... --puntos 500 --semilla 1
O pegado en una celda, con CSV_PATH = "/content/drive/MyDrive/FuegoMonitor/samples_gee_deltas/<archivo>.csv" escrito antes del código.

Para cada punto del CSV (v3) toma lon, lat y las bandas *_qualityNBR; lee el dayOfYear del COG mensual de M1 en ese punto,
abre la escena diaria de ese tile y día, trunca sus bandas y compara. Si las escenas están bien identificadas, el truncado
(floor) debe dar casi 100 % de coincidencia; el redondeo normal da bastante menos. Solo lee, no escribe nada.
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/s2_gcs_pipeline")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.config import ConfigError, load_settings, split_gcs_root  # noqa: E402

QUALITY = {"green": "green_qualityNBR", "red": "red_qualityNBR", "nir": "nir_qualityNBR",
           "swir1": "swir1_qualityNBR", "swir2": "swir2_qualityNBR"}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "config" / "config.toml"))
    parser.add_argument("--csv", required=True, help="CSV de muestras v3 exportado por 03_samples_fromMosaic.js")
    parser.add_argument("--puntos", type=int, default=200, help="cuántos puntos del CSV revisar")
    parser.add_argument("--semilla", type=int, default=0, help="semilla para elegir los puntos")
    parser.add_argument("--metodo", default="MINNBR", help="carpeta del mosaico mensual (MINNBR o MEDIAN)")
    parser.add_argument("--raiz-escenas", help="gs://... de las escenas diarias; por defecto gcs.root")
    parser.add_argument("--raiz-mosaicos", help="gs://... MONTHLY de los mosaicos mensuales; por defecto mosaic.output_root")
    parser.add_argument("--tolerancia-dias", type=int, default=1, help="diferencia máxima entre el dayOfYear y el día de la escena")
    parser.add_argument("--peores", type=int, default=10, help="cuántos puntos que no coinciden mostrar")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        print(f"Configuración inválida: {exc}", file=sys.stderr)
        raise SystemExit(2)
    from s2gcs.deps import ensure_gcs_client
    ensure_gcs_client()

    import numpy as np
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    from shapely.geometry import Point
    from s2gcs.gcs import authenticate
    from s2gcs.fire_rf import SENTINEL
    from s2gcs.region_scenes import month_scenes, tile_footprints
    from s2gcs.scene_access import BAND_FILES, SceneArchive, reflectance
    from s2gcs.truncation_check import BANDS, CENTER, ROUNDINGS, SHIFTS_M, candidate_scenes, compare

    table = pd.read_csv(args.csv)
    missing = [c for c in (*QUALITY.values(), "lon", "lat", "period_key") if c not in table]
    if missing:
        raise SystemExit(f"El CSV no tiene las columnas {missing}. Usa un CSV v3 de 03_samples_fromMosaic.js.")
    period = str(table["period_key"].iloc[0])
    month = period.replace("_", "-")
    table = table[(table[list(QUALITY.values())] != SENTINEL).all(axis=1)]
    sample = table.sample(min(args.puntos, len(table)), random_state=args.semilla).reset_index(drop=True)
    print(f"CSV {Path(args.csv).name}: mes {month}, {len(table):,} puntos con las cinco bandas, se revisan {len(sample)}")

    scenes_root = args.raiz_escenas or settings.gcs.root
    mosaics_root = args.raiz_mosaicos or settings.mosaic.output_root
    client = authenticate(settings.gcs.project, read_only=True)
    archive = SceneArchive(client, scenes_root)

    # 1. dayOfYear del mosaico mensual en cada punto
    bucket, base = split_gcs_root(mosaics_root)
    prefix = f"{base}/{args.metodo.upper()}/{period}/COG/" if base else f"{args.metodo.upper()}/{period}/COG/"
    cogs = [b.name for b in client.list_blobs(bucket, prefix=prefix) if re.search(r"dayofyear", b.name, re.I)]
    if not cogs:
        raise SystemExit(f"No hay un COG de dayOfYear en gs://{bucket}/{prefix}")
    points = list(zip(sample["lon"], sample["lat"]))
    with archive.read_env():
        with rasterio.open(f"/vsigs/{bucket}/{cogs[0]}") as src:
            to_cog = Transformer.from_crs(4326, src.crs, always_xy=True)
            doy = np.array([v[0] for v in src.sample([to_cog.transform(x, y) for x, y in points])], dtype="float64")
    print(f"dayOfYear leído de gs://{bucket}/{cogs[0]}")
    sample["doy"] = doy

    # 2. escenas del mes y el tile de cada punto
    scenes = [s for s in month_scenes(client, scenes_root, month) if s["complete"]]
    footprints = tile_footprints(client, scenes_root, scenes)
    print(f"{len(scenes)} escenas completas de {month} en {len({s['tile'] for s in scenes})} tiles")

    # 3. valores de cada candidato en el punto y sus vecinos
    groups = {}                       # escena -> posiciones de los puntos que la tienen como candidata
    for i, (lon, lat, day) in enumerate(zip(sample["lon"], sample["lat"], sample["doy"])):
        if not day > 0:
            continue
        tiles = [t for t, area in footprints.items() if area is not None and area.covers(Point(lon, lat))]
        for scene in candidate_scenes([s for s in scenes if s["tile"] in tiles], day, args.tolerancia_dias):
            groups.setdefault(scene["product"], (scene, []))[1].append(i)
    observed = {}                     # (punto, escena) -> (9, 5) reflectancia x 100 sin truncar
    with archive.read_env():
        for number, (scene, idx) in enumerate(groups.values(), 1):
            calibration = archive.calibration(scene)
            base_path = archive.path(scene)
            values = {band: None for band in BANDS}
            for band in BANDS:
                with rasterio.open(f"{base_path}/{BAND_FILES[band]}.tif") as src:
                    to_scene = Transformer.from_crs(4326, src.crs, always_xy=True)
                    coords = []
                    for i in idx:
                        x, y = to_scene.transform(sample.at[i, "lon"], sample.at[i, "lat"])
                        coords += [(x + dx, y + dy) for dx, dy in SHIFTS_M]
                    dn = np.array([v[0] for v in src.sample(coords)], dtype="float64").reshape(len(idx), len(SHIFTS_M))
                    values[band] = reflectance(dn, calibration[BAND_FILES[band]]).reshape(len(idx), len(SHIFTS_M))
            for k, i in enumerate(idx):
                observed[(i, scene["product"])] = np.stack([values[b][k] for b in BANDS], axis=1)
            print(f"  escena {number}/{len(groups)} {scene['tile']} {scene['day']}: {len(idx)} puntos")

    # 4. el candidato que mejor coincide en cada punto
    expected = sample[[QUALITY[b] for b in BANDS]].to_numpy(dtype="float64")
    cut = ROUNDINGS["truncar (quantize)"]
    best = {}
    for (i, product), obs in observed.items():
        score = int((cut(obs[CENTER]) == expected[i]).sum())
        if i not in best or score > best[i][0]:
            best[i] = (score, product, obs)
    found = sorted(best)
    print(f"\nPuntos con escena candidata: {len(found)} de {len(sample)}")
    if not found:
        raise SystemExit("Ningún punto cayó en una escena del mes: revisa el mes y las raíces.")
    exp = expected[found]
    obs = np.stack([best[i][2] for i in found])

    print("\nCoincidencia de las cinco bandas (la mejor escena candidata de cada punto):")
    out = []
    for name in ROUNDINGS:
        r = compare(exp, obs, name)
        out.append(dict(regla=name, centro=f"{r['center_all']:.1%}", vecindad_3x3=f"{r['neighborhood_all']:.1%}",
                        **{b: f"{v:.1%}" for b, v in r["per_band"].items()}, diferencia_max=r["max_abs_diff"]))
    print(pd.DataFrame(out).to_string(index=False))

    r = compare(exp, obs)
    flag = r["center_all"] >= 0.95
    print(f"\n{'OK' if flag else 'REVISAR'}: truncar coincide en el centro en {r['center_all']:.1%} de los puntos "
          f"({r['neighborhood_all']:.1%} mirando los 9 píxeles vecinos).")
    if not flag:
        print("Si la vecindad coincide mucho más que el centro, es un desfase de un píxel entre las mallas. Si 'redondear' "
              "coincide más que 'truncar', el byte de GEE redondea y hay que cambiar quantize.")
    bad = [i for i in found if (cut(best[i][2][CENTER]) != expected[i]).any()][:args.peores]
    if bad:
        print("\nPrimeros puntos que no coinciden en el centro (CSV vs escena truncada):")
        for i in bad:
            print(f"  lon {sample.at[i, 'lon']:.5f} lat {sample.at[i, 'lat']:.5f} doy {int(sample.at[i, 'doy'])} "
                  f"{best[i][1][:40]}  CSV {expected[i].astype(int).tolist()}  escena {cut(best[i][2][CENTER]).astype(int).tolist()}")
    return r


if __name__ == "__main__":
    # Pegado en una celda no hay __file__ ni argumentos: toma la ruta de CSV_PATH, definida arriba en la misma celda
    pasted = ["--csv", CSV_PATH] if "CSV_PATH" in globals() else []
    main(None if "__file__" in globals() else pasted)
