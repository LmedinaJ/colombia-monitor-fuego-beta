"""Random forest de fuego y no fuego, entrenado con las tablas de muestras minnbr de GEE."""
from __future__ import annotations

import re

import numpy as np

from .month_stats import MONTH_FEATURES
from .month_windows import WINDOW_FEATURES
from .units import DEFAULT_PIXEL_M

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
FEATURES = BANDS + ("ndvi", "nbr")
SCENE_FEATURES = FEATURES + ("ndmi", "nbr2", "awei", "bai", "mirbi")   # lo que da una escena, a partir de sus seis bandas
# Columnas de las tablas v2 y v3 de 03_samples_fromMosaic.js -> la variable de una escena que es lo mismo
BAND_ALIASES = {"red_qualityNBR": "red", "nir_qualityNBR": "nir", "swir1_qualityNBR": "swir1",
                "swir2_qualityNBR": "swir2", "green_qualityNBR": "green"}
INDEX_ALIASES = {"NDMI_qualityNBR": "ndmi", "NBR_min": "nbr"}   # se calculan con las bandas, así que solo se renombran si están
_BANDS_V3 = ("green", "red", "nir", "swir1", "swir2")             # el CSV v3 no trae blue
_PRESETS = {   # conjuntos de la tabla v2 de 03_samples_fromMosaic.js que ofrece el panel
    "Las 6": ("red_qualityNBR", "nir_qualityNBR", "swir1_qualityNBR", "swir2_qualityNBR",
              "NDVI_mediana_anterior", "NBR_min_anterior"),
    "Las 13": ("nir_qualityNBR", "NBR_min_anterior", "NDMI_qualityNBR", "green_qualityNBR", "NBR_min", "NBR2_min",
               "AWEInsh_min", "BAI_max", "NDVI_12m_pre", "NBR_12m_pre", "MIRBI_12m_pre", "MIRBI_3m_pre", "NBR_3m_pre"),
}
# cada preset lleva los nombres de la tabla y los renombrados; el panel toma los que existan en los archivos elegidos
BAND_SETS = {name: tuple(dict.fromkeys([*cols, *({**BAND_ALIASES, **INDEX_ALIASES}.get(c, c) for c in cols)]))
             for name, cols in _PRESETS.items()}


def preset_missing(name: str, names) -> list[str]:
    """Las columnas de un conjunto (Las 13, Las 6) que no están entre names, ni con su nombre de la tabla ni renombradas.
    Con el CSV v3, por ejemplo, NBR_min_anterior y NDVI_mediana_anterior no se exportan (sí el v4)."""
    aliases = {**BAND_ALIASES, **INDEX_ALIASES}
    return [column for column in _PRESETS.get(name, ()) if column not in names and aliases.get(column, column) not in names]


# Las bandas de la lista del proyecto, en su orden y con qué es cada una. Es lo que se ve en el panel de entrenamiento
FEATURE_HELP = {
    "red_qualityNBR": "Rojo, el día del fuego",
    "nir_qualityNBR": "Infrarrojo cercano (NIR), el día del fuego: la vegetación sana lo refleja; lo quemado, no",
    "swir1_qualityNBR": "Infrarrojo de onda corta 1 (SWIR1), el día del fuego",
    "swir2_qualityNBR": "Infrarrojo de onda corta 2 (SWIR2), el día del fuego: sube en lo quemado",
    "NDVI_mediana_anterior": "Verdor típico del año calendario anterior (mediana del NDVI de sus 12 mosaicos mensuales)",
    "NBR_min_anterior": "NBR más bajo del año calendario anterior (de sus 12 mosaicos mensuales): si el sitio ya se había quemado",
    "NDMI_qualityNBR": "Humedad de la vegetación, el día del fuego: (NIR − SWIR1) ÷ (NIR + SWIR1)",
    "green_qualityNBR": "Verde, el día del fuego",
    "NBR_min": "NBR más bajo del mes: (NIR − SWIR2) ÷ (NIR + SWIR2)",
    "NBR2_min": "NBR2 más bajo del mes: contrasta los dos infrarrojos de onda corta",
    "AWEInsh_min": "Índice de agua (AWEI) más bajo del mes: ayuda a no confundir quemado con agua",
    "BAI_max": "Índice de área quemada (BAI) más alto del mes",
    "NDVI_12m_pre": "Verdor en los 12 meses antes del fuego (mediana)",
    "NBR_12m_pre": "NBR en los 12 meses antes del fuego (mediana)",
    "MIRBI_12m_pre": "MIRBI, índice de quema del infrarrojo medio, en los 12 meses antes (mediana)",
    "MIRBI_3m_pre": "MIRBI en los 3 meses antes (mediana)",
    "NBR_3m_pre": "NBR en los 3 meses antes (mediana)",
    # lo que una escena da además, calculado desde sus bandas
    "blue": "Azul de la escena",
    "ndvi": "NDVI calculado desde las bandas: (NIR − Rojo) ÷ (NIR + Rojo)",
    "nbr2": "NBR2 calculado desde las bandas: (SWIR1 − SWIR2) ÷ (SWIR1 + SWIR2)",
    "awei": "AWEInsh calculado desde las bandas: 4(Verde − SWIR1) − (0,25 NIR + 2,75 SWIR2)",
    "bai": "BAI calculado desde las bandas: 1 ÷ ((0,1 − Rojo)² + (0,06 − NIR)²)",
    "mirbi": "MIRBI calculado desde las bandas: 10 SWIR2 − 9,8 SWIR1 + 2",
}


def panel_name(feature: str, raw_columns) -> str:
    """El nombre de la lista del proyecto para una variable: red_qualityNBR para red, NBR_min para nbr, etc., si el CSV trae
    esa columna (rename_columns la renombró); si no, el mismo nombre."""
    for old, new in {**BAND_ALIASES, **INDEX_ALIASES}.items():
        if new == feature and old in raw_columns:
            return old
    return feature


def panel_order(display_name: str) -> int:
    """Posición en la lista del proyecto; lo que no está en ella va después."""
    keys = list(FEATURE_HELP)
    return keys.index(display_name) if display_name in keys else len(keys)


def rename_columns(frame):
    """Si la tabla trae las cinco bandas *_qualityNBR, las renombra a las bandas de una escena (green, red, nir, swir1,
    swir2) y también NDMI_qualityNBR a ndmi y NBR_min a nbr. Con las bandas incompletas no toca nada, porque solo con
    ellas se pueden calcular las variables de escena. No pisa una columna que ya existe."""
    bands = {old: new for old, new in BAND_ALIASES.items() if old in frame.columns and new not in frame.columns}
    if not all(band in frame.columns or band in bands.values() for band in _BANDS_V3):
        return frame
    rename = dict(bands)
    rename.update({old: new for old, new in INDEX_ALIASES.items() if old in frame.columns and new not in frame.columns})
    return frame.rename(columns=rename)


def _bands_in(columns) -> tuple:
    """Las bandas de escena que hay en la tabla: las seis, o las cinco sin blue (CSV v3). Vacío si faltan."""
    if all(band in columns for band in BANDS):
        return BANDS
    return _BANDS_V3 if all(band in columns for band in _BANDS_V3) else ()


SENTINEL = -9999     # valor que 03_samples_fromMosaic.js escribe donde un mes no tiene píxel despejado
MISSING = -999.0     # en qué se convierten los valores faltantes de rezago / delta en la matriz del modelo


def _scene_values(blue, green, red, nir, swir1, swir2) -> dict:
    """Cada variable de SCENE_FEATURES como arreglo float32, a partir de las seis bandas (reflectancia x 100). NaN donde un
    índice no se puede calcular. Los índices con constantes (AWEInsh, BAI, MIRBI) usan reflectancia de 0 a 1."""
    if blue is None:
        blue = np.full(np.shape(red), np.nan, dtype="float32")
    b, g, r, n, s1, s2 = (np.asarray(v, dtype="float32") for v in (blue, green, red, nir, swir1, swir2))
    with np.errstate(divide="ignore", invalid="ignore"):
        values = dict(blue=b, green=g, red=r, nir=n, swir1=s1, swir2=s2,
                      ndvi=(n - r) / (n + r), nbr=(n - s2) / (n + s2),
                      ndmi=(n - s1) / (n + s1), nbr2=(s1 - s2) / (s1 + s2))
        g1, r1, n1, s11, s21 = (v / 100 for v in (g, r, n, s1, s2))
        values["awei"] = 4 * (g1 - s11) - (0.25 * n1 + 2.75 * s21)
        values["bai"] = 1 / ((0.1 - r1) ** 2 + (0.06 - n1) ** 2)
        values["mirbi"] = 10 * s21 - 9.8 * s11 + 2
    return values


def _raw_features(blue, green, red, nir, swir1, swir2):
    """Matriz float32 (n, 8), NaN donde falta un valor o no se puede calcular un índice."""
    values = _scene_values(blue, green, red, nir, swir1, swir2)
    return np.stack([values[name] for name in FEATURES], axis=1)


def scene_matrix(names, extra=None, **bands):
    """Matriz float32 (n, len(names)) de SCENE_FEATURES, en ese orden, con 0 donde un índice no se puede calcular.
    Las bandas son blue, green, red, nir, swir1 y swir2 en reflectancia x 100. extra trae las variables mensuales
    (MONTH_FEATURES y WINDOW_FEATURES) ya calculadas, que donde faltan valen MISSING como en el entrenamiento. El entrenamiento y la
    clasificación diaria arman con ella las columnas del modelo."""
    values = _scene_values(**bands)
    columns = []
    for name in names:
        if extra and name in extra:
            columns.append(np.nan_to_num(extra[name], nan=MISSING, posinf=MISSING, neginf=MISSING))
        else:
            columns.append(np.nan_to_num(values[name], nan=0.0, posinf=0.0, neginf=0.0))
    return np.stack(columns, axis=1).astype("float32")


def features_from_bands(blue, green, red, nir, swir1, swir2):
    """Matriz float32 (n, 8): las seis bandas (reflectancia x 100), NDVI y NBR."""
    return scene_matrix(FEATURES, blue=blue, green=green, red=red, nir=nir, swir1=swir1, swir2=swir2)


def unsupported_features(bundle) -> list[str]:
    """Las columnas del modelo que la clasificación diaria no sabe calcular. NBR2_min, AWEInsh_min y BAI_max sí, con las
    escenas del mes (month_stats), y las ventanas (*_12m_pre, *_3m_pre, NBR_min_anterior y NDVI_mediana_anterior) con los mosaicos mensuales de GCS (month_windows)."""
    known = SCENE_FEATURES + MONTH_FEATURES + WINDOW_FEATURES
    return [name for name in (bundle.get("features") or FEATURES) if name not in known]


def lags_in(columns) -> list[int]:
    """Meses anteriores al mes de la muestra que tienen las seis bandas en la tabla (columnas blue_m1, ..., swir2_m1)."""
    found = {int(m.group(1)) for c in columns if (m := re.fullmatch(r"blue_m(\d+)", c))}
    return sorted(lag for lag in found if all(f"{band}_m{lag}" in columns for band in BANDS))


def feature_names(lags=(), lag_bands: bool = False, features=None) -> tuple:
    """Columnas del modelo: las variables del mes de la muestra (features, las 8 de FEATURES si es None) y luego, para cada rezago,
    las diferencias mes de la muestra - mes del rezago (d_*_mN) y, con lag_bands, los valores del mes del rezago (*_mN).
    Las columnas de rezago solo existen para las variables que da una escena (SCENE_FEATURES)."""
    base = tuple(features) if features else FEATURES
    lagged = [f for f in base if f in SCENE_FEATURES]
    names = list(base)
    for lag in lags:
        names += [f"d_{f}_m{lag}" for f in lagged]
        if lag_bands:
            names += [f"{f}_m{lag}" for f in lagged]
    return tuple(names)


def csv_lags(path) -> list[int]:
    """Rezagos que tiene un CSV de muestras (solo se lee el encabezado)."""
    import pandas as pd
    return lags_in(list(pd.read_csv(path, nrows=0).columns))


NOT_FEATURES = {"fire", "lon", "lat", "nbr", "year", "month", "region", "scale_m", "cs_threshold", "sample_id",
                "version", "sample_updated", "created_at", "comment"}   # "nbr" es el puntaje 1000 * (1 - NBR) de la tabla antigua
_LAG_COLUMN = re.compile(r"_m\d+$")


def selectable_features(frame) -> list[str]:
    """Lo que se puede elegir para entrenar de una tabla de muestras (o sus primeras filas): con las seis bandas, todo lo que da
    una escena (SCENE_FEATURES) y luego las otras columnas numéricas (NBR_min, AWEInsh_min, ...). Las columnas de rezago
    se eligen con los meses previos, no aquí."""
    frame = rename_columns(frame)
    bands = _bands_in(frame.columns)
    names = [n for n in SCENE_FEATURES if n != "blue" or "blue" in bands] if bands else []
    for column in frame.select_dtypes("number").columns:
        if column not in names and column not in NOT_FEATURES and not _LAG_COLUMN.search(column):
            names.append(column)
    return names


def csv_features(path) -> list[str]:
    """selectable_features de un CSV de muestras (solo se leen sus primeras filas)."""
    import pandas as pd
    return selectable_features(pd.read_csv(path, nrows=200))


def _needed_columns(features) -> list[str]:
    """Columnas de la tabla de muestras que necesitan las variables: las bandas para las que da una escena (blue solo si se pide)."""
    scene_bands = BANDS if "blue" in features else _BANDS_V3
    needed = []
    for name in features:
        for column in (scene_bands if name in SCENE_FEATURES else (name,)):
            if column not in needed:
                needed.append(column)
    return needed


def load_training(paths, lags=(), features=None):
    """Una tabla a partir de los CSV de muestras exportados por 03_samples_fromMosaic.js. El -9999 de los píxeles enmascarados pasa a NaN.
    Las filas sin las seis bandas del mes de la muestra se descartan cuando las variables las necesitan (features None las
    necesita). Con rezagos, cada archivo debe tener las bandas de esos rezagos, y con features cada archivo debe tener sus
    columnas, así que un archivo exportado sin ellas es un error y no una columna de valores faltantes."""
    import pandas as pd
    needed = _needed_columns(features) if features else list(BANDS)
    frames, lacking, no_columns = [], [], []
    for path in paths:
        frame = rename_columns(pd.read_csv(path))
        short = str(path).rsplit("/", 1)[-1]
        if any(lag not in lags_in(list(frame.columns)) for lag in lags):
            lacking.append(short)
        if any(column not in frame.columns for column in needed):
            no_columns.append(short)
        frame["source_file"] = short
        frames.append(frame)
    if lacking:
        raise ValueError(f"Estos archivos no tienen los meses previos {list(lags)}: {', '.join(lacking)}")
    if no_columns:
        raise ValueError(f"Estos archivos no tienen las columnas de las bandas elegidas ({', '.join(needed)}): "
                         f"{', '.join(no_columns)}")
    table = pd.concat(frames, ignore_index=True)
    number = table.select_dtypes("number").columns
    table[number] = table[number].replace(SENTINEL, np.nan)
    needs_bands = not features or any(name in SCENE_FEATURES for name in features) or bool(lags)
    scene_bands = BANDS if (not features or "blue" in features or lags) else _BANDS_V3
    table = table.dropna(subset=[*(scene_bands if needs_bands else ()), "fire", "lon", "lat"])
    table["fire"] = table["fire"].astype(int)
    return table.reset_index(drop=True)


def table_features(table, lags=(), lag_bands: bool = False, features=None):
    """Matriz en el orden de feature_names. Las variables de una escena se calculan con las seis bandas; cualquier otra
    columna se usa tal cual. Un mes de rezago sin píxel despejado, o un valor faltante, da MISSING."""
    names = tuple(features) if features else FEATURES
    needs_bands = bool(lags) or any(name in SCENE_FEATURES for name in names)
    values = _scene_values(*(table[band].values if band in table else None for band in BANDS)) if needs_bands else {}
    columns = []
    for name in names:
        if name in SCENE_FEATURES:
            columns.append(np.nan_to_num(values[name], nan=0.0, posinf=0.0, neginf=0.0))
        elif name in table:
            columns.append(table[name].to_numpy(dtype="float32"))
        else:
            raise ValueError(f"La tabla de muestras no tiene la columna {name}.")
    blocks = [np.stack(columns, axis=1)]
    lagged = [name for name in names if name in SCENE_FEATURES]
    for lag in lags:
        before = _scene_values(*(table[f"{band}_m{lag}"].values for band in BANDS))
        blocks.append(np.stack([values[name] - before[name] for name in lagged], axis=1))
        if lag_bands:
            blocks.append(np.stack([before[name] for name in lagged], axis=1))
    X = np.concatenate(blocks, axis=1)
    return np.nan_to_num(X, nan=MISSING, posinf=MISSING, neginf=MISSING)


def block_groups(table, block_deg: float = 0.05):
    """Bloque espacial de cada fila, para que los píxeles vecinos de un polígono queden en el mismo pliegue."""
    keys = list(zip(np.floor(table["lon"] / block_deg).astype(int), np.floor(table["lat"] / block_deg).astype(int),
                    table["source_file"] if "source_file" in table else [""] * len(table)))
    codes = {key: number for number, key in enumerate(sorted(set(keys)))}
    return np.array([codes[key] for key in keys])


SAMPLE_INFO = ("sample_id", "version", "created_at", "sample_updated", "table", "period_key", "region", "year",
               "month", "method", "cs_threshold", "scale_m")


def describe_samples(table) -> list[dict]:
    """Lo que aportó cada archivo de muestras al modelo: puntos, proporción de fuego y los valores de las columnas que dicen
    de qué conjunto de muestras era (id, fecha de creación y actualización de las geometrías, mes, método, umbral). Va en los
    metadatos del modelo."""
    rows = []
    for name, part in table.groupby("source_file"):
        row = dict(file=name, points=int(len(part)), fire_points=int(part["fire"].sum()),
                   fire_share=round(float(part["fire"].mean()), 4))
        for column in SAMPLE_INFO:
            if column in part:
                values = sorted({str(v) for v in part[column].dropna()})
                row[column] = values[0] if len(values) == 1 else values
        rows.append(row)
    return rows


def bundle_metadata(bundle) -> dict:
    """El paquete sin el bosque, como datos simples (el .json guardado junto al modelo)."""
    return {key: value for key, value in bundle.items() if key != "model"}


def _metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else float("nan")
    total = tp + fp + fn + tn
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / total ** 2 if total else float("nan")
    observed = (tp + tn) / total if total else float("nan")
    kappa = (observed - expected) / (1 - expected) if expected != 1 else float("nan")
    return dict(n=total, precision=precision, recall=recall, f1=f1, accuracy=observed, kappa=kappa)


def train_rf(table, *, features=None, lags=(), lag_bands: bool = False, n_estimators: int = 100, max_depth=None, min_samples_leaf: int = 2, max_features="sqrt",
             class_weight="balanced_subsample", folds: int = 5, block_deg: float = 0.05, seed: int = 0,
             n_jobs: int = -1):
    """(paquete, reporte). El reporte es la validación cruzada espacial de la clase fuego, una fila por pliegue más el total.
    El paquete contiene el bosque ajustado con todas las filas y los parámetros usados. lags son los meses previos al
    mes de la muestra cuyas diferencias (y con lag_bands sus valores) se agregan como variables; () es el
    modelo de un solo mes. features son las columnas del mes de la muestra con las que se entrena (ver selectable_features);
    None toma las ocho de FEATURES."""
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold

    def forest():
        return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                      max_features=max_features, class_weight=class_weight, n_jobs=n_jobs,
                                      random_state=seed)

    lags = tuple(int(lag) for lag in lags)
    X, y = table_features(table, lags, lag_bands, features), table["fire"].values
    groups = block_groups(table, block_deg)
    rows, predicted = [], np.zeros(len(y), dtype=int)
    splits = min(folds, len(set(groups)))
    if splits >= 2:
        for number, (train, test) in enumerate(GroupKFold(n_splits=splits).split(X, y, groups), 1):
            predicted[test] = forest().fit(X[train], y[train]).predict(X[test])
            rows.append(dict(fold=str(number), **_metrics(y[test], predicted[test])))
        rows.append(dict(fold="all", **_metrics(y, predicted)))
    model = forest().fit(X, y)
    params = dict(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                  max_features=max_features, class_weight=class_weight, folds=folds, block_deg=block_deg, seed=seed)
    import sklearn
    from datetime import datetime
    scales = sorted({int(v) for v in table["scale_m"].dropna()}) if "scale_m" in table else []
    if len(scales) > 1:
        raise ValueError(f"Las muestras tienen tamaños de píxel distintos ({scales} m). Entrena con un solo tamaño.")
    band_sets = sorted({str(v) for v in table["band_set"].dropna()}) if "band_set" in table else []
    bundle = dict(pixel_m=scales[0] if scales else DEFAULT_PIXEL_M,   # los CSV sin scale_m se exportaron a 20 m
                  band_sets=band_sets, quantized=band_sets == ["v3"],   # v3: bandas truncadas a enteros (byte x0.01 de M1)
                  model=model, features=feature_names(lags, lag_bands, features), lags=list(lags), lag_bands=lag_bands,
                  trained_at=datetime.now().isoformat(timespec="seconds"),
                  samples=describe_samples(table) if "source_file" in table else [],
                  trained_on=int(len(y)), fire_share=float(y.mean()), params=params,
                  sklearn_version=sklearn.__version__,
                  files=sorted(set(table["source_file"])) if "source_file" in table else [])
    return bundle, pd.DataFrame(rows).round(3)


def importances(bundle):
    import pandas as pd
    return pd.Series(bundle["model"].feature_importances_, index=bundle["features"]).sort_values(ascending=False).round(3)


def save_bundle(bundle, path):
    import joblib
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path):
    import joblib
    return check_version(joblib.load(path))


def check_version(bundle):
    """Avisa si el modelo se guardó con otra versión de scikit-learn que la instalada."""
    import warnings
    import sklearn
    saved = bundle.get("sklearn_version") if isinstance(bundle, dict) else None
    if saved and saved != sklearn.__version__:
        warnings.warn(f"El modelo se guardó con scikit-learn {saved} y aquí está la {sklearn.__version__}. "
                      "Puede fallar o dar otros resultados. Usa la misma versión o entrena el modelo otra vez.")
    return bundle


def model_name(region_id, month: str) -> str:
    """Nombre del modelo con la región y el mes, por ejemplo rf_r01_2025-02."""
    return f"rf_r{int(region_id):02d}_{month}"


def save_bundle_gcs(client, bundle, uri: str, *, overwrite: bool = False) -> str:
    """Guarda el modelo en GCS (gs://bucket/carpeta/nombre.joblib). Si ya existe, falla con FileExistsError
    salvo que overwrite sea True. Devuelve la URI."""
    import tempfile
    from pathlib import Path
    from .config import split_gcs_root
    bucket_name, name = split_gcs_root(uri)
    bucket = client.bucket(bucket_name)
    if not overwrite and bucket.get_blob(name) is not None:
        raise FileExistsError(f"Ya existe {uri}")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(name).name
        save_bundle(bundle, local)
        bucket.blob(name).upload_from_filename(str(local), timeout=600,
                                               **({} if overwrite else {"if_generation_match": 0}))
    # Metadatos junto al modelo, legibles sin joblib: nombre.joblib -> nombre.json
    import json
    bucket.blob(name.rsplit(".", 1)[0] + ".json").upload_from_string(
        json.dumps(bundle_metadata(bundle), indent=2, default=str, ensure_ascii=False), content_type="application/json")
    return uri


def load_bundle_gcs(client, uri: str):
    """Lee un modelo guardado en GCS."""
    import tempfile
    from pathlib import Path
    from .config import split_gcs_root
    bucket_name, name = split_gcs_root(uri)
    blob = client.bucket(bucket_name).get_blob(name)
    if blob is None:
        raise FileNotFoundError(f"No existe {uri}")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(name).name
        blob.download_to_filename(str(local))
        bundle = load_bundle(local)
        bundle.setdefault("name", Path(name).stem)
        return bundle


def list_models(client, uri: str) -> list[dict]:
    """Los modelos .joblib de una carpeta de GCS: name, uri, size_mb y la fecha de actualización."""
    from pathlib import Path
    from .config import split_gcs_root
    bucket_name, prefix = split_gcs_root(uri)
    rows = []
    for blob in client.list_blobs(bucket_name, prefix=prefix + "/" if prefix else ""):
        if blob.name.endswith(".joblib"):
            rows.append(dict(name=Path(blob.name).stem, uri=f"gs://{bucket_name}/{blob.name}",
                             size_mb=round((blob.size or 0) / 1e6, 1), updated=getattr(blob, "updated", None)))
    return sorted(rows, key=lambda row: row["name"])
