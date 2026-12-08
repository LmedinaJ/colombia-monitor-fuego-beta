"""Panel del cuaderno: usar un modelo guardado o entrenar uno nuevo con las muestras y los parámetros que se elijan."""
from __future__ import annotations

from .sample_files import auto_model_name, file_label, latest_sets, list_sample_files, sample_lines, sets_by_month

ALL = "todas"      # valor de "Todas": un menú no puede tener None como valor, lo lee como sin selección


class TrainingPanel:
    """Dos modos. Usar un modelo guardado: lista los modelos de GCS y carga el que se elija. Entrenar uno nuevo: lista
    las muestras, deja elegir archivos y parámetros, y entrena al pulsar el botón.
    Queda en el panel: bundle (el modelo), y si se entrenó cv (validación) y train (los datos)."""

    def __init__(self, folder, models_uri, client, name: str | None = None):
        import ipywidgets as w
        self.w = w
        self.files = list_sample_files(folder)
        self.models_uri = models_uri.rstrip("/")
        self.client = client
        self.chosen: set = set()
        self.bundle = self.cv = self.train = None
        self._updating = False

        regions = sorted({r["region"] for r in self.files if r["region"] is not None})
        years = sorted({r["year"] for r in self.files if r["year"] is not None})
        self.region = w.Dropdown(options=[("Todas", ALL)] + [(f"r{n:02d}", n) for n in regions], description="Región")
        self.year = w.Dropdown(options=[("Todos", ALL)] + [(str(y), y) for y in years], description="Año")
        # self.list guarda la elección (también si se cambia por código); lo que se ve son las casillas de self.boxes
        self.list = w.SelectMultiple(options=[], rows=12, layout=w.Layout(width="650px"))
        self.boxes = w.VBox([], layout=w.Layout(max_height="320px", overflow="auto", width="720px",
                                                border="1px solid #8884", padding="4px"))
        self._checks: dict = {}
        self.count = w.Label()
        self.select_shown = w.Button(description="Elegir los que se ven")
        self.only_latest = w.Checkbox(value=False, indent=False, layout=w.Layout(width="640px"),
                                      description="Al elegir los que se ven, solo la muestra más reciente de cada región y mes "
                                                  "(cuidado: un juego puede completar a otro, no reemplazarlo)")
        self.clear = w.Button(description="Quitar todos")

        style = {"description_width": "260px"}
        wide = w.Layout(width="680px")
        self.trees = w.IntSlider(value=100, min=10, max=500, step=10, description="Número de árboles",
                                 style=style, layout=wide)
        self.depth = w.IntSlider(value=0, min=0, max=40, description="Profundidad máxima (0 = libre)",
                                 style=style, layout=wide)
        self.leaf = w.IntSlider(value=2, min=1, max=30, description="Mínimo de muestras por hoja",
                                style=style, layout=wide)
        self.features = w.Dropdown(options=[("raíz cuadrada", "sqrt"), ("logaritmo", "log2"), ("todas", "all")],
                                   value="sqrt", description="Variables por división", style=style, layout=wide)
        self.weight = w.Dropdown(options=[("balanceado por árbol", "balanced_subsample"), ("balanceado", "balanced"),
                                          ("sin pesos", "none")], value="balanced_subsample",
                                 description="Peso de las clases", style=style, layout=wide)
        self.folds = w.IntSlider(value=5, min=2, max=10, description="Pliegues de validación",
                                 style=style, layout=wide)
        self.block = w.BoundedFloatText(value=0.05, min=0.01, max=1.0, step=0.01, description="Bloque espacial (grados)",
                                        style=style, layout=wide)
        self.use_deltas = w.Checkbox(value=False, description="Usar deltas (meses previos como variables)", indent=False)
        self.lags = w.SelectMultiple(options=[], rows=3, description="Meses previos",
                                     style=style, layout=wide)
        self.lag_bands = w.Checkbox(value=False, description="Con meses previos, usar también sus bandas (no solo las diferencias)",
                                    indent=False)
        self._header_lags: dict = {}
        # bandas con las que se entrena: una casilla por columna que tienen en común los archivos elegidos
        self.band_checks: dict = {}
        # varias columnas (tantas como quepan) para ver la lista completa sin desplazarse
        self.band_box = w.GridBox([], layout=w.Layout(
            grid_template_columns="repeat(auto-fill, minmax(165px, 1fr))", grid_gap="2px 8px", max_height="260px",
            overflow="auto", width="720px", border="1px solid #8884", padding="4px"))
        self.band_note = w.HTML()
        self.band_buttons = [w.Button(description=text) for text in ("Las 13", "Las 6", "Todas", "Ninguna")]
        self._header_bands: dict = {}
        self._header_columns: dict = {}
        self._labels: dict = {}
        self.seed = w.IntText(value=0, description="Semilla", style=style, layout=wide)
        self._auto_name = name or "rf_fire_minnbr"
        self.name = w.Text(value=self._auto_name, description="Nombre del modelo", style=style, layout=wide)
        self.save = w.Checkbox(value=True, description="Guardar el modelo en GCS", indent=False)
        self.overwrite = w.Checkbox(value=False, description="Reemplazar el modelo si ya existe", indent=False)
        self.button = w.Button(description="Entrenar", button_style="primary", icon="play")
        self.output = w.Output()

        self.mode = w.ToggleButtons(options=[("Usar un modelo guardado", "saved"), ("Entrenar uno nuevo", "new")],
                                    value="new")
        self.model_list = w.Dropdown(options=[], description="Modelo", layout=wide, style={"description_width": "80px"})
        self.load_button = w.Button(description="Cargar modelo", button_style="primary", icon="download")
        self.refresh_button = w.Button(description="Actualizar la lista", icon="refresh")
        self.model_view = w.HTML()
        self._wanted = f"{self.models_uri}/{name}.joblib" if name else None

        self.region.observe(self._refresh, names="value")
        self.year.observe(self._refresh, names="value")
        self.list.observe(self._picked, names="value")
        self.use_deltas.observe(lambda _: self._update_lags(), names="value")
        self.select_shown.on_click(self._select_shown)
        self.clear.on_click(self._clear)
        self.button.on_click(self._train)
        for button in self.band_buttons:
            button.on_click(self._band_preset)
        self.mode.observe(self._mode_changed, names="value")
        self.load_button.on_click(self._load)
        self.refresh_button.on_click(lambda _: self._list_models())
        self._refresh()
        self._list_models()
        self.mode.value = "saved" if self.model_list.options else "new"
        self._mode_changed()

    def show(self):
        from IPython.display import display
        w = self.w
        filters = w.HBox([self.region, self.year])
        buttons = w.VBox([w.HBox([self.select_shown, self.clear, self.count]), self.only_latest])
        bands = w.VBox([w.HBox(self.band_buttons), self.band_box, self.band_note])
        params = w.VBox([self.trees, self.depth, self.leaf, self.features, self.weight, self.folds, self.block,
                         self.use_deltas, self.lags, self.lag_bands, self.seed, self.name, self.save, self.overwrite])
        self.saved_box = w.VBox([w.HTML(f"<b>Modelos guardados en {self.models_uri}</b>"), self.model_list,
                                 w.HBox([self.load_button, self.refresh_button]), self.model_view])
        self.new_box = w.VBox([w.HTML("<b>1. Muestras: marca las que usarás para entrenar</b>"), filters, self.boxes, buttons,
                               w.HTML("<b>2. Bandas con las que se entrena</b>"), bands,
                               w.HTML("<b>3. Parámetros del Random Forest</b>"), params, self.button, self.output])
        display(w.VBox([self.mode, self.saved_box, self.new_box]))
        self._mode_changed()

    def require_bundle(self):
        if self.bundle is None:
            raise ValueError("Primero carga un modelo guardado o entrena uno en el panel.")
        return self.bundle

    # modelos guardados

    def _mode_changed(self, _=None):
        if hasattr(self, "saved_box"):
            self.saved_box.layout.display = "" if self.mode.value == "saved" else "none"
            self.new_box.layout.display = "" if self.mode.value == "new" else "none"

    def _list_models(self):
        """Pone en el menú los modelos de GCS. Deja elegido el que tiene el nombre de la región y el mes."""
        from .fire_rf import list_models
        try:
            models = list_models(self.client, self.models_uri)
            problem = ""
        except Exception as exc:
            models, problem = [], f"No se pudo leer la lista de modelos: {exc}"
        options = []
        for row in models:
            stamp = row["updated"].strftime("%Y-%m-%d") if row.get("updated") else "sin fecha"
            options.append((f"{row['name']}   ({row['size_mb']} MB, actualizado {stamp})", row["uri"]))
        self.model_list.options = options
        wanted = [uri for _, uri in options if uri == self._wanted]
        if wanted:
            self.model_list.value = wanted[0]
        elif options:
            self.model_list.index = 0
        self.model_view.value = problem or ("" if options else "No hay modelos guardados en esa carpeta.")

    def _load(self, _):
        from .fire_rf import load_bundle_gcs, unsupported_features
        uri = self.model_list.value
        if not uri:
            self.model_view.value = "Elige un modelo de la lista."
            return
        try:
            bundle = load_bundle_gcs(self.client, uri)
            if "model" not in bundle:
                raise ValueError("el archivo no es un modelo de este cuaderno")
        except Exception as exc:
            self.model_view.value = f"No se pudo cargar {uri}: {exc}"
            return
        self.bundle, self.cv, self.train = bundle, None, None
        params = bundle.get("params") or {}
        lines = [f"<b>Modelo cargado:</b> {uri.rsplit('/', 1)[-1]}",
                 f"Entrenado con {bundle.get('trained_on', 0):,} píxeles, fuego {bundle.get('fire_share', 0):.1%}",
                 "Parámetros: " + ", ".join(f"{k}={v}" for k, v in params.items()),
                 f"Entrenado el {bundle.get('trained_at', 'fecha no guardada')}",
                 *sample_lines(bundle),
                 "Meses previos: " + (str(bundle["lags"]) if bundle.get("lags") else "ninguno"),
                 f"Bandas ({len(bundle.get('features') or [])}): " + ", ".join(bundle.get("features") or []),
                 "Listo. Ya puedes clasificar." if not bundle.get("lags") and not unsupported_features(bundle) else
                 "Este modelo usa meses previos o bandas que una escena diaria no da: "
                 "la clasificación diaria todavía no lo acepta."]
        self.model_view.value = "<br>".join(lines)

    # lista de archivos

    def _shown(self) -> list[dict]:
        return [r for r in self.files
                if (self.region.value == ALL or r["region"] == self.region.value)
                and (self.year.value == ALL or r["year"] == self.year.value)]

    def _refresh(self, _=None):
        self._updating = True
        shown = self._shown()
        self.list.options = [(file_label(r), r["path"]) for r in shown]
        self.list.value = tuple(r["path"] for r in shown if r["path"] in self.chosen)
        self._checks = {}
        for r in shown:
            box = self.w.Checkbox(value=r["path"] in self.chosen, description=file_label(r), indent=False,
                                  layout=self.w.Layout(width="700px"))
            box.observe(lambda change, path=r["path"]: self._ticked(path, change["new"]), names="value")
            self._checks[r["path"]] = box
        self.boxes.children = list(self._checks.values())
        self._updating = False
        self._count()

    def _ticked(self, path, on):
        if self._updating:
            return
        self.chosen = (self.chosen | {path}) if on else (self.chosen - {path})
        self._count()

    def _picked(self, _):
        if self._updating:
            return
        shown = {r["path"] for r in self._shown()}
        self.chosen = (self.chosen - shown) | set(self.list.value)
        self._count()

    def _select_shown(self, _):
        shown = latest_sets(self._shown()) if self.only_latest.value else self._shown()
        self._updating = True
        for path, box in self._checks.items():
            box.value = path in {r["path"] for r in shown}
        self._updating = False
        self.chosen = (self.chosen - {r["path"] for r in self._shown()}) | {r["path"] for r in shown}
        self.list.value = tuple(r["path"] for r in shown)
        self._count()

    def _clear(self, _):
        self.chosen = set()
        self._refresh()

    def _count(self):
        self.count.value = f"{len(self.chosen)} archivos elegidos de {len(self.files)}"
        self._update_lags()
        self._update_bands()
        # El nombre sigue a la elección mientras no lo hayas cambiado a mano
        suggested = auto_model_name([r for r in self.files if r["path"] in self.chosen])
        if self.name.value == self._auto_name:
            self.name.value = suggested
        self._auto_name = suggested

    def target(self):
        """(región, "AAAA-MM") de la muestra elegida más reciente, o None. Es lo que se clasifica por defecto."""
        rows = [r for r in self.files if r["path"] in self.chosen and r["region"] is not None
                and r["year"] and r["month"]]
        if not rows:
            return None
        row = max(rows, key=lambda r: (r["year"], r["month"]))
        return row["region"], f"{row['year']}-{row['month']:02d}"

    def _update_lags(self):
        """Los meses previos que tienen todos los archivos elegidos (los CSV exportados con LAGS)."""
        from .fire_rf import csv_lags
        common = None
        for path in sorted(self.chosen):
            if path not in self._header_lags:
                try:
                    self._header_lags[path] = set(csv_lags(path))
                except Exception:
                    self._header_lags[path] = set()
            common = self._header_lags[path] if common is None else common & self._header_lags[path]
        options = sorted(common or [])
        keep = tuple(lag for lag in self.lags.value if lag in options)
        self.lags.options = [(f"{lag} mes{'es' if lag > 1 else ''} antes", lag) for lag in options]
        self.lags.value = keep
        self.lags.disabled = self.lag_bands.disabled = not self.use_deltas.value

    # bandas

    def _update_bands(self):
        """Las bandas que tienen todos los archivos elegidos. Se conservan las que ya estaban marcadas; si no hay
        ninguna, se marcan las ocho de siempre, o las 13 de la tabla v2."""
        from .fire_rf import BAND_SETS, FEATURES, FEATURE_HELP, csv_features, panel_name, panel_order
        common, raw = None, set()
        for path in sorted(self.chosen):
            if path not in self._header_bands:
                try:
                    self._header_bands[path] = csv_features(path)
                except Exception:
                    self._header_bands[path] = []
            if path not in self._header_columns:
                try:
                    import pandas as pd
                    self._header_columns[path] = list(pd.read_csv(path, nrows=0).columns)
                except Exception:
                    self._header_columns[path] = []
            raw |= set(self._header_columns[path])
            names = self._header_bands[path]
            common = names if common is None else [n for n in common if n in names]
        # en el orden de la lista del proyecto y con sus nombres (red_qualityNBR, NBR_min, ...)
        self._labels = {n: panel_name(n, raw) for n in (common or [])}
        names = list(common or [])
        if any(label != name for name, label in self._labels.items()):          # tablas v2 y v3; la antigua sigue como estaba
            first = list(names)
            names.sort(key=lambda n: (panel_order(self._labels[n]), first.index(n)))
        if names == list(self.band_checks):
            return
        before = {n for n, box in self.band_checks.items() if box.value}
        if not before & set(names):
            wanted = [n for n in FEATURES if n in names]
            before = set(wanted if len(wanted) == len(FEATURES) else
                         [n for n in BAND_SETS["Las 13"] if n in names] or names)
        w = self.w
        self.band_checks = {n: w.Checkbox(value=n in before, description=self._labels[n], indent=False,
                                          tooltip=FEATURE_HELP.get(self._labels[n], ""), layout=w.Layout(width="100%"))
                            for n in names}
        for box in self.band_checks.values():
            box.observe(lambda _: self._band_note(), names="value")
        self.band_box.children = list(self.band_checks.values())
        self._band_note()

    def _selected_bands(self) -> tuple:
        return tuple(n for n, box in self.band_checks.items() if box.value)

    def _band_note(self):
        from .fire_rf import unsupported_features
        bands = self._selected_bands()
        if not self.band_checks:
            self.band_note.value = "Elige archivos de muestras para ver sus bandas."
            return
        note = f"{len(bands)} de {len(self.band_checks)} bandas elegidas."
        extra = unsupported_features({"features": list(bands)})
        if extra:
            note += (f"<br><span style='color:#b00020'>Estas no se pueden calcular en una escena diaria: "
                     f"{', '.join(self._labels.get(n, n) for n in extra)}. "
                     "El modelo se entrena, pero no servirá para la clasificación diaria.</span>")
        self.band_note.value = note

    def _band_preset(self, button):
        from .fire_rf import BAND_SETS, preset_missing
        wanted = {"Las 13": BAND_SETS["Las 13"], "Las 6": BAND_SETS["Las 6"], "Todas": tuple(self.band_checks)}.get(
            button.description, ())
        for name, box in self.band_checks.items():
            box.value = name in wanted
        missing = preset_missing(button.description, list(self.band_checks)) if button.description in BAND_SETS else []
        if missing:
            self.band_note.value += (f"<br>Del conjunto «{button.description}» faltan en estos archivos: {', '.join(missing)}. "
                                     "Por eso se marcan menos.")

    # entrenamiento

    def _train(self, _):
        from IPython.display import display
        from .fire_rf import importances, load_training, save_bundle_gcs, train_rf, unsupported_features
        self.output.clear_output()
        paths = sorted(self.chosen)
        with self.output:
            if not paths:
                print("Elige al menos un archivo de muestras.")
                return
            lags = tuple(self.lags.value) if self.use_deltas.value else ()
            if self.use_deltas.value and not lags:
                print("Elige al menos un mes previo, o desactiva los deltas. "
                      "Si la lista está vacía, los archivos elegidos no tienen meses previos.")
                return
            bands = self._selected_bands()
            if self.band_checks and not bands:
                print("Elige al menos una banda para entrenar.")
                return
            try:
                table = load_training(paths, lags, bands or None)
            except ValueError as exc:
                print(exc)
                return
            if bands:
                print(f"Bandas ({len(bands)}): {', '.join(bands)}")
            print(f"Meses previos: {list(lags) or 'ninguno'}" + (" (con sus bandas)" if lags and self.lag_bands.value else ""))
            print(f"{len(paths)} archivos, {len(table):,} píxeles, fuego {table['fire'].mean():.1%}")
            summary = table.groupby("source_file")["fire"].agg(pixeles="size", fuego="mean").round(3)
            # fechas de las geometrías: id de la muestra y cuándo se crearon / actualizaron
            for column in ("sample_id", "version", "created_at", "sample_updated"):
                if column in table:
                    summary[column] = table.groupby("source_file")[column].agg(
                        lambda v: ", ".join(sorted({str(x) for x in v.dropna()})))
            display(summary)
            repeated = [group for group in sets_by_month([r for r in self.files if r["path"] in set(paths)]).values()
                        if len(group) > 1]
            for group in repeated:
                print(f"Aviso: r{group[0]['region']:02d} {group[0]['year']}-{group[0]['month']:02d} tiene "
                      f"{len(group)} juegos de muestras elegidos ({', '.join(r['file'] for r in group)}). "
                      "Si uno reemplaza al otro, los puntos repetidos pesan doble.")
            # Mezclar meses, regiones y juegos es libre; solo se avisa si cambia cómo se hizo el mosaico
            for column, label in (("method", "método de mosaico"), ("cs_threshold", "umbral de Cloud Score+"),
                                  ("scale_m", "tamaño de píxel")):
                values = sorted({str(v) for v in table[column].dropna()}) if column in table else []
                if len(values) > 1:
                    print(f"Aviso: los archivos mezclan {label}: {', '.join(values)}.")
            if table["fire"].nunique() < 2:
                only = "solo no fuego" if table["fire"].iloc[0] == 0 else "solo fuego"
                print(f"Hacen falta píxeles de fuego y de no fuego: los archivos elegidos tienen {only}. Marca también "
                      "otro juego de muestras de la misma región y mes que tenga la otra clase (por ejemplo el 0001).")
                return
            print("Entrenando…")
            bundle, cv = train_rf(
                table, features=bands or None, lags=lags, lag_bands=self.lag_bands.value, n_estimators=self.trees.value, max_depth=self.depth.value or None,
                min_samples_leaf=self.leaf.value, max_features=None if self.features.value == "all" else self.features.value,
                class_weight=None if self.weight.value == "none" else self.weight.value,
                folds=self.folds.value, block_deg=self.block.value, seed=self.seed.value)
            if cv.empty:
                print("Validación omitida: hay muy pocos bloques espaciales. Elige más muestras.")
            else:
                print("Validación espacial, clase fuego:")
                display(cv)
            display(importances(bundle).to_frame("importancia"))
            bundle["name"] = self.name.value.strip() or "rf_fire_minnbr"
            self.bundle, self.cv, self.train = bundle, cv, table
            if self.save.value:
                uri = f"{self.models_uri}/{self.name.value.strip() or 'rf_fire_minnbr'}.joblib"
                try:
                    save_bundle_gcs(self.client, bundle, uri, overwrite=self.overwrite.value)
                    print(f"Modelo guardado en {uri}")
                    self._list_models()
                except FileExistsError:
                    print(f"Ya existe {uri}. Activa «Reemplazar el modelo si ya existe» para guardarlo otra vez. "
                          "El modelo entrenado sigue en el panel.")
                except Exception as exc:
                    print(f"No se pudo guardar el modelo en {uri}: {exc}. El modelo entrenado sigue en el panel.")
            print("Listo. Ya puedes clasificar." if not lags and not unsupported_features(bundle) else
                  "Listo. Este modelo usa meses previos o bandas que una escena diaria no da: "
                  "la clasificación diaria todavía no lo acepta.")
