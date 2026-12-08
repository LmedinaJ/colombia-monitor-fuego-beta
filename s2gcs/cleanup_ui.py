"""Panel del cuaderno para elegir qué borrar de GCS y GEE con listas, sin escribir nombres. Usa s2gcs/cleanup.py."""
from __future__ import annotations

from .cleanup import delete_gee_images, delete_models, delete_results, gee_images_of

ALL_TAGS = "(todos)"


def run_selection(write_client, models_uri, results_uri, *, models=(), folders=(), tag="", gee=None, ee=None, delete=False):
    """Lo que se borraría (o se borró, con delete=True) con esa selección: lista de (título, tabla). gee es la tabla de
    imágenes de GEE (gee_images) o None si no se pide borrarlas."""
    parts = []
    if models:
        parts.append(("Modelos", delete_models(write_client, models_uri, list(models), dry_run=not delete)))
    if folders:
        parts.append(("Resultados en GCS", delete_results(write_client, results_uri, list(folders), tag=tag, dry_run=not delete)))
        if gee is not None:
            chosen = gee_images_of(gee, list(folders), tag=tag)
            parts.append((f"Imágenes de GEE ({len(chosen)})", delete_gee_images(ee, list(chosen["asset"]), dry_run=not delete)))
    return parts


class CleanupPanel:
    """Listas con los modelos y las carpetas de resultados que hay, un filtro por tag y un botón. Con «Solo mostrar»
    activado (lo normal) el botón enseña lo que borraría; para borrar hay que desactivarlo y escribir BORRAR."""

    def __init__(self, models, folders, gee, write_client, models_uri, results_uri, ee=None):
        import ipywidgets as w
        self.gee, self.ee = gee, ee
        self.write_client, self.models_uri, self.results_uri = write_client, models_uri, results_uri
        counts = folders.groupby("carpeta")["escenas"].sum() if len(folders) else {}
        tags = sorted(set(folders["tag"])) if len(folders) else []
        layout = w.Layout(width="520px")
        self.models = w.SelectMultiple(options=list(models["modelo"]) if len(models) else [], rows=6, layout=layout)
        self.folders = w.SelectMultiple(options=[(f"{name}   ({int(count)} escenas)", name) for name, count in dict(counts).items()],
                                        rows=8, layout=layout)
        self.tag = w.Dropdown(options=[ALL_TAGS, *tags], value=ALL_TAGS, layout=layout)
        self.in_gee = w.Checkbox(value=gee is not None, disabled=gee is None, indent=False,
                                 description="También borrar las imágenes de GEE de esas carpetas" if gee is not None
                                 else "GEE no consultado (corre «Qué hay» con CONSULTAR_GEE activado)", layout=layout)
        self.only_show = w.Checkbox(value=True, indent=False, description="Solo mostrar lo que se borraría", layout=layout)
        self.confirm = w.Text(placeholder="Para borrar de verdad escribe BORRAR", layout=layout)
        self.button = w.Button(description="Mostrar lo que se borraría", button_style="info", layout=layout)
        self.out = w.Output()
        self.button.on_click(self.click)
        self.only_show.observe(self._label, names="value")
        self.box = w.VBox([w.HTML("<b>Modelos</b> (Ctrl o Cmd para elegir varios)"), self.models,
                           w.HTML("<b>Carpetas de resultados</b>"), self.folders,
                           w.HTML("<b>Solo la corrida con este tag</b>"), self.tag,
                           self.in_gee, self.only_show, self.confirm, self.button, self.out])

    def _label(self, _=None):
        self.button.description = "Mostrar lo que se borraría" if self.only_show.value else "BORRAR"
        self.button.button_style = "info" if self.only_show.value else "danger"

    def click(self, _=None):
        from IPython.display import display
        delete = (not self.only_show.value) and self.confirm.value.strip() == "BORRAR"
        self.out.clear_output()
        with self.out:
            if not (self.models.value or self.folders.value):
                print("Elige al menos un modelo o una carpeta.")
                return
            if not self.only_show.value and not delete:
                print("Falta escribir BORRAR para confirmar: se muestra lo que se borraría, sin borrar.")
            tag = "" if self.tag.value == ALL_TAGS else self.tag.value
            parts = run_selection(self.write_client, self.models_uri, self.results_uri, models=self.models.value,
                                  folders=self.folders.value, tag=tag, gee=self.gee if self.in_gee.value else None, ee=self.ee,
                                  delete=delete)
            for title, table in parts:
                print(f"\n{title}:")
                display(table)
            print("\nListo: se borró lo de las tablas de arriba." if delete else "\nModo de prueba: no se borró nada.")
