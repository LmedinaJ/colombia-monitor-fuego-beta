"""Región, año y mes a clasificar, elegidos con menús desplegables y un botón. Solo lectura."""
from __future__ import annotations

from datetime import date

from .region_scenes import load_region, month_status, tile_layer


class TargetPicker:
    """Menús desplegables para la región, el año y el mes y un botón Cargar. Cargar revisa qué hay en GCS para
    esa región y mes y lo imprime, sin fallar cuando no hay nada. require() entrega lo que necesitan las siguientes
    celdas. panel (el panel de entrenamiento) solo se usa para empezar en la región y el mes de la muestra elegida más
    reciente. tiles_path es el archivo de la malla de tiles (GeoJSON con una columna tile), por ejemplo el descargado de
    GCS; sin él, o si está vacío, se usa la malla incluida con el pipeline."""

    def __init__(self, client, root: str, regions_path, panel=None, first_year: int = 2017, tiles_path=None):
        import geopandas as gpd
        import ipywidgets as w
        self.w, self.client, self.root, self.regions_path = w, client, root, regions_path
        self.regions = gpd.read_file(regions_path)
        self.loaded = False
        self.layer = (tile_layer(tiles_path) if tiles_path else {}) or tile_layer()
        options = sorted((f"r{int(float(row['region'])):02d} {row['region_nam']}", int(float(row["region"])))
                         for _, row in self.regions.iterrows())
        target = panel.target() if panel is not None else None
        today = date.today()
        wide = w.Layout(width="520px")
        self.region = w.Dropdown(options=options, description="Región", layout=wide,
                                 value=target[0] if target else options[0][1])
        years = list(range(first_year, today.year + 1))
        self.year = w.Dropdown(options=years, description="Año", layout=w.Layout(width="170px"),
                               value=int(target[1][:4]) if target else today.year)
        self.month = w.Dropdown(options=[(f"{m:02d}", m) for m in range(1, 13)], description="Mes",
                                layout=w.Layout(width="150px"), value=int(target[1][5:]) if target else 1)
        self.button = w.Button(description="Cargar", button_style="primary", icon="download")
        self.output = w.Output()
        self.button.on_click(self.load)

    def show(self):
        from IPython.display import display
        w = self.w
        display(w.VBox([self.region, w.HBox([self.year, self.month, self.button]), self.output]))

    @property
    def month_text(self) -> str:
        return f"{self.year.value}-{self.month.value:02d}"

    def load(self, _=None):
        self.output.clear_output()
        self.loaded = False
        with self.output:
            region_id, month = int(self.region.value), self.month_text
            print("Cargando…")
            geometry, name = load_region(self.regions_path, region_id)
            status = month_status(self.client, self.root, geometry, month, layer=self.layer)
            self.result = (region_id, month, geometry, name, status, status["scenes"])
            self.loaded = True
            self.output.clear_output()
            print(f"Región {region_id} {name} | mes {month}")
            print(status["message"])
            self._plot(region_id, status)

    def _plot(self, region_id, status):
        """Mapa de las regiones con la elegida en rojo y sus tiles de la malla en azul."""
        import matplotlib.pyplot as plt
        from .region_plot import plot_regions
        grid = self.layer or status["footprints"]
        if not grid:
            return
        figure, _ = plot_regions(self.regions, region_id, grid, status["hit"], figsize=(7, 7))
        plt.show()
        plt.close(figure)

    def require(self):
        """(region_id, mes, geometría, nombre, estado, escenas) de la última carga."""
        if not self.loaded:
            raise ValueError("Elige la región, el año y el mes y pulsa «Cargar» en la celda de arriba.")
        return self.result
