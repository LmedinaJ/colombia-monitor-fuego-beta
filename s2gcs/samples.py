"""CSV de muestras guardados en GCS. Solo lectura."""
from __future__ import annotations

import re

from .config import split_gcs_root
from .sample_files import CSV_PREFIX, csv_tail

SAMPLES_ROOT = "gs://mapbiomas-fire/sudamerica/colombia/CATALOG_01/MONITOR_01/LIBRARY_SAMPLES"

NAME = re.compile(
    r"^samples_(?P<sample_id>\d+)_(?P<country>[a-z]+)_r(?P<region_id>\d+)_(?P<region>.+)_(?P<year>\d{4})_(?P<month>\d{2})\.csv$"
)


def parse_sample_name(name: str) -> dict:
    """Campos del nombre de un archivo de muestras; vacío cuando el nombre no sigue el patrón."""
    match = NAME.match(name)
    if not match:
        return {}
    fields = match.groupdict()
    fields["year"] = int(fields["year"])
    fields["month"] = int(fields["month"])
    return fields


def samples_of_region(rows: list[dict], region_id) -> list[dict]:
    return [row for row in rows if row.get("region_id") and int(row["region_id"]) == int(region_id)]


def list_samples(client, root: str = SAMPLES_ROOT) -> list[dict]:
    """Una fila por CSV bajo root, ordenadas por región, año y mes."""
    bucket_name, prefix = split_gcs_root(root)
    rows = []
    for blob in client.list_blobs(bucket_name, prefix=prefix + "/" if prefix else None):
        if not blob.name.lower().endswith(".csv"):
            continue
        name = blob.name.rsplit("/", 1)[-1]
        rows.append({
            "file": name,
            **parse_sample_name(name),
            "size_bytes": blob.size,
            "updated": blob.updated,
            "uri": f"gs://{bucket_name}/{blob.name}",
        })
    rows.sort(key=lambda row: (row.get("region_id") or "~",row.get("year") or 0, row.get("month") or 0, row["file"]))
    return rows


def gee_csv_path(folder, row: dict) -> str:
    """Ruta del CSV con los valores de banda de GEE de una muestra, como lo exporta 02_samples_fromMosaic.js. El nombre del archivo
    lleva el id de la muestra y la fecha de las geometrías (samples_minnbr_0004_20261130_r01_...); los archivos antiguos solo tienen
    el id o nada, así que el nombre antiguo es la alternativa cuando no hay ninguno con el id."""
    from pathlib import Path
    base = f"{str(folder).rstrip('/')}/{CSV_PREFIX}"
    tail = csv_tail(row["region_id"], row["region"], row["year"], row["month"])
    if row.get("sample_id") and Path(folder).is_dir():
        # samples_minnbr_0004_20261130_r01_... (con la fecha) o samples_minnbr_0004_r01_... (sin ella)
        found = sorted(Path(folder).glob(f"{CSV_PREFIX}{row['sample_id']}_*{tail}"),
                       key=lambda path: path.stat().st_mtime)
        if found:
            return str(found[-1])
    return f"{base}{tail}"


def drive_csv_info(path) -> dict:
    """El CSV de valores de banda de GEE en Drive: exportado (fecha del archivo) y sample_id / created_at, leídos de su
    primera fila (la columna version, p. ej. samples_0004, dice de qué tabla de muestras vienen los valores).
    Vacío cuando el archivo no está."""
    from datetime import datetime
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        return {}
    info = dict(exported=datetime.fromtimestamp(path.stat().st_mtime))
    try:
        import pandas as pd
        head = pd.read_csv(path, nrows=1, usecols=lambda c: c in ("version", "created_at"))
        if len(head):
            found = re.search(r"\d+", str(head["version"].iloc[0])) if "version" in head else None
            info["sample_id"] = found.group(0) if found else ""
            info["created_at"] = str(head["created_at"].iloc[0]) if "created_at" in head else ""
    except Exception:
        pass
    return info


def drive_status(row: dict, info: dict) -> str:
    """Si el CSV de Drive corresponde a la muestra en GCS: ok, sin CSV, otro id de muestra, o exportado antes de que la
    muestra se actualizara en GCS."""
    if not info:
        return "sin CSV de GEE"
    if info.get("sample_id") and row.get("sample_id") and int(info["sample_id"]) != int(row["sample_id"]):
        return f"otro id (CSV {info['sample_id']}, GCS {row['sample_id']})"
    if row.get("updated") and info["exported"].timestamp() < row["updated"].timestamp():
        return "CSV exportado antes de la muestra de GCS"
    return "ok"


def samples_table(rows: list[dict], drive: dict | None = None):
    """DataFrame para mostrar: archivo, id de muestra, región, área, año, mes, tamaño y la fecha de actualización en GCS.
    Con drive (uri -> drive_csv_info) agrega la fecha de exportación del CSV de GEE, su id de muestra y el estado."""
    import pandas as pd
    def one(row):
        fields = dict(
            file=row["file"], sample_id=row.get("sample_id", ""),
            region=f"r{int(row['region_id']):02d}" if row.get("region_id") else "",
            area=row.get("region", ""), year=row.get("year") or "", month=row.get("month") or "",
            size_kb=round((row.get("size_bytes") or 0) / 1024, 1),
            updated=row["updated"].strftime("%Y-%m-%d %H:%M") if row.get("updated") else "")
        if drive is not None and row.get("region_id") and row.get("month"):
            info = drive.get(row["uri"], {})
            fields.update(csv_exported=info["exported"].strftime("%Y-%m-%d %H:%M") if info else "",
                          csv_sample_id=info.get("sample_id", ""), csv_status=drive_status(row, info))
        return fields
    return pd.DataFrame([one(row) for row in rows])


ALL = "todas"     # valor de "Todas": un menú no puede tener None como valor, lo lee como sin selección
STYLE = ("<style>.muestras{border-collapse:collapse;font-size:12px}"
         ".muestras th,.muestras td{padding:2px 10px;text-align:left;border-bottom:1px solid #8884}</style>")


class SamplesBrowser:
    """Menú para elegir la región, el año y la muestra.
    La elección da la región, el mes y las rutas de las muestras para el resto del cuaderno."""

    def __init__(self, rows: list[dict], drive_folder=None):
        """drive_folder: carpeta con los CSV de GEE (samples_minnbr_*.csv). Si se da, el menú muestra al lado de la
        fecha de la muestra en GCS la fecha en que se exportó el CSV de valores, y si coinciden."""
        import ipywidgets as w
        self.w = w
        self.rows = rows
        self.drive_folder = drive_folder
        self._drive: dict = {}
        self._updating = False
        regions = {}
        for row in rows:
            if row.get("region_id"):
                regions.setdefault(int(row["region_id"]), row.get("region", ""))
        counts = {n: sum(1 for r in rows if r.get("region_id") and int(r["region_id"]) == n) for n in regions}
        wide = w.Layout(width="620px")
        self.region = w.Dropdown(options=[(f"Todas ({len(rows)})", ALL)] +
                                         [(f"r{n:02d} {regions[n]} ({counts[n]})", n) for n in sorted(regions)],
                                 description="Región", layout=wide)
        if regions:
            self.region.value = min(regions)          # empieza en la primera región, no en todas
        self.year = w.Dropdown(options=[("Todos", ALL)], description="Año")
        self.file = w.Dropdown(options=[], description="Muestra", layout=wide)
        self.count = w.Label()
        self.view = w.HTML()
        self.region.observe(self._region_changed, names="value")
        self.year.observe(self._refresh, names="value")
        self.file.observe(self._table, names="value")
        self._region_changed()

    def _of_region(self) -> list[dict]:
        return [r for r in self.rows
                if self.region.value == ALL or (r.get("region_id") and int(r["region_id"]) == self.region.value)]

    def selected(self) -> list[dict]:
        """Los archivos de la región y el año elegidos."""
        return [r for r in self._of_region() if self.year.value == ALL or r.get("year") == self.year.value]

    def usable(self) -> list[dict]:
        """Las muestras que se pueden elegir: las que tienen región y mes en el nombre."""
        return [r for r in self.selected() if r.get("region_id") and r.get("year") and r.get("month")]

    def drive_info(self, row: dict) -> dict:
        """El CSV de GEE de esta muestra en la carpeta de Drive (vacío si no hay carpeta o no existe)."""
        if not self.drive_folder or not (row.get("region_id") and row.get("month")):
            return {}
        if row["uri"] not in self._drive:
            self._drive[row["uri"]] = drive_csv_info(gee_csv_path(self.drive_folder, row))
        return self._drive[row["uri"]]

    @property
    def table(self):
        return samples_table(self.selected(), self._drive_for(self.selected()))

    def _drive_for(self, rows: list[dict]):
        if not self.drive_folder:
            return None
        return {r["uri"]: self.drive_info(r) for r in rows}

    # lo que se eligió

    @property
    def row(self) -> dict | None:
        return next((r for r in self.rows if r["uri"] == self.file.value), None)

    def require(self) -> dict:
        if self.row is None:
            raise ValueError("Elige una región y una muestra en el menú.")
        return self.row

    @property
    def region_id(self) -> int:
        return int(self.require()["region_id"])

    @property
    def month(self) -> str:
        row = self.require()
        return f"{row['year']}-{row['month']:02d}"

    @property
    def area(self) -> str:
        return self.require().get("region", "")

    @property
    def polygons_uri(self) -> str:
        return self.require()["uri"]

    def gee_csv(self, folder) -> str:
        """Ruta del CSV con los valores de GEE de esta muestra, como lo exporta 02_samples_fromMosaic.js."""
        return gee_csv_path(folder, self.require())

    def show(self):
        from IPython.display import display
        display(self.w.VBox([self.region, self.year, self.file, self.count, self.view]))

    # eventos

    def _region_changed(self, _=None):
        """El año solo ofrece los años que tienen muestras en la región elegida."""
        years = sorted({r["year"] for r in self._of_region() if r.get("year")})
        previous = self.year.value
        self._updating = True
        self.year.options = [("Todos", ALL)] + [(str(y), y) for y in years]
        self.year.value = previous if previous in years else ALL
        self._updating = False
        self._refresh()

    def _refresh(self, _=None):
        if self._updating:
            return
        usable = self.usable()
        previous = self.file.value
        self._updating = True
        self.file.options = [(self._label(r, self.drive_info(r) if self.drive_folder else None), r["uri"])
                             for r in usable]
        if previous in {r["uri"] for r in usable}:
            self.file.value = previous
        elif usable:
            self.file.index = 0              # según la versión de ipywidgets no se elige solo
        self._updating = False
        self._table()

    @staticmethod
    def _label(row: dict, info: dict | None = None) -> str:
        """El mes es el de las imágenes de la muestra. Las fechas son de archivos: la muestra en GCS y, si hay
        carpeta de Drive, el CSV de valores que se exportó de GEE."""
        stamp = row["updated"].strftime("%Y-%m-%d") if row.get("updated") else "sin fecha"
        text = f"r{int(row['region_id']):02d} {row['year']}-{row['month']:02d}   id {row.get('sample_id', '')}   (GCS {stamp}"
        if info is not None:
            exported = info["exported"].strftime("%Y-%m-%d") if info else "-"
            text += f" | CSV GEE {exported} id {info.get('sample_id') or '-'}: {drive_status(row, info)}"
        return text + ")"

    def _table(self, _=None):
        """Reemplaza la lista que se ve. Es un solo widget HTML, así que nunca se acumulan listas."""
        if self._updating:
            return
        rows = self.selected()
        self.count.value = f"{len(rows)} archivos, {len(self.usable())} se pueden elegir"
        self.view.value = (STYLE + samples_table(rows, self._drive_for(rows)).to_html(index=False, border=0, classes="muestras")
                           if rows else "<i>No hay archivos.</i>")
