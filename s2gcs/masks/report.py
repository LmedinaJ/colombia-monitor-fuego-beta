"""Figura de comparación y números de concordancia para las máscaras de una escena."""
from __future__ import annotations

import numpy as np

from .inputs import SceneBands, Window10

CLASS_COLORS = {1: (0.9, 0.05, 0.05), 2: (1.0, 0.85, 0.0), 3: (0.1, 0.2, 1.0)}
METHOD_TITLES = {"cloudsen12": "CloudSEN12", "omnicloudmask": "OmniCloudMask"}


def method_title(key: str) -> str:
    if key.startswith("scl_"):
        return "SCL " + key[4:].replace("_", " ")
    return METHOD_TITLES.get(key, key)


def read_overview(path, max_side: int, resampling: str = "nearest") -> np.ndarray:
    """Primera banda de un ráster reducida a lo sumo a max_side píxeles."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        factor = min(1, max_side / max(src.width, src.height))
        shape = (max(1, round(src.height * factor)), max(1, round(src.width * factor)))
        return src.read(1, out_shape=shape, resampling=Resampling[resampling])


def overview_bands(scene: SceneBands, bands, window: Window10, max_side: int) -> np.ndarray:
    """Reflectancia (h, w, n) reducida a lo sumo a max_side píxeles."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    factor = min(1, max_side / max(window.width, window.height))
    shape = (max(1, round(window.height * factor)), max(1, round(window.width * factor)))
    layers = []
    for band in bands:
        with rasterio.open(scene.files[band]) as src:
            ratio = int(round(src.res[0] / 10))
            source = Window(window.col / ratio, window.row / ratio, window.width / ratio, window.height / ratio)
            dn = src.read(1, window=source, out_shape=shape, resampling=Resampling.average)
        layers.append(dn * float(scene.calibration[band]["scale"]) + float(scene.calibration[band]["offset"]))
    return np.clip(np.stack(layers, axis=-1), 0, None)


def _stretch(array, high):
    return np.clip(array / high, 0, 1)


def _overlay(base, classes):
    shown = base.copy()
    for code, color in CLASS_COLORS.items():
        hit = classes == code
        shown[hit] = 0.3 * shown[hit] + 0.7 * np.array(color)
    return shown


def _non_clear(classes):
    valid = classes != 255
    return float((classes[valid] != 0).mean() * 100) if valid.any() else 0.0


def comparison_figure(scene: SceneBands, summary: dict, out_png, *, max_side: int = 1100, show: bool = False):
    """Una fila: el original como compuesto SWIR y luego un panel por método sobre la misma imagen.
    Las bandas SWIR solo se usan para mostrar; los modelos leen sus propias entradas."""
    import matplotlib.pyplot as plt
    window = Window10(**summary["window"])
    swir = _stretch(overview_bands(scene, ("B11", "B8A", "B04"), window, max_side), 0.45)
    panels = [("Original · SWIR B11 B8A B4", swir)]
    for method, result in summary["methods"].items():
        files = result["files"]
        if "classes" in files:
            classes = read_overview(files["classes"], max_side)
            panels.append((f"{method_title(method)} · nubes/sombra {_non_clear(classes):.1f}%", _overlay(swir, classes)))
        else:
            clear = read_overview(files["clear"], max_side)
            excluded = np.where(clear == 255, 255, np.where(clear == 0, 1, 0)).astype("uint8")
            excluded_codes = ",".join(str(code) for code in result.get("excluded_classes", []))
            panels.append((f"{method_title(method)} · excluido {_non_clear(excluded):.1f}%\nclases {excluded_codes}",
                           _overlay(swir, excluded)))
    figure, axes = plt.subplots(1, len(panels), figsize=(min(6.2 * len(panels), 30), 6.9 * min(6.2 * len(panels), 30) / (6.2 * len(panels))), squeeze=False)
    for axis, (title, image) in zip(axes[0], panels):
        axis.imshow(image, interpolation="nearest")
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.suptitle(f"{summary['product_id']}\nrojo nube gruesa o excluido · amarillo nube fina · azul sombra", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, .92))
    figure.savefig(out_png, dpi=110)
    if show:
        plt.show()
    plt.close(figure)
    return str(out_png)
