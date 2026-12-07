"""Paquetes de Python que necesita el pipeline."""
from __future__ import annotations

import importlib
import subprocess
import sys

PACKAGES = ("rasterio>=1.4", "requests", "pystac-client", "google-cloud-storage>=2.16,<4", "psutil")
PREVIEW_PACKAGES = ("matplotlib", "numpy")


def install_dependencies(preview: bool = False):
    print("Preparando dependencias de Python…", flush=True)
    packages = PACKAGES + (PREVIEW_PACKAGES if preview else ())
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    importlib.invalidate_caches()


def ensure_gcs_client():
    try:
        import google.cloud.storage  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "google-cloud-storage>=2.16,<4"],
                       check=True)
        importlib.invalidate_caches()


def ensure_catalog_client():
    try:
        import pystac_client  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pystac-client"], check=True)
        importlib.invalidate_caches()


MASK_PACKAGES = {
    "scl": (),
    "cloudsen12": ("cloudsen12_models==1.0.2",),
    "omnicloudmask": ("omnicloudmask==1.8.0",),
}


def install_mask_dependencies(methods):
    packages = ["rasterio>=1.4", "numpy", "matplotlib", "psutil", "pyproj"]
    for method in methods:
        packages += MASK_PACKAGES[method]
    print("Preparando dependencias de Python…", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    importlib.invalidate_caches()


def install_region_dependencies():
    packages = ["rasterio>=1.4", "numpy", "psutil", "geopandas", "shapely", "pyogrio", "gdown"]
    print("Preparando dependencias de Python…", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    importlib.invalidate_caches()


def install_panel_dependencies():
    """Incluye el canvas independiente de dibujo y clasificación en la preparación de Colab."""
    install_region_dependencies()
    packages = ["ipywidgets>=8,<9", "folium>=0.20,<1", "matplotlib", "pandas", "requests", "tqdm",
                "pystac-client", "scikit-learn", "joblib", "earthengine-api"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    importlib.invalidate_caches()
