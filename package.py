"""Arma el ZIP para Colab, con el canvas de entrenamiento independiente incluido."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
NAME = "s2_gcs_pipeline"  # nombre de la carpeta dentro del ZIP (el notebook lo espera)


def build_archive(target=None):
    target = Path(target) if target else ROOT / (NAME + ".zip")
    canvas = ROOT / "s2gcs/_canvas_core.py"
    if not canvas.is_file():
        raise FileNotFoundError("No se encontró el módulo del canvas para incluirlo en el ZIP.")
    skip = {"__pycache__", "venv", "__MACOSX"}
    files = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if (path.is_file() and not path.is_symlink() and path != canvas
                and relative.as_posix() != "s2gcs/_canvas_core.py"
                and not any(p.startswith(".") or p in skip for p in relative.parts)
                and relative.parts[:2] != ("validation", "results")
                and path.suffix not in {".pyc", ".pyo", ".zip", ".pem", ".key"}):
            files.append((path, NAME + "/" + relative.as_posix()))
    files.append((canvas, NAME + "/s2gcs/_canvas_core.py"))
    partial = target.with_suffix(".partial.zip")
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=9) as archive:
            for path, name in files:
                archive.write(path, name)
        with ZipFile(partial) as archive:
            if archive.testzip() is not None:
                raise ValueError("El ZIP no superó la comprobación de integridad.")
            for path, name in files:
                if archive.read(name) != path.read_bytes():
                    raise ValueError(f"El ZIP no coincide con {name}.")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    result = build_archive()
    print(f"ZIP listo y verificado: {result} ({result.stat().st_size:,} bytes)")
