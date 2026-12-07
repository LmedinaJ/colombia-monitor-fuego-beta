"""Corrida automática de un mes: escenas, modelo, clasificación, GCS y GEE. Lee monitor.toml.

  uv run python monitor.py --plan                       lo que haría, sin hacerlo
  uv run python monitor.py                              corre lo que dice monitor.toml
  uv run python monitor.py --mes 2025-02 --regiones 1 3 --max-escenas 1
  uv run python monitor.py --reemplazar                 clasifica otra vez lo que ya está en GCS
  uv run python monitor.py --modelos                    lista los modelos que hay en GCS

Las opciones de la línea de comandos cambian lo que dice el archivo solo en esa corrida.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from s2gcs.monitor_config import MonitorConfigError, load_monitor_config  # noqa: E402


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(HERE / "monitor.toml"))
    parser.add_argument("--mes", help="AAAA-MM")
    parser.add_argument("--regiones", nargs="+", help="números de región, o todas")
    parser.add_argument("--max-escenas", type=int, help="escenas por región")
    parser.add_argument("--gee", choices=("prueba", "crear"))
    parser.add_argument("--reemplazar", action="store_true", help="clasifica otra vez las escenas que ya están en GCS")
    parser.add_argument("--plan", action="store_true", help="muestra lo que haría y no hace nada")
    parser.add_argument("--modelos", action="store_true", help="lista los modelos de GCS y termina")
    return parser.parse_args(argv)


def regions_from(values):
    if values is None:
        return None
    if len(values) == 1 and values[0].lower() == "todas":
        return "todas"
    try:
        return [int(v) for v in values]
    except ValueError:
        raise MonitorConfigError("--regiones debe ser una lista de números o la palabra todas.") from None


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        config = load_monitor_config(args.config, mes=args.mes, regiones=regions_from(args.regiones),
                                     max_escenas=args.max_escenas, gee=args.gee, reemplazar=args.reemplazar)
    except MonitorConfigError as exc:
        print(f"Configuración inválida:\n{exc}", file=sys.stderr)
        raise SystemExit(2)

    from s2gcs.gcs import authenticate
    try:
        client = authenticate(config.rutas.proyecto, read_only=True)
        write_client = authenticate(config.rutas.proyecto)
    except RuntimeError as exc:
        print(f"{exc}\nEn esta máquina: gcloud auth application-default login", file=sys.stderr)
        raise SystemExit(2)

    if args.modelos:
        from s2gcs.fire_rf import list_models
        models = list_models(client, config.rutas.modelos)
        if not models:
            print(f"No hay modelos en {config.rutas.modelos}.\n"
                  "Con entrenar_si_falta = true en monitor.toml, la corrida entrena uno con la carpeta muestras.")
        for row in models:
            print(f"{row['name']:40s} {row['size_mb']:6.1f} MB  {row['updated']:%Y-%m-%d}" if row["updated"]
                  else f"{row['name']:40s} {row['size_mb']:6.1f} MB")
        return

    from s2gcs import monitor
    try:
        if args.plan:
            print(monitor.plan(config, client, log).to_string(index=False))
            return
        ee = None
        if config.salida.gee == "crear":
            import ee
            try:
                ee.Initialize(project=config.rutas.gee_proyecto)
            except Exception as exc:
                print(f"No se pudo iniciar Earth Engine: {exc}\nEn esta máquina: "
                      "uv run python -c \"import ee; ee.Authenticate()\"", file=sys.stderr)
                raise SystemExit(2)
        report = monitor.run_monitor(config, client, write_client, ee=ee, log=log)
    except MonitorConfigError as exc:
        print(f"Configuración inválida:\n{exc}", file=sys.stderr)
        raise SystemExit(2)
    print("\n" + report.to_string(index=False))
    if "error" in report and report["error"].fillna("").astype(bool).any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
