"""Impresión de recursos del entorno en la medida de lo posible, sin CUDA ni dependencias adicionales."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import Event, Thread


def configure_gdal_cache(fraction: float = 0.25, limit_mb: int = 16384):
    """Deja que GDAL conserve en memoria los bloques de archivo decodificados. Las ventanas vecinas leen una y otra vez
    los mismos bloques de un archivo de escena, y la caché por defecto de GDAL (5 % de la RAM) es menor que los bloques que toca
    una ventana, así que se decodifican varias veces. Debe correr antes de que GDAL se use por primera vez. Un GDAL_CACHE_MAX
    definido por el usuario se respeta. Devuelve los megabytes fijados, o None."""
    if os.environ.get("GDAL_CACHE_MAX"):
        return None
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None
    megabytes = int(min(total * fraction, limit_mb * 2 ** 20) / 2 ** 20)
    if megabytes < 1:
        return None
    os.environ["GDAL_CACHE_MAX"] = str(megabytes)
    return megabytes


class CpuUsage:
    """Tiempo de CPU ocupada del sistema, 0–100 % entre todos los núcleos, promediado entre impresiones."""

    def __init__(self):
        self.previous = None

    @staticmethod
    def counters():
        fields = Path("/proc/stat").read_text().splitlines()[0].split()
        if fields[0] != "cpu" or len(fields) < 5:
            raise ValueError("Missing aggregate CPU counters")
        # Los contadores de invitado ya están incluidos en user/nice. La espera de E/S es tiempo ocioso.
        values = [int(value) for value in fields[1:9]]
        return sum(values), values[3] + (values[4] if len(values) > 4 else 0)

    def __call__(self) -> str:
        try:
            if self.previous is None:
                self.previous = self.counters()
                time.sleep(0.1)  # Una primera muestra corta en lugar de un promedio desde el arranque.
            current = self.counters()
            total, idle = (now - before for now, before in zip(current, self.previous))
            self.previous = current
            if total <= 0 or idle < 0 or idle > total:
                return "CPU sistema: midiendo…"
            return f"CPU sistema {100 * (total - idle) / total:.1f}%"
        except (OSError, ValueError, IndexError):
            self.previous = None
            return "CPU sistema: no disponible"


def system_ram() -> str:
    """Memoria del sistema Linux/Colab en GiB, sin contar la memoria recuperable."""
    try:
        values = {key: int(value.split()[0]) for key, value in
                  (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
        total, available = values["MemTotal"], values["MemAvailable"]
        return f"RAM sistema {(total - available) / 1024**2:.1f}/{total / 1024**2:.1f} GiB"
    except (OSError, KeyError, ValueError):
        return "RAM sistema: no disponible"


def gpu_usage(command: str | None) -> str:
    """Utilización y VRAM de todo el dispositivo; una consulta fallida nunca interrumpe el mosaico."""
    if command is None:
        return "GPU: no disponible (nvidia-smi no encontrado)"
    try:
        result = subprocess.run(
            [command, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=3,
        )
        devices = []
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            index, name, utilization, used, total = (value.strip() for value in row)
            load = f"{float(utilization):g}%" if utilization not in ("[N/A]", "N/A") else "no disponible"
            try:
                memory = f"{float(used) / 1024:.2f}/{float(total) / 1024:.2f} GiB"
            except ValueError:
                memory = "no disponible"
            devices.append(f"GPU {index} {name}: uso {load} · VRAM {memory}")
        return " | ".join(devices) or "GPU: no disponible (sin dispositivos)"
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return "GPU: métricas no disponibles (consulta nvidia-smi falló)"


@contextmanager
def resource_monitor(interval: float = 600):
    """Imprime de inmediato, periódicamente durante las etapas largas y al salir; detiene el hilo también si hay errores."""
    stopped = Event()
    command = shutil.which("nvidia-smi")
    cpu_usage = CpuUsage()

    def snapshot(label):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Recursos ({label}) · "
              f"{cpu_usage()} | {system_ram()} | {gpu_usage(command)}", flush=True)

    def sample():
        while not stopped.wait(interval):
            snapshot("en curso")

    snapshot("inicio")
    worker = Thread(target=sample, name="mosaic-resources", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()
        snapshot("fin")
