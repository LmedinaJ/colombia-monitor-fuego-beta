"""Segundos gastados por paso de un compuesto de tile, sumados entre los hilos de trabajo."""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager


class Timings:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.seconds, self.counts = defaultdict(float), defaultdict(int)

    def add(self, name: str, seconds: float):
        with self._lock:
            self.seconds[name] += seconds

    def count(self, name: str, n: int = 1):
        with self._lock:
            self.counts[name] += n

    @contextmanager
    def measure(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(seconds={name: round(value, 2) for name, value in self.seconds.items()},
                        counts=dict(self.counts))


TIMINGS = Timings()


def format_timings(snapshot: dict, wall_s: float) -> str:
    """Una línea: cada paso con sus segundos y su proporción del tiempo ocupado. Con varios trabajadores el tiempo ocupado
    (suma entre hilos) es mayor que el tiempo de reloj."""
    seconds = snapshot["seconds"]
    busy = sum(seconds.values()) or 1.0
    steps = " · ".join(f"{name} {value:.0f} s ({value / busy:.0%})"
                       for name, value in sorted(seconds.items(), key=lambda item: -item[1]))
    counts = snapshot["counts"]
    extra = (f" · lecturas escena-ventana {counts.get('scene_windows', 0)}, sin solape {counts.get('scenes_skipped', 0)}, "
             f"sin píxeles útiles (solo SCL) {counts.get('scene_windows_unusable', 0)}")
    return f"tiempo por paso (suma de hilos {busy:.0f} s, reloj {wall_s:.0f} s): {steps}{extra}"
