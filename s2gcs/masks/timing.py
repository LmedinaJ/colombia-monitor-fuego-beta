"""Tiempo gastado en cada paso."""
from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext


class Timings:
    def __init__(self):
        self.seconds = {}

    @contextmanager
    def track(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - started

    def rounded(self) -> dict:
        return {name: round(value, 2) for name, value in self.seconds.items()}


def track(timings, name: str):
    return nullcontext() if timings is None else timings.track(name)
