"""Objetos compartidos por el trabajo de escena y el ejecutor del lote."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .reports import EventLog


@dataclass
class RunContext:
    settings: Settings
    run_id: str
    run_dir: Path
    scenes_dir: Path
    log: EventLog
    client: object | None
