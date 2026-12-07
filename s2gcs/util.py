"""Utilidades pequeñas compartidas por los módulos."""
from __future__ import annotations

import random
import re
import uuid
from datetime import datetime, timezone


def backoff_seconds(attempt: int) -> float:
    return min(60.0, 2 ** attempt + random.random())


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{uuid.uuid4().hex[:12]}"
