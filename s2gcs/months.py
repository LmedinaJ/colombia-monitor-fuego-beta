"""Utilidades de texto de meses compartidas por el monitor y el código de mosaicos."""
from __future__ import annotations

from datetime import date


def month_range(month: str) -> tuple[str, str]:
    """'2026-01' -> ('2026-01-01', '2026-02-01')"""
    first = date.fromisoformat(month + "-01")
    following = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
    return first.isoformat(), following.isoformat()
