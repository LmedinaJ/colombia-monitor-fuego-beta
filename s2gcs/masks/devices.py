"""Elección del dispositivo de torch."""
from __future__ import annotations


def resolve_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
