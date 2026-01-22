# src/utils/device.py
from __future__ import annotations

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def get_device(name: str = "cuda"):
    if torch is None:
        raise RuntimeError("PyTorch is required to run this project.")
    name = (name or "cuda").lower()
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
