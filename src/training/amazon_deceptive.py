# src/training/amazon_deceptive.py
from __future__ import annotations

from typing import Any, Dict, List

import torch


def split_by_deceptive(meta: List[Dict[str, Any]], field: str = "is_deceptive") -> torch.Tensor:
    mask = []
    for m in meta:
        mask.append(bool(m.get(field, False)))
    return torch.tensor(mask, dtype=torch.bool)
