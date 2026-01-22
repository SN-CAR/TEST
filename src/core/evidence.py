# src/core/evidence.py
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidenceProjector(nn.Module):
    """Align heterogeneous evidence vectors into a shared D-dimensional space."""
    def __init__(self, in_dims: List[int], D: int):
        super().__init__()
        self.D = int(D)
        self.proj = nn.ModuleList([nn.Linear(d_in, self.D) for d_in in in_dims])
        self.ln = nn.ModuleList([nn.LayerNorm(self.D) for _ in in_dims])

    def forward(self, evidences: List[torch.Tensor]) -> List[torch.Tensor]:
        zs: List[torch.Tensor] = []
        if len(evidences) != len(self.proj):
            raise ValueError("Mismatch: evidences vs projectors.")
        for e, W, ln in zip(evidences, self.proj, self.ln):
            z = ln(W(e))
            zs.append(z)
        return zs


class ConfidenceCalibrator(nn.Module):
    """Convert predictor logits into calibrated self-confidence alpha_{m,c}."""
    def __init__(self, mode: str = "sigmoid"):
        super().__init__()
        mode = (mode or "sigmoid").lower()
        if mode not in ("sigmoid", "softmax"):
            raise ValueError("alpha_calibration must be 'sigmoid' or 'softmax'.")
        self.mode = mode

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "sigmoid":
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=-1)
