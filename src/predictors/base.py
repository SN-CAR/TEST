# src/predictors/base.py
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PredictorOutput:
    logits: torch.Tensor     # [B, C]
    evidence: torch.Tensor   # [B, d_m]


class BasePredictor(nn.Module):
    """
    Unified interface for predictors used by SN-CAR.
    """
    def __init__(self, num_classes: int, evidence_dim: int):
        super().__init__()
        self.num_classes = int(num_classes)
        self.evidence_dim = int(evidence_dim)

    def forward(self, token_ids: torch.LongTensor, attention_mask: torch.BoolTensor) -> PredictorOutput:
        raise NotImplementedError
