# src/core/losses.py
from __future__ import annotations

import torch
import torch.nn.functional as F


def classification_loss(final_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(final_logits, labels)


def entropy_regularizer(weights: torch.Tensor, coeff: float = 0.0) -> torch.Tensor:
    if coeff == 0.0:
        return weights.new_tensor(0.0)
    w = weights.clamp(min=1e-8)
    ent = -(w * w.log()).sum(dim=1).mean()
    return coeff * ent
