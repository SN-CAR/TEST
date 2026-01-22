# src/training/disagreement.py
from __future__ import annotations

import torch


def predictor_disagreement_entropy(predictor_logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(predictor_logits, dim=-1)      # [B,M,C]
    mean_p = probs.mean(dim=1).clamp(min=1e-8)           # [B,C]
    ent = -(mean_p * mean_p.log()).sum(dim=-1)           # [B]
    return ent


def assign_quantile_bins(scores: torch.Tensor, num_bins: int = 4) -> torch.Tensor:
    if scores.numel() == 0:
        return scores.new_zeros((0,), dtype=torch.long)

    qs = []
    for k in range(1, num_bins):
        qs.append(torch.quantile(scores, k / num_bins))
    q = torch.stack(qs) if len(qs) > 0 else None

    bins = torch.zeros_like(scores, dtype=torch.long)
    if q is None:
        return bins
    for i in range(num_bins - 1):
        bins = bins + (scores > q[i]).long()
    return bins
