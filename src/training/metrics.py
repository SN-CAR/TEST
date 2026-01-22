# src/training/metrics.py
from __future__ import annotations

import torch


def accuracy(pred: torch.Tensor, label: torch.Tensor) -> float:
    pred_id = pred.argmax(dim=-1)
    return (pred_id == label).float().mean().item()


def macro_f1(pred: torch.Tensor, label: torch.Tensor, num_classes: int) -> float:
    pred_id = pred.argmax(dim=-1)
    C = int(num_classes)

    f1s = []
    for c in range(C):
        tp = ((pred_id == c) & (label == c)).sum().item()
        fp = ((pred_id == c) & (label != c)).sum().item()
        fn = ((pred_id != c) & (label == c)).sum().item()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    return float(sum(f1s) / max(1, C))
