# src/training/exporter.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

import json
import os
import torch

from src.utils.io import ensure_dir


def _to_list(x: torch.Tensor):
    return x.detach().cpu().tolist()


class AnalysisExporter:
    """Export per-sample internal states for interpretability."""
    def __init__(self, path: str):
        self.path = path
        ensure_dir(os.path.dirname(path))
        self.f = open(path, "w", encoding="utf-8")

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None

    def write_batch(
        self,
        ids: List[str],
        labels: torch.Tensor,
        final_logits: torch.Tensor,
        predictor_logits: torch.Tensor,
        alpha: torch.Tensor,
        beta_pos: torch.Tensor,
        beta_neg: torch.Tensor,
        gamma: torch.Tensor,
        weights: torch.Tensor,
        S_pos: torch.Tensor,
        S_neg: torch.Tensor,
        meta: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        B = labels.shape[0]
        pred = final_logits.argmax(dim=-1)

        for i in range(B):
            obj: Dict[str, Any] = {
                "id": ids[i],
                "label": int(labels[i].item()),
                "pred": int(pred[i].item()),
                "final_logits": _to_list(final_logits[i]),
                "predictor_logits": _to_list(predictor_logits[i]),
                "alpha": _to_list(alpha[i]),
                "beta_pos": _to_list(beta_pos[i]),
                "beta_neg": _to_list(beta_neg[i]),
                "gamma": _to_list(gamma[i]),
                "weights": _to_list(weights[i]),
                "S_pos": _to_list(S_pos[i]),
                "S_neg": _to_list(S_neg[i]),
            }
            if meta is not None and i < len(meta):
                obj["meta"] = meta[i]
            self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.f.flush()
