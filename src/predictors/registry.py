# src/predictors/registry.py
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from .base import BasePredictor
from .bilstm import BiLSTMPredictor
from .plm_encoder import TinyTransformerPredictor
from .sasrec import SASRecPredictor
from .bert4rec import BERT4RecPredictor
from .llm_stub import LLMStubPredictor


def _build_one(spec: Dict[str, Any], num_classes: int, vocab_size: int, pad_id: int) -> BasePredictor:
    name = str(spec["name"]).lower()
    kwargs = dict(spec.get("kwargs", {}))

    if name == "bilstm":
        return BiLSTMPredictor(
            num_classes=num_classes,
            vocab_size=vocab_size,
            pad_id=pad_id,
            **kwargs,
        )
    if name in ("plm_encoder", "tiny_transformer", "transformer"):
        return TinyTransformerPredictor(
            num_classes=num_classes,
            vocab_size=vocab_size,
            pad_id=pad_id,
            **kwargs,
        )
    if name == "sasrec":
        return SASRecPredictor(
            num_classes=num_classes,
            vocab_size=vocab_size,
            pad_id=pad_id,
            **kwargs,
        )
    if name == "bert4rec":
        return BERT4RecPredictor(
            num_classes=num_classes,
            vocab_size=vocab_size,
            pad_id=pad_id,
            **kwargs,
        )
    if name in ("llm_stub", "llm"):
        return LLMStubPredictor(
            num_classes=num_classes,
            vocab_size=vocab_size,
            pad_id=pad_id,
            **kwargs,
        )

    raise ValueError(f"Unknown predictor name: {name}")


def build_predictor_pool(
    predictors_cfg: Dict[str, Any],
    num_classes: int,
    vocab_size: int,
    pad_id: int,
    device: torch.device,
) -> Tuple[nn.ModuleList, bool]:
    """Build a predictor pool. Optionally loads checkpoints and freezes parameters."""
    freeze = bool(predictors_cfg.get("freeze", True))
    pool_cfg = predictors_cfg.get("pool", [])
    if not isinstance(pool_cfg, list) or len(pool_cfg) == 0:
        raise ValueError("predictors.pool must be a non-empty list.")

    pool = nn.ModuleList()
    for spec in pool_cfg:
        pred = _build_one(spec, num_classes=num_classes, vocab_size=vocab_size, pad_id=pad_id)

        ckpt = spec.get("ckpt")
        if ckpt:
            payload = torch.load(ckpt, map_location="cpu")
            state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
            pred.load_state_dict(state, strict=False)

        pred.to(device)

        if freeze:
            for p in pred.parameters():
                p.requires_grad = False
            pred.eval()

        pool.append(pred)

    return pool, freeze
