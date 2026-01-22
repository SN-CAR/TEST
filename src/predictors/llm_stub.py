# src/predictors/llm_stub.py
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BasePredictor, PredictorOutput


class LLMStubPredictor(BasePredictor):
    """
    A deterministic stub that mimics an LLM-based predictor interface.

    This module does not call external APIs and can be used for offline experiments.
    Evidence is masked mean pooled token embeddings.
    """
    def __init__(
        self,
        num_classes: int,
        vocab_size: int,
        model_dim: int = 256,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__(num_classes=num_classes, evidence_dim=model_dim)
        self.pad_id = int(pad_id)
        self.embed = nn.Embedding(vocab_size, model_dim, padding_idx=self.pad_id)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(model_dim, num_classes)

    def forward(self, token_ids: torch.LongTensor, attention_mask: torch.BoolTensor) -> PredictorOutput:
        x = self.embed(token_ids)
        x = self.dropout(x)

        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        evidence = (x * mask).sum(dim=1) / denom

        logits = self.classifier(evidence)
        return PredictorOutput(logits=logits, evidence=evidence)
