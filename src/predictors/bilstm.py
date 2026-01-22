# src/predictors/bilstm.py
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BasePredictor, PredictorOutput


class BiLSTMPredictor(BasePredictor):
    """
    A compact BiLSTM predictor that produces both logits and evidence.
    Evidence is the masked mean-pooled hidden states.
    """
    def __init__(
        self,
        num_classes: int,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__(num_classes=num_classes, evidence_dim=2 * hidden_dim)
        self.pad_id = int(pad_id)

        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=self.pad_id)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, token_ids: torch.LongTensor, attention_mask: torch.BoolTensor) -> PredictorOutput:
        x = self.embed(token_ids)  # [B, T, E]
        h, _ = self.lstm(x)        # [B, T, 2H]
        h = self.dropout(h)

        mask = attention_mask.unsqueeze(-1).to(h.dtype)  # [B, T, 1]
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = (h * mask).sum(dim=1) / denom  # [B, 2H]

        logits = self.classifier(pooled)  # [B, C]
        return PredictorOutput(logits=logits, evidence=pooled)
