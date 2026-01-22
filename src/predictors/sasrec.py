# src/predictors/sasrec.py
from __future__ import annotations

import torch
import torch.nn as nn

from .base import BasePredictor, PredictorOutput


def _causal_attention_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)


class SASRecPredictor(BasePredictor):
    """
    A compact SASRec-style predictor with causal self-attention.
    Evidence is the hidden state at the last non-padding position.
    """
    def __init__(
        self,
        num_classes: int,
        vocab_size: int,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.1,
        pad_id: int = 0,
        max_len: int = 512,
    ):
        super().__init__(num_classes=num_classes, evidence_dim=model_dim)
        self.pad_id = int(pad_id)
        self.max_len = int(max_len)
        self.model_dim = int(model_dim)

        self.embed = nn.Embedding(vocab_size, model_dim, padding_idx=self.pad_id)
        self.pos = nn.Embedding(self.max_len, model_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(model_dim, num_classes)

    def forward(self, token_ids: torch.LongTensor, attention_mask: torch.BoolTensor) -> PredictorOutput:
        bsz, seqlen = token_ids.shape
        if seqlen > self.max_len:
            token_ids = token_ids[:, : self.max_len]
            attention_mask = attention_mask[:, : self.max_len]
            seqlen = token_ids.shape[1]

        pos_ids = torch.arange(seqlen, device=token_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.embed(token_ids) + self.pos(pos_ids)
        x = self.dropout(x)

        key_padding_mask = ~attention_mask  # True means pad
        attn_mask = _causal_attention_mask(seqlen, token_ids.device)  # True means blocked

        h = self.encoder(x, mask=attn_mask, src_key_padding_mask=key_padding_mask)  # [B, T, D]

        lengths = attention_mask.long().sum(dim=1).clamp(min=1)  # [B]
        last_idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, self.model_dim)  # [B,1,D]
        evidence = h.gather(dim=1, index=last_idx).squeeze(1)  # [B,D]

        logits = self.classifier(evidence)
        return PredictorOutput(logits=logits, evidence=evidence)
