# src/core/reliability.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ReliabilityModule(nn.Module):
    """Reliability modulation and aggregation for beta_pos and beta_neg."""
    def __init__(self, num_predictors: int, rho_init: str = "uniform"):
        super().__init__()
        M = int(num_predictors)
        if M <= 0:
            raise ValueError("num_predictors must be positive.")
        rho_init = (rho_init or "uniform").lower()
        if rho_init == "uniform":
            init = torch.zeros(M)
        elif rho_init == "high":
            init = torch.ones(M) * 1.5
        elif rho_init == "low":
            init = torch.ones(M) * -1.5
        else:
            raise ValueError("rho_init must be one of: uniform/high/low.")
        self.rho_logit = nn.Parameter(init)

    def rho(self) -> torch.Tensor:
        return torch.sigmoid(self.rho_logit)

    def forward(self, S_pos: torch.Tensor, S_neg: torch.Tensor, alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = S_pos.shape
        _, _, C = alpha.shape

        rho = self.rho().to(alpha.device)            # [M]
        rho_peer = rho.view(1, 1, M, 1)              # [1,1,M,1]
        alpha_peer = alpha.unsqueeze(1)              # [B,1,M,C]

        Spos = S_pos.unsqueeze(-1)                   # [B,M,M,1]
        Sneg = S_neg.unsqueeze(-1)                   # [B,M,M,1]

        eye = torch.eye(M, device=alpha.device, dtype=torch.bool).view(1, M, M, 1)
        Spos = Spos.masked_fill(eye, 0.0)
        Sneg = Sneg.masked_fill(eye, 0.0)

        beta_pos = (rho_peer * Spos * alpha_peer).sum(dim=2)  # [B,M,C]
        beta_neg = (rho_peer * Sneg * alpha_peer).sum(dim=2)  # [B,M,C]
        return beta_pos, beta_neg
