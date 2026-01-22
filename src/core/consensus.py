# src/core/consensus.py
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConsensusModule(nn.Module):
    """Net credibility and predictor consensus."""
    def __init__(self, learnable_lambdas: bool = True, lambda_init=(1.0, 1.0, 1.0)):
        super().__init__()
        la, lp, ln = [float(x) for x in lambda_init]
        if learnable_lambdas:
            self.la_raw = nn.Parameter(torch.tensor(la).log().clamp(min=-10, max=10))
            self.lp_raw = nn.Parameter(torch.tensor(lp).log().clamp(min=-10, max=10))
            self.ln_raw = nn.Parameter(torch.tensor(ln).log().clamp(min=-10, max=10))
            self.learnable = True
        else:
            self.register_buffer("la_const", torch.tensor(la))
            self.register_buffer("lp_const", torch.tensor(lp))
            self.register_buffer("ln_const", torch.tensor(ln))
            self.learnable = False

    def lambdas(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.learnable:
            la = F.softplus(self.la_raw)
            lp = F.softplus(self.lp_raw)
            ln = F.softplus(self.ln_raw)
            return la, lp, ln
        return self.la_const, self.lp_const, self.ln_const

    def forward(
        self,
        logits: torch.Tensor,   # [B,M,C]
        alpha: torch.Tensor,    # [B,M,C]
        beta_pos: torch.Tensor, # [B,M,C]
        beta_neg: torch.Tensor, # [B,M,C]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        la, lp, ln = self.lambdas()
        gamma = la * alpha + lp * beta_pos - ln * beta_neg  # [B,M,C]
        w = torch.softmax(gamma, dim=1)
        F_final = (w * logits).sum(dim=1)  # [B,C]
        return gamma, w, F_final
