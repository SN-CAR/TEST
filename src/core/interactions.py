# src/core/interactions.py
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cosine_sim(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = F.normalize(a, dim=-1, eps=eps)
    b = F.normalize(b, dim=-1, eps=eps)
    return (a * b).sum(dim=-1)


class SupportChallenge(nn.Module):
    """Compute support and challenge strengths between predictors."""
    def __init__(self, D: int, challenge: str = "bilinear_relu"):
        super().__init__()
        self.D = int(D)
        challenge = (challenge or "bilinear_relu").lower()
        if challenge not in ("bilinear_relu",):
            raise ValueError("challenge_sim only supports 'bilinear_relu' in this implementation.")
        self.U = nn.Parameter(torch.empty(self.D, self.D))
        nn.init.xavier_uniform_(self.U)

    def support(self, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
        return torch.relu(_cosine_sim(zi, zj))

    def challenge(self, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
        proj = zi @ self.U
        score = (proj * zj).sum(dim=-1)
        return torch.relu(score)

    def forward(self, zs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        M = len(zs)
        if M < 2:
            raise ValueError("At least two predictors are required.")
        B = zs[0].shape[0]
        S_pos = zs[0].new_zeros((B, M, M))
        S_neg = zs[0].new_zeros((B, M, M))

        for i in range(M):
            for j in range(M):
                if i == j:
                    continue
                S_pos[:, i, j] = self.support(zs[i], zs[j])
                S_neg[:, i, j] = self.challenge(zs[i], zs[j])
        return S_pos, S_neg
