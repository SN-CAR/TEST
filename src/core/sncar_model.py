# src/core/sncar_model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn

from src.predictors.base import PredictorOutput
from .evidence import EvidenceProjector, ConfidenceCalibrator
from .interactions import SupportChallenge
from .reliability import ReliabilityModule
from .consensus import ConsensusModule


@dataclass
class SNCAROutput:
    final_logits: torch.Tensor         # [B,C]
    predictor_logits: torch.Tensor     # [B,M,C]
    alpha: torch.Tensor                # [B,M,C]
    beta_pos: torch.Tensor             # [B,M,C]
    beta_neg: torch.Tensor             # [B,M,C]
    gamma: torch.Tensor                # [B,M,C]
    weights: torch.Tensor              # [B,M,C]
    S_pos: torch.Tensor                # [B,M,M]
    S_neg: torch.Tensor                # [B,M,M]


class SNCAR(nn.Module):
    """SN-CAR top module."""
    def __init__(
        self,
        predictors: nn.ModuleList,
        num_classes: int,
        D: int = 128,
        alpha_calibration: str = "sigmoid",
        learnable_lambdas: bool = True,
        lambda_init=(1.0, 1.0, 1.0),
        rho_init: str = "uniform",
    ):
        super().__init__()
        if len(predictors) < 2:
            raise ValueError("SN-CAR requires at least 2 predictors.")
        self.predictors = predictors
        self.M = len(predictors)
        self.C = int(num_classes)
        self.D = int(D)

        in_dims = [int(p.evidence_dim) for p in predictors]
        self.projector = EvidenceProjector(in_dims=in_dims, D=self.D)
        self.calibrator = ConfidenceCalibrator(mode=alpha_calibration)
        self.interactions = SupportChallenge(D=self.D)
        self.reliability = ReliabilityModule(num_predictors=self.M, rho_init=rho_init)
        self.consensus = ConsensusModule(learnable_lambdas=learnable_lambdas, lambda_init=lambda_init)

    def forward(self, token_ids: torch.LongTensor, attention_mask: torch.BoolTensor) -> SNCAROutput:
        pred_logits: List[torch.Tensor] = []
        evidences: List[torch.Tensor] = []
        alphas: List[torch.Tensor] = []

        for pred in self.predictors:
            out: PredictorOutput = pred(token_ids, attention_mask)
            if out.logits.shape[-1] != self.C:
                raise ValueError("Predictor num_classes mismatch.")
            pred_logits.append(out.logits)
            evidences.append(out.evidence)
            alphas.append(self.calibrator(out.logits))

        logits_stacked = torch.stack(pred_logits, dim=1)  # [B,M,C]
        alpha = torch.stack(alphas, dim=1)                # [B,M,C]

        zs = self.projector(evidences)                    # list of [B,D]
        S_pos, S_neg = self.interactions(zs)             # [B,M,M]

        beta_pos, beta_neg = self.reliability(S_pos, S_neg, alpha)  # [B,M,C]

        gamma, w, final_logits = self.consensus(
            logits=logits_stacked,
            alpha=alpha,
            beta_pos=beta_pos,
            beta_neg=beta_neg,
        )

        return SNCAROutput(
            final_logits=final_logits,
            predictor_logits=logits_stacked,
            alpha=alpha,
            beta_pos=beta_pos,
            beta_neg=beta_neg,
            gamma=gamma,
            weights=w,
            S_pos=S_pos,
            S_neg=S_neg,
        )
