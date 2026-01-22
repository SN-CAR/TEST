# src/training/trainer.py
from __future__ import annotations

import os
from typing import Any, Dict

import torch
import torch.nn as nn

from src.core.losses import classification_loss, entropy_regularizer
from src.utils.serialization import save_checkpoint, save_run_meta


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        out_dir: str,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        entropy_coeff: float = 0.0,
    ):
        self.model = model
        self.device = device
        self.out_dir = out_dir
        self.entropy_coeff = float(entropy_coeff)

        params = [p for p in model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise ValueError("No trainable parameters found. Check predictors.freeze and SN-CAR params.")
        self.optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))

    def train_one_epoch(self, dataloader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_reg = 0.0
        steps = 0

        for batch in dataloader:
            token_ids = batch.token_ids.to(self.device)
            attention_mask = batch.attention_mask.to(self.device)
            labels = batch.labels.to(self.device)

            out = self.model(token_ids, attention_mask)
            ce = classification_loss(out.final_logits, labels)
            reg = entropy_regularizer(out.weights, coeff=self.entropy_coeff)
            loss = ce + reg

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += float(loss.item())
            total_ce += float(ce.item())
            total_reg += float(reg.item())
            steps += 1

        denom = max(1, steps)
        return {"loss": total_loss / denom, "ce": total_ce / denom, "reg": total_reg / denom}

    def fit(self, train_loader, valid_loader, evaluator, epochs: int, early_stop_patience: int = 3) -> Dict[str, Any]:
        best_metric = -1.0
        best_epoch = -1
        patience = int(early_stop_patience)
        bad_epochs = 0

        history = {"train": [], "valid": []}

        for epoch in range(1, int(epochs) + 1):
            train_stats = self.train_one_epoch(train_loader)
            valid_stats = evaluator.evaluate(self.model, valid_loader, self.device)

            history["train"].append({"epoch": epoch, **train_stats})
            history["valid"].append({"epoch": epoch, **valid_stats})

            key = "macro_f1" if "macro_f1" in valid_stats else "accuracy"
            score = float(valid_stats[key])

            if score > best_metric:
                best_metric = score
                best_epoch = epoch
                bad_epochs = 0
                save_checkpoint(
                    os.path.join(self.out_dir, "best.pt"),
                    self.model,
                    self.optimizer,
                    extra={"epoch": epoch, "score": score},
                )
            else:
                bad_epochs += 1

            save_checkpoint(
                os.path.join(self.out_dir, "last.pt"),
                self.model,
                self.optimizer,
                extra={"epoch": epoch, "score": score},
            )

            if bad_epochs >= patience:
                break

        meta = {"best_epoch": best_epoch, "best_score": best_metric, "history": history}
        save_run_meta(self.out_dir, meta)
        return meta
