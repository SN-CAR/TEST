# src/training/evaluator.py
from __future__ import annotations

from typing import Any, Dict

import torch

from src.training.metrics import accuracy, macro_f1
from src.training.disagreement import predictor_disagreement_entropy, assign_quantile_bins
from src.training.amazon_deceptive import split_by_deceptive


class Evaluator:
    def __init__(
        self,
        num_classes: int,
        report_macro_f1: bool = True,
        disagreement_bins: int = 4,
        amazon_deceptive_eval: bool = False,
        amazon_deceptive_field: str = "is_deceptive",
    ):
        self.C = int(num_classes)
        self.report_macro_f1 = bool(report_macro_f1)
        self.disagreement_bins = int(disagreement_bins)
        self.amazon_deceptive_eval = bool(amazon_deceptive_eval)
        self.amazon_deceptive_field = str(amazon_deceptive_field)

    @torch.no_grad()
    def evaluate(self, model, dataloader, device: torch.device) -> Dict[str, Any]:
        model.eval()
        all_acc = []
        all_f1 = []

        bucket_correct = [0 for _ in range(self.disagreement_bins)]
        bucket_total = [0 for _ in range(self.disagreement_bins)]

        deceptive_correct = 0
        deceptive_total = 0
        normal_correct = 0
        normal_total = 0

        for batch in dataloader:
            token_ids = batch.token_ids.to(device)
            attention_mask = batch.attention_mask.to(device)
            labels = batch.labels.to(device)

            out = model(token_ids, attention_mask)
            logits = out.final_logits

            all_acc.append(accuracy(logits, labels))
            if self.report_macro_f1:
                all_f1.append(macro_f1(logits, labels, self.C))

            ent = predictor_disagreement_entropy(out.predictor_logits)
            bins = assign_quantile_bins(ent, num_bins=self.disagreement_bins)

            pred = logits.argmax(dim=-1)
            correct = (pred == labels).long()

            for b in range(self.disagreement_bins):
                mask_b = (bins == b)
                bucket_correct[b] += int(correct[mask_b].sum().item())
                bucket_total[b] += int(mask_b.sum().item())

            if self.amazon_deceptive_eval:
                group_mask = split_by_deceptive(batch.meta, field=self.amazon_deceptive_field).to(device)
                normal_mask = ~group_mask

                deceptive_total += int(group_mask.sum().item())
                normal_total += int(normal_mask.sum().item())

                deceptive_correct += int(((pred == labels) & group_mask).sum().item())
                normal_correct += int(((pred == labels) & normal_mask).sum().item())

        metrics: Dict[str, Any] = {
            "accuracy": float(sum(all_acc) / max(1, len(all_acc))),
        }
        if self.report_macro_f1:
            metrics["macro_f1"] = float(sum(all_f1) / max(1, len(all_f1)))

        bucket_acc = []
        for b in range(self.disagreement_bins):
            acc_b = bucket_correct[b] / bucket_total[b] if bucket_total[b] > 0 else 0.0
            bucket_acc.append(acc_b)
        metrics["disagreement_bucket_acc"] = bucket_acc

        if self.amazon_deceptive_eval:
            deceptive_acc = deceptive_correct / deceptive_total if deceptive_total > 0 else 0.0
            normal_acc = normal_correct / normal_total if normal_total > 0 else 0.0
            metrics["amazon_normal_acc"] = float(normal_acc)
            metrics["amazon_deceptive_acc"] = float(deceptive_acc)
            metrics["amazon_perf_drop"] = float(normal_acc - deceptive_acc)
            metrics["amazon_deceptive_ratio"] = float(deceptive_total / max(1, (deceptive_total + normal_total)))

        return metrics
