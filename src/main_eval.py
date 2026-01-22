# src/main_eval.py
from __future__ import annotations

import argparse
import os
from typing import Any, Dict

from src.utils.io import read_json
from src.utils.device import get_device
from src.utils.serialization import load_checkpoint

from src.datasets import MultiWOZ21Dataset, AmazonIntentDataset, build_dataloader
from src.predictors import build_predictor_pool
from src.core.sncar_model import SNCAR
from src.training import Evaluator


def build_dataset(name: str, path: str, max_len: int, pad_id: int):
    name = (name or "").lower()
    if name == "multiwoz21":
        return MultiWOZ21Dataset(path, max_len=max_len, pad_id=pad_id)
    if name == "amazon":
        return AmazonIntentDataset(path, max_len=max_len, pad_id=pad_id)
    raise ValueError(f"Unknown dataset name: {name}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate SN-CAR")
    parser.add_argument("--config", type=str, required=True, help="Path to a JSON config file.")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint. Default: <out_dir>/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["valid", "test"], help="Which split to evaluate.")
    args = parser.parse_args()

    cfg: Dict[str, Any] = read_json(args.config)
    device = get_device(cfg.get("device", "cuda"))

    dataset_cfg = cfg["dataset"]
    ds_name = dataset_cfg["name"]
    num_classes = int(dataset_cfg["num_classes"])
    max_len = int(dataset_cfg.get("max_len", 256))
    pad_id = int(dataset_cfg.get("pad_id", 0))
    vocab_size = int(dataset_cfg.get("vocab_size", 50000))

    split_path = dataset_cfg["valid_path"] if args.split == "valid" else dataset_cfg["test_path"]
    ds = build_dataset(ds_name, split_path, max_len=max_len, pad_id=pad_id)

    eval_cfg = cfg.get("eval", {})
    loader = build_dataloader(
        ds,
        batch_size=int(eval_cfg.get("batch_size", cfg.get("train", {}).get("batch_size", 64))),
        shuffle=False,
        num_workers=int(cfg.get("train", {}).get("num_workers", 0)),
    )

    predictors_cfg = cfg["predictors"]
    predictors, _ = build_predictor_pool(
        predictors_cfg=predictors_cfg,
        num_classes=num_classes,
        vocab_size=vocab_size,
        pad_id=pad_id,
        device=device,
    )

    sncar_cfg = cfg["sncar"]
    model = SNCAR(
        predictors=predictors,
        num_classes=num_classes,
        D=int(sncar_cfg.get("D", 128)),
        alpha_calibration=str(sncar_cfg.get("alpha_calibration", "sigmoid")),
        learnable_lambdas=bool(sncar_cfg.get("learnable_lambdas", True)),
        lambda_init=(
            float(sncar_cfg.get("lambda_init", {}).get("lambda_alpha", 1.0)),
            float(sncar_cfg.get("lambda_init", {}).get("lambda_pos", 1.0)),
            float(sncar_cfg.get("lambda_init", {}).get("lambda_neg", 1.0)),
        ),
        rho_init=str(sncar_cfg.get("rho_init", "uniform")),
    ).to(device)

    out_dir = cfg.get("out_dir", "runs/sncar")
    ckpt_path = args.ckpt or os.path.join(out_dir, "best.pt")
    load_checkpoint(ckpt_path, model, optimizer=None, map_location=str(device))

    evaluator = Evaluator(
        num_classes=num_classes,
        report_macro_f1=bool(eval_cfg.get("report_macro_f1", True)),
        disagreement_bins=int(eval_cfg.get("disagreement_quartiles", 4)),
        amazon_deceptive_eval=bool(eval_cfg.get("amazon_deceptive_eval", False)),
        amazon_deceptive_field=str(eval_cfg.get("amazon_deceptive_field", "is_deceptive")),
    )

    metrics = evaluator.evaluate(model, loader, device)
    print(f"Split: {args.split}")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
