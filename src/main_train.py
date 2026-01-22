# src/main_train.py
from __future__ import annotations

import argparse
import os
from typing import Any, Dict

from src.utils.io import read_json, ensure_dir, write_json
from src.utils.seed import set_seed
from src.utils.device import get_device

from src.datasets import MultiWOZ21Dataset, AmazonIntentDataset, build_dataloader
from src.predictors import build_predictor_pool
from src.core.sncar_model import SNCAR
from src.training import Trainer, Evaluator


def build_dataset(name: str, path: str, max_len: int, pad_id: int):
    name = (name or "").lower()
    if name == "multiwoz21":
        return MultiWOZ21Dataset(path, max_len=max_len, pad_id=pad_id)
    if name == "amazon":
        return AmazonIntentDataset(path, max_len=max_len, pad_id=pad_id)
    raise ValueError(f"Unknown dataset name: {name}")


def main():
    parser = argparse.ArgumentParser(description="Train SN-CAR")
    parser.add_argument("--config", type=str, required=True, help="Path to a JSON config file.")
    parser.add_argument("--out_dir", type=str, default=None, help="Override output directory.")
    args = parser.parse_args()

    cfg: Dict[str, Any] = read_json(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = get_device(cfg.get("device", "cuda"))

    dataset_cfg = cfg["dataset"]
    ds_name = dataset_cfg["name"]
    num_classes = int(dataset_cfg["num_classes"])
    max_len = int(dataset_cfg.get("max_len", 256))
    pad_id = int(dataset_cfg.get("pad_id", 0))
    vocab_size = int(dataset_cfg.get("vocab_size", 50000))

    train_path = dataset_cfg["train_path"]
    valid_path = dataset_cfg["valid_path"]

    train_ds = build_dataset(ds_name, train_path, max_len=max_len, pad_id=pad_id)
    valid_ds = build_dataset(ds_name, valid_path, max_len=max_len, pad_id=pad_id)

    train_cfg = cfg["train"]
    batch_size = int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 0))

    train_loader = build_dataloader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = build_dataloader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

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

    out_dir = args.out_dir or cfg.get("out_dir", "runs/sncar")
    ensure_dir(out_dir)
    write_json(os.path.join(out_dir, "resolved_config.json"), cfg, indent=2)

    eval_cfg = cfg.get("eval", {})
    evaluator = Evaluator(
        num_classes=num_classes,
        report_macro_f1=bool(eval_cfg.get("report_macro_f1", True)),
        disagreement_bins=int(eval_cfg.get("disagreement_quartiles", 4)),
        amazon_deceptive_eval=bool(eval_cfg.get("amazon_deceptive_eval", False)),
        amazon_deceptive_field=str(eval_cfg.get("amazon_deceptive_field", "is_deceptive")),
    )

    trainer = Trainer(
        model=model,
        device=device,
        out_dir=out_dir,
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        entropy_coeff=float(train_cfg.get("entropy_coeff", 0.0)),
    )

    meta = trainer.fit(
        train_loader=train_loader,
        valid_loader=valid_loader,
        evaluator=evaluator,
        epochs=int(train_cfg.get("epochs", 10)),
        early_stop_patience=int(train_cfg.get("early_stop_patience", 3)),
    )

    print("Training finished.")
    print(f"Best epoch: {meta['best_epoch']}  Best score: {meta['best_score']:.6f}")
    print(f"Artifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()
