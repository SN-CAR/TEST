# src/main_analyze.py
from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import torch

from src.utils.io import read_json
from src.utils.device import get_device
from src.utils.serialization import load_checkpoint

from src.datasets import MultiWOZ21Dataset, AmazonIntentDataset, build_dataloader
from src.predictors import build_predictor_pool
from src.core.sncar_model import SNCAR
from src.training import AnalysisExporter


def build_dataset(name: str, path: str, max_len: int, pad_id: int):
    name = (name or "").lower()
    if name == "multiwoz21":
        return MultiWOZ21Dataset(path, max_len=max_len, pad_id=pad_id)
    if name == "amazon":
        return AmazonIntentDataset(path, max_len=max_len, pad_id=pad_id)
    raise ValueError(f"Unknown dataset name: {name}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Export SN-CAR internal states for analysis")
    parser.add_argument("--config", type=str, required=True, help="Path to a JSON config file.")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path. Default: <out_dir>/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"], help="Which split to export.")
    parser.add_argument("--export_path", type=str, required=True, help="Output JSONL path.")
    parser.add_argument("--limit", type=int, default=200, help="Maximum number of samples to export.")
    args = parser.parse_args()

    cfg: Dict[str, Any] = read_json(args.config)
    device = get_device(cfg.get("device", "cuda"))

    dataset_cfg = cfg["dataset"]
    ds_name = dataset_cfg["name"]
    num_classes = int(dataset_cfg["num_classes"])
    max_len = int(dataset_cfg.get("max_len", 256))
    pad_id = int(dataset_cfg.get("pad_id", 0))
    vocab_size = int(dataset_cfg.get("vocab_size", 50000))

    if args.split == "train":
        split_path = dataset_cfg["train_path"]
    elif args.split == "valid":
        split_path = dataset_cfg["valid_path"]
    else:
        split_path = dataset_cfg["test_path"]

    ds = build_dataset(ds_name, split_path, max_len=max_len, pad_id=pad_id)

    batch_size = int(cfg.get("eval", {}).get("batch_size", 128))
    loader = build_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=int(cfg.get("train", {}).get("num_workers", 0)))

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
    model.eval()

    exporter = AnalysisExporter(args.export_path)

    exported = 0
    try:
        for batch in loader:
            token_ids = batch.token_ids.to(device)
            attention_mask = batch.attention_mask.to(device)
            labels = batch.labels.to(device)

            out = model(token_ids, attention_mask)

            exporter.write_batch(
                ids=batch.ids,
                labels=labels,
                final_logits=out.final_logits,
                predictor_logits=out.predictor_logits,
                alpha=out.alpha,
                beta_pos=out.beta_pos,
                beta_neg=out.beta_neg,
                gamma=out.gamma,
                weights=out.weights,
                S_pos=out.S_pos,
                S_neg=out.S_neg,
                meta=batch.meta,
            )

            exported += labels.shape[0]
            if exported >= args.limit:
                break
    finally:
        exporter.close()

    print(f"Exported samples: {min(exported, args.limit)}")
    print(f"Saved to: {args.export_path}")


if __name__ == "__main__":
    main()
