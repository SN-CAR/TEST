# src/datasets/common.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset, DataLoader

from src.utils.io import read_jsonl


@dataclass
class Batch:
    token_ids: torch.LongTensor          # [B, T]
    attention_mask: torch.BoolTensor     # [B, T]
    labels: torch.LongTensor             # [B]
    ids: List[str]
    meta: List[Dict[str, Any]]


class JsonlIntentDataset(Dataset):
    """
    Generic intent dataset in JSONL format.

    Each line is a JSON object containing:
      - id: str
      - tokens: list[int] (required)
      - label: int (required)
      - meta: dict (optional)
    """
    def __init__(self, path: str, max_len: int = 256, pad_id: int = 0):
        self.items = read_jsonl(path)
        self.max_len = int(max_len)
        self.pad_id = int(pad_id)

        for i, it in enumerate(self.items[:5]):
            if "id" not in it or "tokens" not in it or "label" not in it:
                raise ValueError(f"Bad sample at index {i}: must contain id/tokens/label.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        tokens = it["tokens"]
        if not isinstance(tokens, list):
            raise ValueError("tokens must be a list.")
        if len(tokens) > 0 and not isinstance(tokens[0], int):
            raise ValueError("tokens must be integer ids (pre-tokenized).")

        tokens = tokens[: self.max_len]
        return {
            "id": str(it["id"]),
            "tokens": tokens,
            "label": int(it["label"]),
            "meta": dict(it.get("meta", {})),
        }

    def collate_fn(self, batch: List[Dict[str, Any]]) -> Batch:
        ids = [b["id"] for b in batch]
        metas = [b["meta"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        seqs = [b["tokens"] for b in batch]
        max_t = max(len(s) for s in seqs) if seqs else 1
        max_t = max(1, max_t)

        token_ids = torch.full((len(seqs), max_t), fill_value=self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), max_t), dtype=torch.bool)

        for i, s in enumerate(seqs):
            if len(s) == 0:
                continue
            token_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, : len(s)] = True

        return Batch(
            token_ids=token_ids,
            attention_mask=attention_mask,
            labels=labels,
            ids=ids,
            meta=metas,
        )


def build_dataloader(
    dataset: JsonlIntentDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=True,
        drop_last=False,
    )
