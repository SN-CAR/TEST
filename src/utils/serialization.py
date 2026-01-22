# src/utils/serialization.py
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch

from .io import ensure_dir, write_json, read_json


def save_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_dir(os.path.dirname(ckpt_path))
    payload: Dict[str, Any] = {"model_state": model.state_dict()}
    if optimizer is not None:
        payload["optim_state"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, ckpt_path)


def load_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    payload = torch.load(ckpt_path, map_location=map_location)
    model.load_state_dict(payload["model_state"], strict=True)
    if optimizer is not None and "optim_state" in payload:
        optimizer.load_state_dict(payload["optim_state"])
    return payload.get("extra", {})


def save_run_meta(out_dir: str, meta: Dict[str, Any]) -> None:
    ensure_dir(out_dir)
    write_json(os.path.join(out_dir, "run_meta.json"), meta)


def load_run_meta(out_dir: str) -> Dict[str, Any]:
    return read_json(os.path.join(out_dir, "run_meta.json"))
