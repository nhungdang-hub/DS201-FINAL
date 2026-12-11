from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    parent = config.pop("extends", None)
    if not parent:
        return config
    base = load_config((path.parent / parent).resolve())
    def merge(left: dict, right: dict) -> dict:
        result = dict(left)
        for key, value in right.items():
            result[key] = merge(result[key], value) if (
                isinstance(value, dict) and isinstance(result.get(key), dict)) else value
        return result
    return merge(base, config)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path: Path, *, model, optimizer, scheduler, scaler, epoch: int,
                    best_metric: float, bad_epochs: int, history: list[dict], config: dict,
                    tokenizer_sha256: str, dataset_version: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "scaler": scaler.state_dict() if scaler else None, "epoch": epoch,
                "best_metric": best_metric, "bad_epochs": bad_epochs, "history": history,
                "config": config, "tokenizer_sha256": tokenizer_sha256,
                "dataset_version": dataset_version,
                "random_state": random.getstate(), "numpy_state": np.random.get_state(),
                "torch_state": torch.get_rng_state(),
                "cuda_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)


def restore_checkpoint(path: Path, model, optimizer=None, scheduler=None, scaler=None,
                       map_location="cpu") -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None: optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler"): scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler"): scaler.load_state_dict(state["scaler"])
    random.setstate(state["random_state"]); np.random.set_state(state["numpy_state"])
    torch.set_rng_state(state["torch_state"])
    if torch.cuda.is_available() and state.get("cuda_states"):
        torch.cuda.set_rng_state_all(state["cuda_states"])
    return state


class Timer:
    def __enter__(self): self.start = time.perf_counter(); return self
    def __exit__(self, *_): self.seconds = time.perf_counter() - self.start
