"""Provenance checks for the TV2 validation study and its historical export."""
import json
import math
from pathlib import Path

from models.mt5.offline import digest

SOURCE = Path(__file__).resolve().parents[2]
METRICS = ("validation_loss", "rouge1", "rouge2", "rougeL")
TRAIN_RECORDS = 24000
VALIDATION_RECORDS = 3000
UPDATES_PER_EPOCH = 1500
HISTORICAL_RUN = "length_1024"
EXPORT_SAMPLES = 8


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_fields(actual, expected, label):
    for field, value in expected.items():
        if (field not in actual or actual[field] != value
                or (isinstance(value, bool) and actual[field] is not value)):
            raise ValueError(f"{label}: {field} differs")


def check_study_identity(identity, config):
    require_fields(identity["dataset"], {
        "id": config["data"]["dataset_id"], "revision": config["data"]["revision"],
    }, "Dataset identity")
    require_fields(identity["model"], config["model"], "Model identity")
    for split, count in (("train", TRAIN_RECORDS), ("validation", VALIDATION_RECORDS)):
        require_fields(identity["dataset"]["splits"][split], {"rows": count}, f"{split} split")


def check_checkpoint(checkpoint, kind, config, identity):
    require_fields(checkpoint, {"format": 2, "kind": kind, "config": config}, "Checkpoint")
    require_fields(checkpoint["identity"], identity, "Checkpoint identity")
    if not isinstance(checkpoint.get("run_id"), str) or not checkpoint["run_id"]:
        raise ValueError("Checkpoint lacks a run ID")


def check_run(run, config):
    require_fields(run, {
        "config": config, "resolved_precision": "bf16", "train_records": TRAIN_RECORDS,
        "validation_records": VALIDATION_RECORDS,
        "planned_updates": config["training"]["max_epochs"] * UPDATES_PER_EPOCH,
    }, "Run protocol")
    if run.get("device", "").split(":")[0] != "cuda" or run["environment"].get("bf16") is not True:
        raise ValueError("Run protocol: CUDA BF16 required")


def completed_best(history, config):
    epoch = history["epoch"]
    training = config["training"]
    if not 1 <= epoch <= training["max_epochs"]:
        raise ValueError("History epoch is outside the configuration")
    rows = history["history"]
    if [row["epoch"] for row in rows] != list(range(1, epoch + 1)):
        raise ValueError("History epochs are incomplete")
    if (history["global_step"] != epoch * UPDATES_PER_EPOCH
            or any(row["optimizer_updates"] != UPDATES_PER_EPOCH for row in rows)):
        raise ValueError("History does not match full-scale update counts")
    if any(not math.isfinite(row[key]) for row in rows for key in METRICS):
        raise ValueError("History contains nonfinite validation metrics")
    best = max(rows, key=lambda row: row["rougeL"])
    bad_epochs = epoch - best["epoch"]
    if (history["best"] != best["rougeL"] or history["best_epoch"] != best["epoch"]
            or history["bad_epochs"] != bad_epochs):
        raise ValueError("History best epoch, score or patience counter differs")
    if epoch != training["max_epochs"] and bad_epochs < training["early_stopping_patience"]:
        raise ValueError("Run is incomplete")
    return best


def best_state(best):
    return {"epoch": best["epoch"], "best": best["rougeL"],
            "metrics": {key: best[key] for key in METRICS}}


def verify_completed_run(root, config, identity, *, baseline=False):
    from models.mt5.checkpoints import read_checkpoint, verify_evidence

    if (root / "best.next.pt").exists():
        raise ValueError("Run has an unfinished checkpoint transaction")
    verified = verify_evidence(root)
    run = read_json(root / "run.json")
    check_run(run, config)
    history = read_json(root / "history.json")
    best_row = completed_best(history, config)
    if baseline and history["epoch"] != config["training"]["max_epochs"]:
        raise ValueError("Baseline must complete the full study schedule")
    runtime = run["environment"]
    expected_identity = dict(identity, runtime={
        "torch": runtime["packages"]["torch"], "cuda": runtime["cuda"],
        "gpu": runtime["gpu"], "bf16": runtime["bf16"],
    })
    best = read_checkpoint(root / "best.pt")
    last = read_checkpoint(root / "last.pt")
    check_checkpoint(best, "best", config, expected_identity)
    check_checkpoint(last, "last", config, expected_identity)
    if best["run_id"] != last["run_id"] or last["state"] != history or best["state"] != best_state(best_row):
        raise ValueError("Checkpoint pair does not match the persisted run history")
    return history, best_row, verified["best.pt"]


def historical_selection():
    return read_json(SOURCE / "reports/mt5/experiments/model_selection/current_best.json")


def historical_config():
    import yaml

    return yaml.safe_load((SOURCE / "configs/mt5/experiments/best_i14.yaml").read_text(encoding="utf-8"))


def require_checkpoint_hash(checkpoint, expected):
    if digest(checkpoint) != expected:
        raise ValueError("Checkpoint SHA256 differs from verified selection")
