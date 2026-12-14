"""Kaggle checkpoint transactions, storage preflight and persistence evidence."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from uuid import uuid4

import torch

from .offline import digest
from .utils import write_json

GIB = 1 << 30
ARTIFACTS = ("best.pt", "last.pt", "run.json", "model.json", "history.json",
             "loss_curve.png", "rouge_curve.png", "checkpoint_storage.json")
DIAGNOSTICS = {"smoke", "overfit32", "pilot", "pilot_resume"}


def footprint(path):
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def preflight(root, additional, reserve=2 * GIB, *, outputs=None, dependencies=None, cache=None):
    if additional < 0 or reserve < 0:
        raise ValueError("Disk sizes must be nonnegative")
    free = shutil.disk_usage(root).free
    report = dict(free_bytes=free, additional_bytes=additional, reserve_bytes=reserve,
                  output_bytes=footprint(outputs if outputs is not None else root),
                  dependency_bytes=footprint(dependencies) if dependencies is not None else None,
                  cache_bytes=footprint(cache) if cache is not None else None)
    if free < additional + reserve:
        raise OSError(f"Insufficient checkpoint storage at {root}: {report}")
    return report


@contextmanager
def run_lock(root):
    import fcntl

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / ".i06.lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    with os.fdopen(fd, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError(f"Another process is writing {root}") from err
        yield


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_verified(destination, writer, validator):
    destination = Path(destination)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            writer(file)
            file.flush()
            os.fsync(file.fileno())
        validator(temporary)
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path):
    # Only use project-owned checkpoints. I05 pickle includes NumPy/Python RNG state.
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def save_verified(payload, destination):
    def validate(path):
        restored = read_checkpoint(path)
        if (restored.keys() != payload.keys() or restored["kind"] != payload["kind"]
                or restored["run_id"] != payload["run_id"]
                or restored["state"]["epoch"] != payload["state"]["epoch"]):
            raise ValueError(f"Failed reload of checkpoint: {destination}")
    atomic_verified(destination, lambda file: torch.save(payload, file), validate)


def weights_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


class KaggleCheckpoints:
    def __init__(self, root, config, identity, model, *, reserve=2 * GIB, deps=None, cache=None):
        self.root, self.config, self.identity = Path(root), config, identity
        weight = weights_bytes(model)
        # All model parameters are FP32. AdamW adds exp_avg and exp_avg_sq per trainable parameter.
        # Allow space for buffers, storage headers, history and metadata as well.
        self.best_estimate = weight + 16 * (1 << 20)
        self.last_estimate = 3 * weight + 32 * (1 << 20)
        self.reserve, self.deps, self.cache = reserve, deps, cache
        self.run_id = uuid4().hex

    @property
    def pending(self):
        return self.root / "best.next.pt"

    def space(self, best=False):
        last = max(self.last_estimate, (self.root / "last.pt").stat().st_size
                   if (self.root / "last.pt").is_file() else 0)
        extra = last + (self.best_estimate if best else 0)
        return preflight(self.root, extra, self.reserve, outputs=self.root.parent,
                         dependencies=self.deps, cache=self.cache)

    def accepts(self, checkpoint, kind):
        if checkpoint.get("format") != 2 or checkpoint.get("kind") != kind:
            raise ValueError(f"Expected I06 {kind} checkpoint. Resume I05 with the legacy online entry point.")
        if checkpoint["config"] != self.config or checkpoint["identity"] != self.identity:
            raise ValueError("Resume requires the same config, dataset, model, source/wheels and runtime identity")

    def best_matches(self, path, state):
        if not path.is_file():
            return False
        best = read_checkpoint(path)
        return (best.get("format") == 2 and best.get("kind") == "best"
                and best.get("run_id") == self.run_id and best.get("config") == self.config
                and best.get("identity") == self.identity
                and best["state"]["epoch"] == state["best_epoch"]
                and best["state"]["best"] == state["best"])

    def restore(self, last, best, model, optimizer, scheduler, scaler):
        from .utils import restore_rng

        last = Path(last)
        ck = read_checkpoint(last)
        self.accepts(ck, "last")
        self.run_id = ck["run_id"]
        state = ck["state"]
        local_best = self.root / "best.pt"
        if best is None:
            if last.resolve() != (self.root / "last.pt").resolve():
                raise ValueError("External resume requires the matching best checkpoint")
            if self.best_matches(self.pending, state):
                os.replace(self.pending, local_best)
                sync_directory(self.root)
            if not self.best_matches(local_best, state):
                raise ValueError("Local best checkpoint does not match the committed epoch")
            if self.pending.exists():
                # The pending file is from an epoch whose last checkpoint never committed.
                # Only discard it after validating the previous committed best.
                self.pending.unlink()
                sync_directory(self.root)
        else:
            best = Path(best)
            if not self.best_matches(best, state):
                raise ValueError("Mounted best checkpoint does not match last")
            if local_best.exists() or (self.root / "last.pt").exists():
                raise FileExistsError("External resume requires a fresh output directory")
            preflight(self.root, best.stat().st_size + self.last_estimate + self.best_estimate, self.reserve)
            def copy_to(file):
                with best.open("rb") as source:
                    shutil.copyfileobj(source, file, length=8 << 20)
            def validate_copy(path):
                if digest(path) != digest(best) or not self.best_matches(path, state):
                    raise ValueError("Copied best checksum/identity differs")
            atomic_verified(local_best, copy_to, validate_copy)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        restore_rng(ck["rng"])
        return state

    def save(self, model, optimizer, scheduler, scaler, state, improved):
        from .utils import rng_state

        before = self.space(best=improved)
        start = time.perf_counter()
        common = dict(format=2, run_id=self.run_id, config=self.config, identity=self.identity,
                      model_config=model.config.to_dict() if hasattr(model, "config") else None,
                      model=model.state_dict())
        if improved:
            info = {key: state["history"][-1][key] for key in ("validation_loss", "rouge1", "rouge2", "rougeL")}
            save_verified(dict(common, kind="best", state=dict(epoch=state["epoch"],
                                best=state["best"], metrics=info)), self.pending)
        save_verified(dict(common, kind="last", state=state, optimizer=optimizer.state_dict(),
                           scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                           rng=rng_state()), self.root / "last.pt")
        if improved:
            os.replace(self.pending, self.root / "best.pt")
            sync_directory(self.root)
        report = dict(epoch=state["epoch"], seconds=time.perf_counter() - start, preflight=before,
                      best_bytes=(self.root / "best.pt").stat().st_size,
                      last_bytes=(self.root / "last.pt").stat().st_size)
        write_json(report, self.root / "checkpoint_storage.json")
        return report


def evidence(root):
    root = Path(root)
    return {name: digest(root / name) for name in ARTIFACTS if (root / name).is_file()}


def verify_evidence(root, *, checkpoints=True):
    root = Path(root)
    if not root.is_dir() or root.is_symlink() or (root / "persistence.json").is_symlink():
        raise ValueError(f"Invalid persistent run path: {root}")
    recorded = json.loads((root / "persistence.json").read_text(encoding="utf-8"))
    required = set(ARTIFACTS) if checkpoints else set(ARTIFACTS) - {"best.pt", "last.pt"}
    for name in sorted(required):
        path = root / name
        if not path.is_file() or path.is_symlink() or digest(path) != recorded.get(name):
            raise ValueError(f"Persistent evidence missing or invalid: {path}")
    return recorded


def seal_run(root):
    root = Path(root)
    with run_lock(root):
        if (root / "best.next.pt").exists():
            raise RuntimeError("Recover pending checkpoint transaction before export")
        report = evidence(root)
        if set(report) != set(ARTIFACTS):
            raise ValueError("Missing run artifacts. Complete the epoch or recover before export.")
        last = read_checkpoint(root / "last.pt")
        best = read_checkpoint(root / "best.pt")
        history = json.loads((root / "history.json").read_text(encoding="utf-8"))
        storage = json.loads((root / "checkpoint_storage.json").read_text(encoding="utf-8"))
        if (last.get("kind") != "last" or best.get("kind") != "best"
                or best["run_id"] != last["run_id"] or last["state"] != history
                or best["state"]["epoch"] != history["best_epoch"] or storage["epoch"] != history["epoch"]):
            raise ValueError("Run artifacts are inconsistent. Recover the committed epoch before export.")
        write_json(report, root / "persistence.json")
        return report


def cleanup_diagnostic(outputs, run, persisted, *, confirmed=False):
    if confirmed is not True or run not in DIAGNOSTICS:
        raise ValueError("Cleanup requires explicit confirmation and a known diagnostic directory")
    outputs, persisted = Path(outputs), Path(persisted)
    local = outputs / run
    if (not local.is_dir() or local.is_symlink() or outputs.is_symlink()
            or persisted.resolve().is_relative_to(outputs.resolve())):
        raise ValueError("Cleanup requires independent persistent evidence and a local TV2 run")
    with run_lock(local):
        recorded = verify_evidence(persisted)
        if (local / "best.next.pt").exists():
            raise ValueError("Recover pending checkpoint transaction before cleanup")
        for name in ARTIFACTS:
            path = local / name
            if path.is_symlink() or not path.is_file() or digest(path) != recorded[name]:
                raise ValueError(f"Local run differs from persistent copy: {name}")
        for name in ("best.pt", "last.pt"):
            (local / name).unlink()
        sync_directory(local)
