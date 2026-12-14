"""Commands used by the I06 notebooks. Every expensive stage is explicit."""
import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import socket
import time

from .offline import (deployment, export_dataset, export_model, local_dataset, require_offline,
                      seal, stage_source, verify_bundle)


@contextmanager
def deny_network():
    """Tripwire for Python network clients during an offline check."""
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_getaddrinfo = socket.getaddrinfo

    def connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise AssertionError(f"Unexpected network attempt in offline check: {address}")
        return original_connect(sock, address)

    def denied(*args, **kwargs):
        raise AssertionError("Unexpected network attempt in offline check")

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, denied, denied
    try:
        yield
    finally:
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex
        socket.getaddrinfo = original_getaddrinfo


def load_assets(bundle):
    from .model import load_model, verify
    from .tokenizer import load_tokenizer

    tokenizer = load_tokenizer(bundle / "model", local_files_only=True)
    model = load_model(bundle / "model", local_files_only=True)
    info = verify(model, tokenizer)
    if info["total_parameters"] != 300_176_768:
        raise ValueError(f"Unexpected mT5-small parameter count: {info['total_parameters']}")
    info["tokenizer"] = dict(class_name=type(tokenizer).__name__, legacy=tokenizer.legacy,
                             is_fast=tokenizer.is_fast, length=len(tokenizer), pad=tokenizer.pad_token_id,
                             eos=tokenizer.eos_token_id, unk=tokenizer.unk_token_id)
    if info["tokenizer"]["class_name"] != "T5Tokenizer" or tokenizer.is_fast or not tokenizer.legacy:
        raise ValueError("Unexpected tokenizer type")
    return model, tokenizer, info


def inspect(bundle, output, *, gpu=False, backward=False):
    import torch
    from .model import inspect_batch
    from .tokenizer import Collator
    from .utils import precision_for, seed_everything, write_json

    require_offline()
    seed_everything(42)
    with deny_network():
        bundle, identity = deployment(bundle)
        data = local_dataset(bundle / "dataset", identity["dataset"]["splits"])
        report = dict(dataset=identity["dataset"], model_identity=identity["model"])
        if backward:
            model, tokenizer, info = load_assets(bundle)
            device = torch.device("cuda" if gpu else "cpu")
            mode = precision_for("bf16" if gpu else "fp32", device)
            model.to(device)
            batch = Collator(tokenizer)([data["train"][0]])
            report.update(model=info, mode=mode,
                          train_row_probe=inspect_batch(model, batch, device, mode=mode))
            if gpu:
                torch.cuda.synchronize()
                report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        else:
            model, tokenizer, info = load_assets(bundle)
            encoded = tokenizer("Tin tức tiếng Việt", add_special_tokens=True)
            if encoded["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError("Tokenizer EOS check failed")
            report.update(model=info, vietnamese_token_ids=encoded["input_ids"])
    write_json(report, output)
    print(json.dumps(report, ensure_ascii=False))


class BenchmarkTiming:
    def __init__(self, torch):
        self.torch = torch
        self.times = {"forward": 0.0, "backward": 0.0, "optimizer": 0.0}
        self.samples = self.source_tokens = self.target_tokens = 0

    @contextmanager
    def phase(self, name):
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            self.torch.cuda.synchronize()
            self.times[name] += time.perf_counter() - started

    def count(self, batch, valid_tokens):
        self.samples += len(batch["rows"])
        self.source_tokens += int(batch["attention_mask"].sum())
        self.target_tokens += valid_tokens


def benchmark(bundle, config_file, output, updates):
    import torch
    from torch.utils.data import DataLoader
    from .tokenizer import Collator
    from .train import make_optimizer, make_scheduler, train_epoch
    from .utils import load_config, precision_for, seed_everything, subset, write_json

    if not 1 <= updates <= 8:
        raise ValueError("Benchmark accepts 1–8 measured updates")
    config = load_config(config_file)
    t, d = config["training"], config["data"]
    bundle, identity = deployment(bundle)
    data = local_dataset(bundle / "dataset", identity["dataset"]["splits"])
    device = torch.device("cuda")
    mode = precision_for("bf16", device)
    fixed = subset(data["train"], (updates + 1) * 16, config["seed"])
    warm, measured = fixed.select(range(16)), fixed.select(range(16, len(fixed)))

    def trial(micro):
        seed_everything(config["seed"])
        model, tok, _ = load_assets(bundle)
        model.to(device)
        collate = Collator(tok, d["max_source_length"], d["max_target_length"])
        optimizer = make_optimizer(model, t)
        schedule = make_scheduler(optimizer, updates + 1, 0)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        ac = 16 // micro
        train_epoch(model, DataLoader(warm, batch_size=micro, collate_fn=collate),
                    optimizer, schedule, scaler, device, mode, ac, t["gradient_clip"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(measured, batch_size=micro, collate_fn=collate)
        stopwatch = BenchmarkTiming(torch)
        started = time.perf_counter()
        metrics = train_epoch(model, loader, optimizer, schedule, scaler, device, mode, ac,
                              t["gradient_clip"], measure=stopwatch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return dict(status="PASS", micro_batch=micro, accumulation=ac, warmup_updates=1,
                    measured_seconds=elapsed, phase_seconds=stopwatch.times,
                    samples_per_second=stopwatch.samples / elapsed,
                    source_tokens_per_second=stopwatch.source_tokens / elapsed,
                    target_tokens_per_second=stopwatch.target_tokens / elapsed,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), finite=True, **metrics)

    rows = []
    for micro in (4, 8, 16):
        try:
            rows.append(trial(micro))
        except torch.cuda.OutOfMemoryError:
            rows.append(dict(status="OOM", micro_batch=micro, accumulation=16 // micro))
        except FloatingPointError as error:
            rows.append(dict(status="NONFINITE", micro_batch=micro, accumulation=16 // micro,
                             finite=False, reason=str(error)))
        gc.collect()
        torch.cuda.empty_cache()
        write_json(dict(precision=mode, samples_per_trial=len(measured), updates=updates, trials=rows), output)
        print(rows[-1], flush=True)
    if not any(row["status"] == "PASS" for row in rows):
        raise RuntimeError("No successful batch benchmark")


def quota(config_path, pilot_path, benchmark_path, micro, overhead, output):
    from .utils import load_config, write_json

    cfg = load_config(config_path)
    pilot_path = Path(pilot_path)
    pilot = json.loads((pilot_path / "run.json").read_text(encoding="utf-8"))
    last = json.loads((pilot_path / "history.json").read_text(encoding="utf-8"))["history"][-1]
    save = json.loads((pilot_path / "checkpoint_storage.json").read_text(encoding="utf-8"))
    bench = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    trial = next((row for row in bench["trials"] if row["micro_batch"] == micro and row["status"] == "PASS"), None)
    if trial is None or save["epoch"] != last["epoch"] or overhead < 0:
        raise ValueError("Need a successful matching benchmark, pilot epoch/save, and nonnegative overhead")
    t = cfg["training"]
    if micro != t["batch_size"] or trial["accumulation"] != t["gradient_accumulation_steps"]:
        raise ValueError("Quota benchmark does not match baseline micro-batch/accumulation")
    train_size, val_size = 24000, 3000
    pilot_rate = pilot["train_records"] / last["train_seconds"]
    same_batch = all(pilot["config"]["training"][k] == t[k] for k in
                     ("batch_size", "gradient_accumulation_steps", "eval_batch_size", "precision"))
    if not same_batch or pilot["config"]["generation"] != cfg["generation"]:
        raise ValueError("Run pilot with candidate baseline micro-batch, accumulation, eval batch, precision and decoding")
    train_time = train_size / pilot_rate
    val_time = last["validation_seconds"] * val_size / pilot["validation_records"]
    generation_time = last["generation_seconds"] * val_size / pilot["validation_records"]
    epoch_time = train_time + val_time + save["seconds"]
    max_epochs = t["max_epochs"]
    updates = math.ceil(math.ceil(train_size / micro) / t["gradient_accumulation_steps"])
    report = dict(train_samples=train_size, validation_samples=val_size, effective_batch=micro*t["gradient_accumulation_steps"],
                  updates_per_epoch=updates, benchmark_samples_per_second=trial["samples_per_second"],
                  benchmark_phase_seconds=trial["phase_seconds"], pilot_training_samples_per_second=pilot_rate,
                  pilot_validation_generation_seconds=last["generation_seconds"], estimated_train_seconds=train_time,
                  estimated_val_seconds=val_time, estimated_val_generation_seconds=generation_time,
                  measured_last_checkpoint_seconds=save["seconds"], estimated_epoch_seconds=epoch_time,
                  estimated_end_to_end_samples_per_second=train_size/epoch_time, overhead_seconds=overhead,
                  early_stopping_patience=t["early_stopping_patience"], max_epochs=max_epochs,
                  max_epoch_budget_estimate_hours=(epoch_time*max_epochs + overhead)/3600,
                  quota_hours=30, estimate_only=True)
    write_json(report, output)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("source", "dataset", "model", "seal", "verify"):
        command = sub.add_parser(name)
        command.add_argument("bundle", type=Path)
        if name in ("source", "dataset"):
            command.add_argument("repo", type=Path)
    command = sub.add_parser("inspect")
    command.add_argument("bundle", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--backward", action="store_true")
    command.add_argument("--gpu", action="store_true")
    command = sub.add_parser("benchmark")
    command.add_argument("bundle", type=Path)
    command.add_argument("config", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--updates", type=int, default=3)
    command = sub.add_parser("quota")
    for name in ("config", "pilot", "benchmark", "output"):
        command.add_argument(name, type=Path)
    command.add_argument("--micro", type=int, default=8)
    command.add_argument("--overhead-seconds", type=float, default=0)
    command = sub.add_parser("persist")
    command.add_argument("run", type=Path)
    command = sub.add_parser("cleanup")
    command.add_argument("outputs", type=Path)
    command.add_argument("run")
    command.add_argument("persisted", type=Path)
    command.add_argument("--confirmed", action="store_true")
    args = parser.parse_args()
    if args.command == "source":
        stage_source(args.repo, args.bundle)
    elif args.command == "dataset":
        export_dataset(args.repo, args.bundle)
    elif args.command == "model":
        export_model(args.bundle)
    elif args.command == "seal":
        seal(args.bundle)
    elif args.command == "verify":
        report = verify_bundle(args.bundle)
        print({"bytes": report["payload_bytes"], "files": len(report["files"])})
    elif args.command == "inspect":
        if args.gpu and not args.backward:
            parser.error("--gpu requires --backward")
        inspect(args.bundle, args.output, gpu=args.gpu, backward=args.backward)
    elif args.command == "benchmark":
        benchmark(args.bundle, args.config, args.output, args.updates)
    elif args.command == "quota":
        quota(args.config, args.pilot, args.benchmark, args.micro, args.overhead_seconds, args.output)
    elif args.command == "persist":
        from .checkpoints import seal_run
        print(seal_run(args.run))
    elif args.command == "cleanup":
        from .checkpoints import cleanup_diagnostic
        cleanup_diagnostic(args.outputs, args.run, args.persisted, confirmed=args.confirmed)


if __name__ == "__main__":
    main()
