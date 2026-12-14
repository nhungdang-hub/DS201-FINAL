"""Package a newly verified export of the historical I14 winner for TV3."""
import argparse
import csv
from hashlib import file_digest, sha256
from io import StringIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from models.mt5.offline import digest
from scripts.mt5.provenance import (
    EXPORT_SAMPLES, HISTORICAL_RUN, METRICS, TRAIN_RECORDS, VALIDATION_RECORDS,
    best_state, check_run, check_study_identity, completed_best, historical_config,
    historical_selection, read_json, require_fields,
)

EXPORT_ASSETS = {
    "model.safetensors", "config.json", "spiece.model", "tokenizer_config.json",
    "special_tokens_map.json", "generation_config.json", "inference.py",
    "training_config.json", "runtime_versions.json",
}
EXPORT_REPORT = "export_verification.json"
RUN_EVIDENCE = ("run.json", "config.json", "history.json", "loss_curve.png", "rouge_curve.png")
PREFIX = "mt5_best_tv2/"


def checked_files(directory, names):
    files = {name: directory / name for name in names}
    for path in files.values():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file: {path}")
    return files


def validated_export(package, study):
    expected_files = EXPORT_ASSETS | {EXPORT_REPORT}
    actual_files = {path.name for path in package.iterdir()}
    if actual_files != expected_files:
        raise ValueError(f"Export file allowlist mismatch: {sorted(actual_files ^ expected_files)}")
    files = checked_files(package, expected_files)
    verification_bytes = files[EXPORT_REPORT].read_bytes()
    verification = json.loads(verification_bytes)
    asset_hashes = verification["exported_assets_sha256"]
    if set(asset_hashes) != EXPORT_ASSETS:
        raise ValueError("Verification report does not cover exactly the allowlisted export assets")
    for name in sorted(EXPORT_ASSETS):
        if digest(files[name]) != asset_hashes[name]:
            raise ValueError(f"Export asset changed: {name}")

    config = historical_config()
    if read_json(files["training_config.json"]) != config:
        raise ValueError("Export training configuration differs from the historical selection")

    study_files = checked_files(study, ("current_best.json", "experiment_summary.csv", "completion.json"))
    require_fields(read_json(study_files["completion.json"]), {
        "status": "COMPLETE", "experiments": 5, "test_evaluated": False,
    }, "Study completion")
    selected = read_json(study_files["current_best.json"])
    evidence = study / HISTORICAL_RUN
    if evidence.is_symlink():
        raise ValueError("Study run evidence must be a regular directory")
    run_files = checked_files(evidence, (*RUN_EVIDENCE, "source_persistence.json"))
    persistence = read_json(run_files["source_persistence.json"])
    for name in RUN_EVIDENCE:
        if name != "config.json" and digest(run_files[name]) != persistence.get(name):
            raise ValueError(f"Persisted study evidence changed: {name}")
    if read_json(run_files["config.json"]) != config:
        raise ValueError("Study training configuration differs from the historical selection")
    check_run(read_json(run_files["run.json"]), config)
    history = read_json(run_files["history.json"])
    best = completed_best(history, config)
    selection_fields = {
        "run": HISTORICAL_RUN, "input_length": config["data"]["max_source_length"],
        "learning_rate": config["training"]["learning_rate"], "epochs": history["epoch"],
        "updates": history["global_step"], "best_epoch": history["best_epoch"],
        "sha256": persistence["best.pt"], **best_state(best)["metrics"],
    }
    require_fields(selected, selection_fields, "Selected metadata vs run history")
    historical = historical_selection()
    require_fields(selection_fields, {key: historical[key] for key in selection_fields}, "Historical winner")
    require_fields(verification, {
        "format": 1, "status": "PASS", "run": HISTORICAL_RUN, "split": "validation",
        "generated_ids_identical": True, "predictions_identical": True, "precision": "bf16",
        "num_beams": 1, "validation_samples": EXPORT_SAMPLES, "test_evaluated": False,
        "checkpoint_sha256": selection_fields["sha256"], "checkpoint_state": best_state(best),
    }, "Export verification")
    check_study_identity(verification["identity"], config)
    manifest_hash = verification["identity"].get("input_manifest", "")
    if (not isinstance(manifest_hash, str) or len(manifest_hash) != 64
            or any(c not in "0123456789abcdef" for c in manifest_hash)):
        raise ValueError("Export verification lacks a valid Input manifest SHA256")
    samples = verification.get("samples", [])
    if len(samples) != EXPORT_SAMPLES or len({sample["id"] for sample in samples}) != EXPORT_SAMPLES:
        raise ValueError("Export verification samples differ from the expected validation protocol")

    summary = StringIO(newline="")
    with study_files["experiment_summary.csv"].open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        winner = max(rows, key=lambda row: float(row["rougeL"]), default=None)
        summary_fields = ("input_length", "learning_rate", "epochs", "best_epoch", "updates", *METRICS)
        if (len(rows) != 5 or len({row["run"] for row in rows}) != 5 or winner["run"] != HISTORICAL_RUN
                or any(float(winner[key]) != selection_fields[key] for key in summary_fields)):
            raise ValueError("Study summary differs from the verified winner")
        columns = [name for name in reader.fieldnames if name != "checkpoint"]
        writer = csv.DictWriter(summary, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    metadata = dict(selection_fields, model=config["model"]["id"], dataset=config["data"]["dataset_id"],
                    train_samples=TRAIN_RECORDS, validation_samples=VALIDATION_RECORDS, test_evaluated=False,
                    max_source_length=config["data"]["max_source_length"],
                    max_target_length=config["data"]["max_target_length"],
                    max_new_tokens=config["generation"]["max_new_tokens"], selection_decoding="greedy")
    files.update({name: run_files[name] for name in ("history.json", "loss_curve.png", "rouge_curve.png")})
    hashes = dict(asset_hashes, **{EXPORT_REPORT: sha256(verification_bytes).hexdigest()})
    hashes.update({name: persistence[name] for name in ("history.json", "loss_curve.png", "rouge_curve.png")})
    generated = {
        "validation_metrics.json": json.dumps(metadata, indent=2),
        "experiment_summary.csv": summary.getvalue(),
        "README.md": ("Historical TV2 mT5-small winner (I14). Input 1024 tokens, output 64 tokens, "
                      "LR 3e-4. Validation only. See inference.py and runtime_versions.json.\n"),
    }
    return files, hashes, generated


def pack(package, study, target):
    checksum = target.with_suffix(".zip.sha256")
    if (target.suffix != ".zip" or target.is_relative_to(package)
            or target.exists() or target.is_symlink() or checksum.exists() or checksum.is_symlink()):
        raise ValueError("Use a new .zip path outside the export directory")
    files, hashes, generated = validated_export(package, study)
    minimum = sum(p.stat().st_size for p in files.values()) + sum(len(s.encode()) for s in generated.values())
    if shutil.disk_usage(target.parent).free < minimum + (1 << 20):
        raise OSError(f"Insufficient storage for export ZIP at {target.parent}")

    with TemporaryDirectory(prefix=".mt5-pack-", dir=target.parent) as temp:
        staged_zip = Path(temp) / target.name
        staged_checksum = Path(temp) / checksum.name
        with ZipFile(staged_zip, "x", compression=ZIP_STORED) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, PREFIX + name)
            for name, content in generated.items():
                archive.writestr(PREFIX + name, content)
        with ZipFile(staged_zip, "a") as archive:
            manifest = {}
            for name in sorted(files.keys() | generated.keys()):
                with archive.open(PREFIX + name) as member:
                    manifest[name] = file_digest(member, "sha256").hexdigest()
                if name in hashes and manifest[name] != hashes[name]:
                    raise ValueError(f"Packaged asset changed: {name}")
            archive.writestr(PREFIX + "manifest.json", json.dumps(manifest, indent=2))
        staged_checksum.write_text(f"{digest(staged_zip)}  {target.name}\n", encoding="utf-8")
        os.link(staged_zip, target)
        try:
            os.link(staged_checksum, checksum)
        except OSError:
            target.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    target = args.zip.parent.resolve() / args.zip.name
    pack(args.package.resolve(), args.study.resolve(), target)
    print("HANDOFF PACKAGE READY", args.zip)


if __name__ == "__main__":
    main()
