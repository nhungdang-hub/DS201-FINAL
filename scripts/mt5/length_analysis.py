"""Reproduce historical I12 input-length analysis with verified validation predictions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from models.mt5.offline import digest, json_text
from scripts.mt5.provenance import (SOURCE, VALIDATION_RECORDS, check_checkpoint,
                                    historical_selection, read_json, require_fields)


def verified_predictions(folder, checkpoint_path, expected_hash, config, identity, rows):
    from models.mt5.checkpoints import read_checkpoint

    checkpoint_hash = digest(checkpoint_path)
    if checkpoint_hash != expected_hash:
        raise ValueError("Checkpoint SHA256 differs from the historical I12 checkpoint")
    checkpoint = read_checkpoint(checkpoint_path)
    check_checkpoint(checkpoint, "best", config, identity)
    if digest(checkpoint_path) != checkpoint_hash:
        raise ValueError("Checkpoint changed during prediction verification")
    report = read_json(folder / "metrics.json")
    require_fields(report, {"split": "validation", "records": len(rows), "num_beams": 1,
                            "batch_size": 8, "precision": "bf16"}, "Evaluation protocol")
    if report.get("device", "").split(":")[0] != "cuda":
        raise ValueError("Evaluation protocol: CUDA BF16 required")
    predictions = (folder / "predictions.jsonl").read_bytes()
    require_fields(report["provenance"], {
        "format": 1,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint": {key: checkpoint[key] for key in ("format", "kind", "run_id", "identity")},
        "config_sha256": sha256(json_text(config).encode("utf-8")).hexdigest(),
        "predictions_sha256": sha256(predictions).hexdigest(),
        "identity": identity, "max_samples": None, "test_evaluated": False,
        "max_source_length": config["data"]["max_source_length"],
        "max_target_length": config["data"]["max_target_length"],
        "generation": dict(config["generation"], num_beams=1, do_sample=False),
    }, "Prediction provenance")
    records = [json.loads(line) for line in predictions.splitlines() if line.strip()]
    if len(records) != len(rows):
        raise ValueError("Prediction row count differs from validation")
    by_id = {}
    for row, record in zip(rows, records, strict=True):
        require_fields(record, {"id": row["id"], "reference": row["summary"],
                                "source": row["source"]}, "Prediction row")
        if row["id"] in by_id:
            raise ValueError("Duplicate validation ID")
        by_id[row["id"]] = record
    return by_id


def main():
    import csv
    import statistics
    from collections import defaultdict

    from models.mt5.offline import deployment, local_dataset
    from models.mt5.tokenizer import load_tokenizer
    from models.mt5.metrics import rouge_scores
    from models.mt5.utils import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--checkpoint-512", type=Path, required=True)
    parser.add_argument("--checkpoint-1024", type=Path, required=True)
    args = parser.parse_args()
    bundle, identity = deployment(args.bundle)
    root = args.analysis

    ds = local_dataset(
        bundle / "dataset",
        identity["dataset"]["splits"]
    )

    rows = ds["validation"]

    if len(rows) != VALIDATION_RECORDS:
        raise ValueError("Input Length Analysis requires all validation records")
    baseline = read_json(SOURCE / "reports/mt5/experiments/baseline/persistence.json")
    predictions = {}
    for length, name, checkpoint, expected_hash in (
        (512, "baseline", args.checkpoint_512, baseline["best.pt"]),
        (1024, "length_1024", args.checkpoint_1024, historical_selection()["sha256"]),
    ):
        config = load_config(SOURCE / f"configs/mt5/experiments/{name}.yaml")
        predictions[length] = verified_predictions(
            root / f"length_{length}", checkpoint, expected_hash, config, identity, rows,
        )

    tok = load_tokenizer(bundle / "model", local_files_only=True)

    groups = defaultdict(list)
    details = []

    def length_group(n):
        if n <= 512:
            return "01: 1-512"
        if n <= 1024:
            return "02: 513-1024"
        if n <= 2048:
            return "03: 1025-2048"
        return "04: >2048"

    for start in range(0, len(rows), 32):

        batch = [
            rows[i]
            for i in range(start, min(start + 32, len(rows)))
        ]

        encoded = tok(
            [r["text"] for r in batch],
            truncation=False,
            padding=False,
            add_special_tokens=True,
            verbose=False
        )["input_ids"]

        for row, ids in zip(batch, encoded):

            n = len(ids)
            row_id = row["id"]

            item = {
                "id": row_id,
                "source": row["source"],
                "source_tokens": n,
                "length_group": length_group(n),
                "truncated_512": n > 512,
                "truncated_1024": n > 1024
            }

            details.append(item)

            groups[("length", length_group(n))].append(row_id)
            groups[("source", row["source"])].append(row_id)
            groups[("overall", "all")].append(row_id)

    if len(details) != VALIDATION_RECORDS:
        raise ValueError("Tokenized row count differs from validation")

    results = []

    for (dimension, group), ids in sorted(groups.items()):

        result = {
            "dimension": dimension,
            "group": group,
            "samples": len(ids)
        }

        for length in (512, 1024):

            recs = [predictions[length][i] for i in ids]

            metrics = rouge_scores(
                [r["prediction"] for r in recs],
                [r["reference"] for r in recs]
            )

            for key in ("rouge1", "rouge2", "rougeL"):
                result[f"{key}_{length}"] = metrics[key]

            result[f"inference_ms_{length}"] = statistics.mean(
                r["inference_time_ms"] for r in recs
            )

        result["delta_rougeL_pp"] = 100 * (
            result["rougeL_1024"] - result["rougeL_512"]
        )

        results.append(result)

    with (root / "stratified_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    with (root / "article_lengths.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(details[0])
        )

        writer.writeheader()
        writer.writerows(details)

    print(json.dumps(results, indent=2, ensure_ascii=False))

    print("Truncation 512:",
          sum(r["truncated_512"] for r in details) / len(details))

    print("Truncation 1024:",
          sum(r["truncated_1024"] for r in details) / len(details))

    print("I12 ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
