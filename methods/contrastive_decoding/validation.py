"""Audit the pinned DS201 validation files and the fixed pilot subset."""

from collections import Counter
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_order_sha256(ids) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def index_jsonl(path: Path, fields: tuple[str, ...]) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if any(not isinstance(row.get(field), str) for field in ("id", *fields)):
                raise ValueError(f"Missing or invalid field in {path.name}")
            if row["id"] in records:
                raise ValueError(f"Duplicate ID {row['id']} in {path.name}")
            records[row["id"]] = row
    return records


def load_pilot(config: dict, pilot_dir: Path, validation_files: tuple[Path, Path] | None = None):
    """Return ordered pilot rows, frozen v4 predictions and verified revision evidence."""
    if config["split"] != "validation":
        raise ValueError("CAD development accepts only validation")
    if validation_files is None:
        from huggingface_hub import hf_hub_download

        validation_files = tuple(
            Path(hf_hub_download(config["id"], "validation.jsonl", repo_type="dataset", revision=config[key]))
            for key in ("baseline_revision", "group_revision")
        )

    ids = json.loads((pilot_dir / "pilot_ids.json").read_text(encoding="utf-8"))
    if (not isinstance(ids, list) or len(ids) != config["pilot_rows"]
            or not all(isinstance(value, str) for value in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Pilot list must contain the configured number of unique string IDs")
    if id_order_sha256(ids) != config["pilot_id_order_sha256"]:
        raise ValueError("Pilot ID/order differs from the approved pilot_ids.json")
    fields = ("text", "summary", "source")
    validation = [index_jsonl(path, fields) for path in validation_files]
    first, second = validation
    file_hashes = [file_sha256(path) for path in validation_files]
    if any(len(records) != config["validation_rows"] for records in validation):
        raise ValueError("Wrong validation set size")
    missing = {key: sorted(set(ids).difference(records))
               for key, records in zip(("baseline", "group"), validation)}
    if any(missing.values()):
        raise ValueError(f"Missing validation pilot IDs: {missing}")
    mismatches = {field: [i for i in ids if first[i][field] != second[i][field]]
                  for field in ("id", *fields)}
    if any(mismatches.values()):
        raise ValueError(f"Validation revision pilot mismatches: {mismatches}")
    if any(id_order_sha256(records) != config["validation_order_sha256"] for records in validation):
        raise ValueError("Full validation ID order differs from the frozen I32 validation set")
    if any(value != config["validation_file_sha256"] for value in file_hashes):
        raise ValueError("Validation file content differs from the verified revision snapshots")

    baseline_path = pilot_dir / "baseline_pilot.jsonl"
    baseline_sha = file_sha256(baseline_path)
    if baseline_sha != config["baseline_pilot_sha256"]:
        raise ValueError("Pilot baseline file differs from the verified I32 Beam 3 subset")
    baseline = index_jsonl(baseline_path, ("reference", "prediction", "source"))
    if baseline.keys() != set(ids):
        raise ValueError("Baseline prediction IDs differ from the approved pilot set")
    for i in ids:
        if (baseline[i]["reference"], baseline[i]["source"]) != (second[i]["summary"], second[i]["source"]):
            raise ValueError(f"Frozen baseline metadata differs for ID {i}")

    rows = [second[i] for i in ids]
    audit = {
        "dataset": config["id"], "split": "validation",
        "baseline_revision": config["baseline_revision"], "group_revision": config["group_revision"],
        "validation_rows_per_revision": [len(first), len(second)],
        "validation_file_sha256": file_hashes,
        "full_validation_id_order_sha256": id_order_sha256(first),
        "pilot_ids_checked": len(rows), "pilot_id_order_sha256": id_order_sha256(ids),
        "pilot_field_mismatch_counts": {field: len(bad) for field, bad in mismatches.items()},
        "pilot_source_counts": dict(Counter(row["source"] for row in rows)),
        "baseline_pilot_sha256": baseline_sha,
    }
    return rows, baseline, audit
