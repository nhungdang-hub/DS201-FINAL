from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .manual_review import _components
from .quality_filter import _comparable
from .reports import file_sha256, write_json
from .schema import TRAINING_FIELDS, validate_canonical


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_release(release: Path, current_data: Path, backup: Path) -> dict[str, Any]:
    manifest = _json(release / "manifest.json")
    application = _json(release / "reports/application_report.json")
    errors: list[str] = []
    clean_records: dict[str, dict[str, Any]] = {}
    urls: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    with (release / "processed/unified_clean.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            schema_errors = validate_canonical(record)
            if schema_errors:
                errors.append(f"canonical_schema:{line_number}:{schema_errors}")
            identity = record["id"]
            if identity in clean_records:
                errors.append(f"duplicate_id:{identity}")
            clean_records[identity] = record
            urls[record["url"]] += 1
            source_counts[record["source"]] += 1
            category_counts[record["category"]] += 1
    duplicate_urls = sorted(url for url, count in urls.items() if count > 1)
    if duplicate_urls:
        errors.append(f"duplicate_urls:{len(duplicate_urls)}")

    dropped = set(application["dropped_ids"]["near_duplicate"]) | set(
        application["dropped_ids"]["short_content"])
    remaining_dropped = sorted(dropped & set(clean_records))
    if remaining_dropped:
        errors.append(f"dropped_ids_remain:{remaining_dropped}")
    leakage_remaining = []
    for identity in application["fixed_ids"]:
        record = clean_records.get(identity)
        if not record:
            errors.append(f"fixed_id_missing:{identity}")
            continue
        first_line = record["content"].split("\n", 1)[0]
        if _comparable(first_line) == _comparable(record["title"]):
            leakage_remaining.append(identity)
    if leakage_remaining:
        errors.append(f"fixed_leakage_remains:{leakage_remaining}")

    training_ids: set[str] = set()
    with (release / "processed/training_ready.jsonl").open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            if tuple(record) != TRAINING_FIELDS:
                errors.append(f"training_schema:{line_number}")
            training_ids.add(record["id"])
    if training_ids != set(clean_records):
        errors.append("training_ids_do_not_match_clean")

    split_by_id: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        count = 0
        with (release / f"splits/{split}.jsonl").open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                record = json.loads(line)
                if tuple(record) != TRAINING_FIELDS:
                    errors.append(f"split_schema:{split}:{line_number}")
                identity = record["id"]
                if identity in split_by_id:
                    errors.append(f"id_across_splits:{identity}")
                split_by_id[identity] = split
                count += 1
        split_counts[split] = count
    if set(split_by_id) != set(clean_records):
        errors.append("split_ids_do_not_match_clean")

    near_path = release / "reports/near_duplicate_review.csv"
    with near_path.open("r", encoding="utf-8-sig", newline="") as handle:
        near_rows = [row for row in csv.DictReader(handle)
                     if row.get("decision") == "manual_review"]
    component_index = _components(near_rows) if near_rows else {}
    cross_pairs = [
        (row["id_a"], row["id_b"]) for row in near_rows
        if split_by_id.get(row["id_a"]) != split_by_id.get(row["id_b"])
    ]
    cross_components = set()
    for value in component_index.values():
        splits = {split_by_id.get(identity) for identity in value["members"]}
        if len(splits) > 1:
            cross_components.add(value["component_id"])
    if cross_pairs or cross_components:
        errors.append(
            f"near_across_splits:pairs={len(cross_pairs)},components={len(cross_components)}")

    raw_hash_checks = {
        path: file_sha256(path) == expected
        for path, expected in manifest["raw_inputs"].items()
    }
    if not all(raw_hash_checks.values()):
        errors.append("raw_hash_mismatch")
    backup_manifest = _json(backup / "backup_manifest.json")
    backup_checks: dict[str, bool] = {}
    current_checks: dict[str, bool] = {}
    for relative, expected in backup_manifest["files"].items():
        backup_checks[relative] = file_sha256(backup / relative) == expected
        current_checks[relative] = file_sha256(current_data / relative) == expected
    if not all(backup_checks.values()):
        errors.append("backup_hash_mismatch")
    if not all(current_checks.values()):
        errors.append("v1_current_files_changed")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "release_records": len(clean_records),
        "training_records": len(training_ids),
        "split_counts": split_counts,
        "source_distribution": dict(source_counts),
        "category_distribution": dict(category_counts),
        "duplicate_ids": 0,
        "duplicate_urls": len(duplicate_urls),
        "manual_near_pairs_remaining": len(near_rows),
        "manual_near_components_remaining": len({
            value["component_id"] for value in component_index.values()}),
        "near_pairs_across_splits": len(cross_pairs),
        "near_components_across_splits": len(cross_components),
        "approved_drops_remaining": len(remaining_dropped),
        "fixed_leakage_remaining": len(leakage_remaining),
        "raw_hash_checks": raw_hash_checks,
        "backup_hash_checks": backup_checks,
        "v1_current_unchanged_checks": current_checks,
        "unresolved_count": application["unresolved_count"],
        "ready_to_freeze": application["ready_to_freeze"] and not errors,
        "errors": errors,
    }
    write_json(release / "reports/release_audit.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a versioned dataset release")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--current-data", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()
    result = audit_release(args.release, args.current_data, args.backup)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
