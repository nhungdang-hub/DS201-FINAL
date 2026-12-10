from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .dedup import (enrich_near_duplicate_rows, exact_deduplicate,
                    near_duplicate_groups, remove_auto_near_duplicates)
from .main import _length_summary, _split_stats
from .quality_filter import _comparable
from .reports import (distribution_rows, file_sha256, write_csv, write_json,
                      write_jsonl)
from .review_decisions import load_decisions
from .schema import (CANONICAL_FIELDS, TRAINING_FIELDS, to_training_record,
                     validate_canonical)
from .splitter import split_records


def build_category_config(decision_file: Path, current_config: Path, output: Path) -> dict[str, Any]:
    _, decisions = load_decisions(decision_file)
    with current_config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    mapping = dict(config.get("mapping", config))
    applied: dict[str, str] = {}
    for row in decisions:
        if (row["record_type"] == "category_mapping"
                and row["approval_status"] == "USER_APPROVED"
                and row["action"] == "MAP_PROPOSED"):
            mapping[row["original"]] = row["proposed_mapping"]
            applied[row["original"]] = row["proposed_mapping"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump({"mapping": mapping}, allow_unicode=True, sort_keys=True),
        encoding="utf-8")
    summary = {
        "source_config": str(current_config.resolve()),
        "version_config": str(output.resolve()),
        "approved_mappings_applied": len(applied),
        "applied": dict(sorted(applied.items())),
        "current_config_modified": False,
    }
    write_json(output.with_suffix(".summary.json"), summary)
    return summary


def _derive_actions(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    near_drop = {
        identity for row in decisions
        if row["record_type"] == "near_component" and row["approval_status"] == "USER_APPROVED"
        for identity in row.get("remove_ids", [])
    }
    short_drop = {
        row["id"] for row in decisions
        if row["record_type"] == "short_content" and row["approval_status"] == "USER_APPROVED"
        and row["action"] == "REMOVE"
    }
    short_keep = {
        row["id"] for row in decisions
        if row["record_type"] == "short_content" and row["approval_status"] == "USER_APPROVED"
        and row["action"] == "KEEP"
    }
    fix_ids = {
        row["id"] for row in decisions
        if row["record_type"] == "title_leakage" and row["approval_status"] == "USER_APPROVED"
        and row["action"] == "FIX"
    }
    unresolved = [row for row in decisions if row["approval_status"] == "UNRESOLVED_NOT_APPLIED"]
    return {
        "near_drop": near_drop, "short_drop": short_drop, "short_keep": short_keep,
        "effective_drop": near_drop | short_drop, "fix_ids": fix_ids,
        "unresolved": unresolved,
    }


def apply_decisions(decision_file: Path, base_dir: Path, release_dir: Path,
                    preprocessing_config: Path, seed: int,
                    raw_paths: list[Path]) -> dict[str, Any]:
    metadata, decisions = load_decisions(decision_file)
    actions = _derive_actions(decisions)
    base_clean = base_dir / "processed/unified_clean.jsonl"
    records: list[dict[str, Any]] = []
    with base_clean.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Base dataset contains duplicate IDs")
    missing_drop = sorted(actions["effective_drop"] - set(by_id))
    missing_fix = sorted(actions["fix_ids"] - set(by_id))
    if missing_drop or missing_fix:
        raise ValueError(f"Decision targets missing: drop={missing_drop}, fix={missing_fix}")

    fixed_rows: list[dict[str, Any]] = []
    output_records: list[dict[str, Any]] = []
    for record in records:
        identity = record["id"]
        if identity in actions["effective_drop"]:
            continue
        item = dict(record)
        if identity in actions["fix_ids"]:
            lines = item["content"].split("\n")
            if not lines or _comparable(lines[0]) != _comparable(item["title"]):
                raise ValueError(f"Leakage rule no longer holds for {identity}")
            before_words = len(item["content"].split())
            item["content"] = "\n".join(lines[1:]).strip()
            after_words = len(item["content"].split())
            if not item["content"] or (after_words < 100 and identity not in actions["short_keep"]):
                raise ValueError(f"Unsafe leakage fix for {identity}: {after_words} words")
            errors = validate_canonical(item)
            if errors:
                raise ValueError(f"Schema error after leakage fix {identity}: {errors}")
            fixed_rows.append({
                "id": identity, "source": item["source"],
                "before_words": before_words, "after_words": after_words,
                "removed_first_line": lines[0],
            })
        output_records.append(item)

    output_records.sort(key=lambda record: (record["source"], record["id"]))
    output_records, exact_removed = exact_deduplicate(output_records)
    with preprocessing_config.open("r", encoding="utf-8") as handle:
        pipeline_config = yaml.safe_load(handle)
    near_rows, groups = near_duplicate_groups(output_records, pipeline_config["dedup"])
    near_rows = enrich_near_duplicate_rows(near_rows, output_records)
    output_records, auto_near_removed = remove_auto_near_duplicates(output_records, near_rows)
    output_records.sort(key=lambda record: (record["source"], record["id"]))

    splits = split_records(output_records, groups, pipeline_config["split"], seed)
    split_stats = _split_stats(splits, groups)
    if any(split_stats["leakage"].values()):
        raise RuntimeError(f"Release split leakage: {split_stats['leakage']}")
    if len({record["id"] for record in output_records}) != len(output_records):
        raise RuntimeError("Release contains duplicate IDs")
    if actions["effective_drop"] & {record["id"] for record in output_records}:
        raise RuntimeError("Approved drop ID remains in release")
    for identity in actions["fix_ids"]:
        record = next(record for record in output_records if record["id"] == identity)
        first_line = record["content"].split("\n", 1)[0]
        if _comparable(first_line) == _comparable(record["title"]):
            raise RuntimeError(f"Leakage remains after fix: {identity}")

    release_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(release_dir / "processed/unified_clean.jsonl", output_records, CANONICAL_FIELDS)
    training = [to_training_record(record) for record in output_records]
    write_jsonl(release_dir / "processed/training_ready.jsonl", training, TRAINING_FIELDS)
    for name in ("train", "validation", "test"):
        write_jsonl(
            release_dir / f"splits/{name}.jsonl",
            [to_training_record(record) for record in splits[name]], TRAINING_FIELDS)

    write_csv(release_dir / "reports/source_distribution.csv",
              distribution_rows(output_records, "source"))
    write_csv(release_dir / "reports/category_distribution.csv",
              distribution_rows(output_records, "category"))
    write_csv(
        release_dir / "reports/near_duplicate_review.csv", near_rows,
        ["id_a", "source_a", "url_a", "title_a", "content_a",
         "id_b", "source_b", "url_b", "title_b", "content_b",
         "jaccard_similarity", "simhash_distance", "decision"])
    write_csv(release_dir / "reports/fixed_title_leakage.csv", fixed_rows)
    write_json(release_dir / "reports/split_statistics.json", split_stats)
    length_stats = {
        "overall": _length_summary(output_records),
        "by_source": {
            source: _length_summary([record for record in output_records
                                     if record["source"] == source])
            for source in ("vnexpress", "dantri", "tuoitre")
        },
        "by_category": {
            category: _length_summary([record for record in output_records
                                       if record["category"] == category])
            for category in sorted({record["category"] for record in output_records})
        },
    }
    write_json(release_dir / "reports/length_statistics.json", length_stats)

    unresolved_by_type = dict(Counter(row["record_type"] for row in actions["unresolved"]))
    application = {
        "decision_version": metadata["decision_version"],
        "approval_status": metadata["approval_status"],
        "base_dataset": str(base_clean.resolve()),
        "base_records": len(records),
        "approved_near_removed": len(actions["near_drop"]),
        "approved_short_removed": len(actions["short_drop"]),
        "approved_short_kept": len(actions["short_keep"]),
        "approved_effective_removed": len(actions["effective_drop"]),
        "approved_title_fixed": len(fixed_rows),
        "post_fix_exact_removed": len(exact_removed),
        "post_fix_auto_near_removed": len(auto_near_removed),
        "release_records": len(output_records),
        "unresolved_count": len(actions["unresolved"]),
        "unresolved_by_type": unresolved_by_type,
        "dropped_ids": {
            "near_duplicate": sorted(actions["near_drop"]),
            "short_content": sorted(actions["short_drop"]),
        },
        "fixed_ids": sorted(actions["fix_ids"]),
        "ready_to_freeze": False,
        "ready_to_freeze_reason": (
            "Release has unresolved REVIEW decisions."
            if actions["unresolved"] else
            "All review decisions are resolved, but Dataset Freeze was not authorized."),
    }
    write_json(release_dir / "reports/application_report.json", application)

    for name in ("data_profile.json", "rejected_records.jsonl"):
        source = base_dir / "reports" / name
        if source.is_file():
            target = release_dir / "reports" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    output_files = sorted(
        path for path in release_dir.rglob("*")
        if path.is_file() and path.name not in {"manifest.json", "release_audit.json"})
    manifest = {
        "version": "1.1", "decision_file": str(decision_file.resolve()),
        "decision_file_sha256": file_sha256(decision_file),
        "base_pipeline": str(base_dir.resolve()),
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "raw_inputs": {
            str(path.resolve()): file_sha256(path) for path in raw_paths
        },
        "outputs": {
            str(path.resolve()): file_sha256(path) for path in output_files
        },
        "application": application,
    }
    write_json(release_dir / "manifest.json", manifest)
    return application


def create_backup(source_root: Path, backup_root: Path) -> dict[str, Any]:
    relative_paths = [
        Path("processed/unified_clean.jsonl"),
        Path("processed/training_ready.jsonl"),
        Path("splits/train.jsonl"),
        Path("splits/validation.jsonl"),
        Path("splits/test.jsonl"),
    ]
    if any((backup_root / path).exists() for path in relative_paths):
        raise FileExistsError(f"Backup already exists; refusing overwrite: {backup_root}")
    hashes: dict[str, str] = {}
    for relative in relative_paths:
        source, target = source_root / relative, backup_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hash, target_hash = file_sha256(source), file_sha256(target)
        if source_hash != target_hash:
            raise IOError(f"Backup hash mismatch: {relative}")
        hashes[str(relative)] = target_hash
    result = {
        "version": "1.0_backup", "source_root": str(source_root.resolve()),
        "backup_root": str(backup_root.resolve()),
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "files": hashes,
    }
    write_json(backup_root / "backup_manifest.json", result)
    return result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Apply approved manual-review decisions")
    sub = parser.add_subparsers(dest="command", required=True)
    category = sub.add_parser("category-config")
    category.add_argument("--decisions", type=Path, required=True)
    category.add_argument("--current", type=Path, required=True)
    category.add_argument("--output", type=Path, required=True)
    backup = sub.add_parser("backup")
    backup.add_argument("--source-root", type=Path, required=True)
    backup.add_argument("--backup-root", type=Path, required=True)
    apply = sub.add_parser("apply")
    apply.add_argument("--decisions", type=Path, required=True)
    apply.add_argument("--base-dir", type=Path, required=True)
    apply.add_argument("--release-dir", type=Path, required=True)
    apply.add_argument("--config", type=Path, default=Path("configs/preprocessing.yaml"))
    apply.add_argument("--seed", type=int, default=42)
    apply.add_argument("--vnexpress", type=Path, required=True)
    apply.add_argument("--dantri", type=Path, required=True)
    apply.add_argument("--tuoitre", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "category-config":
        result = build_category_config(args.decisions, args.current, args.output)
    elif args.command == "backup":
        result = create_backup(args.source_root, args.backup_root)
    else:
        result = apply_decisions(
            args.decisions, args.base_dir, args.release_dir, args.config, args.seed,
            [args.vnexpress, args.dantri, args.tuoitre])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
