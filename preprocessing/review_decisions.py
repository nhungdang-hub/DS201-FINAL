from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .category_mapper import CategoryNormalizer
from .cleaner import clean_content
from .loaders import iter_records
from .manual_review import _components
from .quality_filter import _comparable
from .reports import file_sha256, write_json, write_jsonl
from .schema import CANONICAL_CATEGORIES

RESOLVED = {
    "near_component": {"REMOVE_DUPLICATES", "KEEP_ALL"},
    "title_leakage": {"FIX", "ALREADY_EXCLUDED"},
    "short_content": {"KEEP", "REMOVE", "ALREADY_EXCLUDED"},
    "category_mapping": {"MAP_PROPOSED", "KEEP_KHAC_PROPOSED"},
}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _pipe(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split("|") if item.strip()]


def _load_id_counts(paths: list[Path]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in paths:
        for _, record in iter_records(path):
            if record.get("id"):
                counts[str(record["id"])] += 1
    return counts


def _current_near_components(report: Path) -> set[frozenset[str]]:
    rows = [row for row in _csv(report) if row.get("decision") == "manual_review"]
    indexed = _components(rows)
    return {frozenset(value["members"]) for value in indexed.values()}


def prepare_approved_decisions(root: Path, bundle: Path, output: Path) -> dict[str, Any]:
    normalized_paths = [
        root / "data/normalized/vnexpress.jsonl",
        root / "data/normalized/dantri.jsonl",
        root / "data/normalized/tuoitre.jsonl",
    ]
    normalized_counts = _load_id_counts(normalized_paths)
    clean_counts = _load_id_counts([root / "data/processed/unified_clean.jsonl"])
    duplicate_normalized = sorted(identity for identity, count in normalized_counts.items() if count != 1)
    duplicate_clean = sorted(identity for identity, count in clean_counts.items() if count != 1)
    if duplicate_normalized or duplicate_clean:
        raise ValueError(
            f"Non-unique IDs: normalized={duplicate_normalized[:10]}, clean={duplicate_clean[:10]}")

    component_rows = _csv(bundle / "near_duplicate_component_decisions.csv")
    current_components = _current_near_components(root / "data/reports/near_duplicate_review.csv")
    bundle_components = {frozenset(_pipe(row["member_ids"])) for row in component_rows}
    if bundle_components != current_components:
        missing = current_components - bundle_components
        extra = bundle_components - current_components
        raise ValueError(f"Component mismatch: missing={list(missing)}, extra={list(extra)}")

    decisions: list[dict[str, Any]] = []
    near_drop_ids: set[str] = set()
    near_keep_ids: set[str] = set()
    for row in component_rows:
        members = _pipe(row["member_ids"])
        if len(members) != int(row["component_size"]) or len(set(members)) != len(members):
            raise ValueError(f"Invalid component members: {row['component_id']}")
        if any(normalized_counts[identity] != 1 for identity in members):
            raise ValueError(f"Component ID missing/non-unique: {row['component_id']}")
        action = row["decision"]
        keep_id = row.get("keep_id_suggested", "").strip() or None
        remove_ids = _pipe(row.get("remove_ids_suggested"))
        if action == "REMOVE_DUPLICATES":
            if keep_id not in members or set(remove_ids) != set(members) - {keep_id}:
                raise ValueError(f"Invalid keep/remove set: {row['component_id']}")
            near_keep_ids.add(keep_id)
            near_drop_ids.update(remove_ids)
        elif action == "KEEP_ALL":
            if keep_id or remove_ids:
                raise ValueError(f"KEEP_ALL contains keep/remove IDs: {row['component_id']}")
            near_keep_ids.update(members)
        elif action != "REVIEW":
            raise ValueError(f"Unknown near action: {action}")
        decisions.append({
            "record_type": "near_component", "component_id": row["component_id"],
            "members": members, "action": action, "keep_id": keep_id,
            "remove_ids": remove_ids, "rationale": row.get("rationale", ""),
            "approval_status": "USER_APPROVED" if action in RESOLVED["near_component"]
            else "UNRESOLVED_NOT_APPLIED",
        })

    title_rows = _csv(bundle / "title_leakage_review_decisions.csv")
    for row in title_rows:
        identity, action = row["id"], row["review_decision"]
        if normalized_counts[identity] != 1:
            raise ValueError(f"Title decision ID missing/non-unique: {identity}")
        if action == "FIX":
            if clean_counts[identity] != 1:
                raise ValueError(f"FIX target absent from clean dataset: {identity}")
        elif action == "ALREADY_EXCLUDED":
            if clean_counts[identity] != 0:
                raise ValueError(f"ALREADY_EXCLUDED target is still clean: {identity}")
        elif action != "REVIEW":
            raise ValueError(f"Unknown title action: {action}")
        decisions.append({
            "record_type": "title_leakage", "id": identity, "source": row["source"],
            "action": action, "suggested_fix": row.get("suggested_fix", ""),
            "raw_row": row.get("raw_row", ""), "url": row.get("url", ""),
            "approval_status": "USER_APPROVED" if action in RESOLVED["title_leakage"]
            else "UNRESOLVED_NOT_APPLIED",
        })

    short_rows = _csv(bundle / "short_content_review_decisions.csv")
    for row in short_rows:
        identity, action = row["id"], row["review_decision"]
        if normalized_counts[identity] != 1:
            raise ValueError(f"Short decision ID missing/non-unique: {identity}")
        if action in {"KEEP", "REMOVE", "REVIEW"} and clean_counts[identity] != 1:
            raise ValueError(f"Short target absent from clean dataset: {identity}")
        if action == "ALREADY_EXCLUDED" and clean_counts[identity] != 0:
            raise ValueError(f"ALREADY_EXCLUDED target is still clean: {identity}")
        if action not in {"KEEP", "REMOVE", "REVIEW", "ALREADY_EXCLUDED"}:
            raise ValueError(f"Unknown short action: {action}")
        decisions.append({
            "record_type": "short_content", "id": identity, "source": row["source"],
            "action": action, "content_words": int(row["content_words"]),
            "raw_row": row.get("raw_row", ""), "url": row.get("url", ""),
            "approval_status": "USER_APPROVED" if action in RESOLVED["short_content"]
            else "UNRESOLVED_NOT_APPLIED",
        })

    category_rows = _csv(bundle / "category_mapping_review_proposals.csv")
    category_normalizer = CategoryNormalizer.from_file(root / "configs/category_mapping.yaml")
    approved_mappings: dict[str, str] = {}
    for row in category_rows:
        original, action = row["original"], row["review_decision"]
        current = category_normalizer.normalize(original)
        if current != row["existing_mapping"]:
            raise ValueError(
                f"Stale existing mapping for {original!r}: bundle={row['existing_mapping']}, current={current}")
        proposed = row.get("proposed_mapping", "").strip() or None
        if action == "MAP_PROPOSED":
            if proposed not in CANONICAL_CATEGORIES:
                raise ValueError(f"Invalid proposed category for {original!r}: {proposed}")
            approved_mappings[original] = proposed
        elif action == "KEEP_KHAC_PROPOSED":
            if proposed not in {None, "khac"}:
                raise ValueError(f"KEEP_KHAC has non-khac proposal: {original!r}")
        elif action != "REVIEW":
            raise ValueError(f"Unknown category action: {action}")
        decisions.append({
            "record_type": "category_mapping", "original": original,
            "count_at_review": int(row["count"]), "existing_mapping": current,
            "action": action, "proposed_mapping": proposed,
            "approval_status": "USER_APPROVED" if action in RESOLVED["category_mapping"]
            else "UNRESOLVED_NOT_APPLIED",
        })

    by_id: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in decisions:
        if item.get("id"):
            by_id[item["id"]].append((item["record_type"], item["action"]))
    conflicts: list[dict[str, Any]] = []
    for identity, actions in by_id.items():
        effective = {action for _, action in actions if action not in {"ALREADY_EXCLUDED"}}
        if "REMOVE" in effective and ("KEEP" in effective or "FIX" in effective):
            conflicts.append({"id": identity, "actions": actions, "reason": "drop_vs_keep_or_fix"})
    if near_drop_ids & near_keep_ids:
        conflicts.append({
            "ids": sorted(near_drop_ids & near_keep_ids), "reason": "near_drop_vs_keep"})
    if conflicts:
        raise ValueError(f"Ambiguous approved decisions: {conflicts}")

    bundle_hashes = {path.name: file_sha256(path) for path in sorted(bundle.glob("*.csv"))}
    raw_paths = [
        root / "data/raw/vnexpress_articles.jsonl",
        root / "data/raw/dantri-29362-schema-nhom.jsonl",
        root / "data/raw/tuoitre.jsonl",
    ]
    metadata = {
        "record_type": "metadata", "decision_version": "1.1",
        "approval_status": "USER_APPROVED_WITH_UNRESOLVED_REVIEW_ROWS_EXCLUDED",
        "user_confirmation": "Explicitly requested creation and application in this conversation.",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_bundle": str(bundle.resolve()), "source_bundle_sha256": bundle_hashes,
        "raw_inputs_sha256": {str(path.resolve()): file_sha256(path) for path in raw_paths},
        "seed": 42, "policy": {
            "review_rows": "fail_closed_keep_unchanged",
            "drop_precedence": "approved drop overrides fix only when explicitly conflict-free",
            "category_review_rows": "remain current mapping",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, [metadata] + decisions)
    summary = {
        "decision_file": str(output.resolve()), "records": len(decisions),
        "near_components": len(component_rows), "near_drop_ids": len(near_drop_ids),
        "title_actions": dict(Counter(row["review_decision"] for row in title_rows)),
        "short_actions": dict(Counter(row["review_decision"] for row in short_rows)),
        "category_actions": dict(Counter(row["review_decision"] for row in category_rows)),
        "approved_category_mappings": len(approved_mappings),
        "unresolved_records": sum(item["approval_status"] == "UNRESOLVED_NOT_APPLIED"
                                  for item in decisions),
        "conflicts": conflicts,
    }
    write_json(output.with_name("approved_decisions_summary.json"), summary)
    return summary


def load_decisions(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [record for _, record in iter_records(path)]
    metadata = next((row for row in rows if row.get("record_type") == "metadata"), None)
    if not metadata or not str(metadata.get("approval_status", "")).startswith("USER_APPROVED"):
        raise ValueError("Decision file lacks explicit user approval")
    return metadata, [row for row in rows if row.get("record_type") != "metadata"]


def dry_run(decision_file: Path, dataset: Path, report: Path) -> dict[str, Any]:
    metadata, decisions = load_decisions(decision_file)
    clean_records = {record["id"]: record for _, record in iter_records(dataset)}
    near_drop = {
        identity for row in decisions
        if row["record_type"] == "near_component" and row["approval_status"] == "USER_APPROVED"
        for identity in row.get("remove_ids", [])
    }
    short_drop = {
        row["id"] for row in decisions
        if row["record_type"] == "short_content" and row["action"] == "REMOVE"
        and row["approval_status"] == "USER_APPROVED"
    }
    short_keep = {
        row["id"] for row in decisions
        if row["record_type"] == "short_content" and row["action"] == "KEEP"
        and row["approval_status"] == "USER_APPROVED"
    }
    fix_ids = {
        row["id"] for row in decisions
        if row["record_type"] == "title_leakage" and row["action"] == "FIX"
        and row["approval_status"] == "USER_APPROVED"
    }
    missing_drop = sorted((near_drop | short_drop) - set(clean_records))
    missing_fix = sorted(fix_ids - set(clean_records))
    invalid_fixes: list[dict[str, Any]] = []
    projected_fix_words: dict[str, int] = {}
    for identity in sorted(fix_ids):
        record = clean_records.get(identity)
        if not record:
            continue
        lines = record["content"].split("\n")
        if not lines or _comparable(lines[0]) != _comparable(record["title"]):
            invalid_fixes.append({"id": identity, "reason": "first_line_no_longer_matches_title"})
            continue
        fixed = "\n".join(lines[1:]).strip()
        if not fixed:
            invalid_fixes.append({"id": identity, "reason": "empty_after_fix"})
            continue
        projected_fix_words[identity] = len(fixed.split())
        if len(fixed.split()) < 100 and identity not in short_keep:
            invalid_fixes.append({
                "id": identity, "reason": "below_min_content_words_after_fix",
                "content_words": len(fixed.split())})

    unresolved = [row for row in decisions if row["approval_status"] == "UNRESOLVED_NOT_APPLIED"]
    overlap_drop = near_drop & short_drop
    effective_drop = near_drop | short_drop
    combined = []
    by_id: dict[str, list[str]] = defaultdict(list)
    for row in decisions:
        if row.get("id"):
            by_id[row["id"]].append(f"{row['record_type']}:{row['action']}")
    for identity, actions in sorted(by_id.items()):
        if len(actions) > 1:
            combined.append({"id": identity, "actions": actions})
    errors = []
    if missing_drop:
        errors.append({"missing_drop_ids": missing_drop})
    if missing_fix:
        errors.append({"missing_fix_ids": missing_fix})
    if invalid_fixes:
        errors.append({"invalid_fixes": invalid_fixes})
    summary = {
        "status": "PASS" if not errors else "FAIL",
        "decision_version": metadata["decision_version"],
        "dataset": str(dataset.resolve()), "dataset_records": len(clean_records),
        "near_drop_ids": sorted(near_drop), "near_drop_count": len(near_drop),
        "short_drop_ids": sorted(short_drop), "short_drop_count": len(short_drop),
        "short_keep_ids": sorted(short_keep), "short_keep_count": len(short_keep),
        "drop_overlap_count": len(overlap_drop),
        "effective_drop_count": len(effective_drop),
        "fix_ids": sorted(fix_ids), "fix_count": len(fix_ids),
        "projected_fix_words": projected_fix_words,
        "projected_records": len(clean_records) - len(effective_drop),
        "unresolved_count": len(unresolved),
        "unresolved_by_type": dict(Counter(row["record_type"] for row in unresolved)),
        "combined_decisions": combined, "errors": errors,
        "outputs_modified": False,
    }
    write_json(report, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and validate approved review decisions")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--root", type=Path, default=Path("."))
    prepare.add_argument("--bundle", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("dry-run")
    check.add_argument("--decisions", type=Path, required=True)
    check.add_argument("--dataset", type=Path, default=Path("data/processed/unified_clean.jsonl"))
    check.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_approved_decisions(args.root.resolve(), args.bundle.resolve(), args.output)
    else:
        result = dry_run(args.decisions, args.dataset, args.report)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status", "PASS") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
