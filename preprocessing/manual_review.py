from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .config import load_config
from .loaders import iter_records
from .quality_filter import assess_quality
from .reports import write_csv, write_json, write_jsonl

PREVIEW_CHARS = 500


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _split_index(split_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        path = split_dir / f"{split}.jsonl"
        for _, record in iter_records(path):
            identity = str(record.get("id") or "")
            if identity in result:
                raise ValueError(f"ID appears in multiple splits: {identity}")
            result[identity] = split
    return result


def _components(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    identities = {str(row[key]) for row in rows for key in ("id_a", "id_b")}
    parent = {identity: identity for identity in identities}

    def find(identity: str) -> str:
        while parent[identity] != identity:
            parent[identity] = parent[parent[identity]]
            identity = parent[identity]
        return identity

    for row in rows:
        left, right = str(row["id_a"]), str(row["id_b"])
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
    members: dict[str, list[str]] = defaultdict(list)
    for identity in sorted(identities):
        members[find(identity)].append(identity)
    ordered = sorted(members.values(), key=lambda values: values[0])
    result: dict[str, dict[str, Any]] = {}
    for number, values in enumerate(ordered, 1):
        component_id = f"near_component_{number:04d}"
        for identity in values:
            result[identity] = {"component_id": component_id, "members": values}
    return result


def _warning_row(record: dict[str, Any], split_by_id: dict[str, str],
                 raw_refs: dict[str, dict[str, Any]], warning: str,
                 threshold: int) -> dict[str, Any]:
    identity = str(record["id"])
    raw = raw_refs.get(identity, {})
    detail = (
        f"len(content.split()) < {threshold}"
        if warning == "content_too_short"
        else "_comparable(first content line) == _comparable(title), title non-empty"
    )
    return {
        "id": identity,
        "source": record["source"],
        "url": record["url"],
        "title": record["title"],
        "content_words": len(record["content"].split()),
        "content_preview": record["content"][:PREVIEW_CHARS],
        "split": split_by_id.get(identity, ""),
        "warning_rule": warning,
        "rule_detail": detail,
        "raw_file": raw.get("raw_file", ""),
        "raw_row": raw.get("raw_row", ""),
        "raw_category": raw.get("raw_category", ""),
        "review_decision": "",
        "review_notes": "",
    }


def build_manual_review_reports(root: Path, config_path: Path) -> dict[str, Any]:
    reports = root / "data" / "reports"
    output = reports / "manual_review"
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)

    near_all = _read_csv(reports / "near_duplicate_review.csv")
    near_manual = [row for row in near_all if row.get("decision") == "manual_review"]
    near_ids = {row[key] for row in near_manual for key in ("id_a", "id_b")}
    split_by_id = _split_index(root / "data" / "splits")

    wanted_warnings = {"content_too_short", "title_at_content_start_possible_leakage"}
    warning_records: dict[str, list[dict[str, Any]]] = {warning: [] for warning in wanted_warnings}
    selected_records: dict[str, dict[str, Any]] = {}
    normalized_paths = [
        root / "data" / "normalized" / "vnexpress.jsonl",
        root / "data" / "normalized" / "dantri.jsonl",
        root / "data" / "normalized" / "tuoitre.jsonl",
    ]
    for path in normalized_paths:
        for _, record in iter_records(path):
            result = assess_quality(record, config["quality"])
            identity = str(record.get("id") or "")
            if identity in near_ids or wanted_warnings.intersection(result.warnings):
                selected_records[identity] = record
            for warning in wanted_warnings.intersection(result.warnings):
                warning_records[warning].append(record)

    target_ids = set(selected_records)
    raw_refs: dict[str, dict[str, Any]] = {}
    raw_paths = [
        root / "data" / "raw" / "vnexpress_articles.jsonl",
        root / "data" / "raw" / "dantri-29362-schema-nhom.jsonl",
        root / "data" / "raw" / "tuoitre.jsonl",
    ]
    for path in raw_paths:
        for row_number, record in iter_records(path):
            identity = str(record.get("id") or "")
            if identity in target_ids:
                raw_refs[identity] = {
                    "raw_file": str(path.resolve()),
                    "raw_row": row_number,
                    "raw_category": record.get("category"),
                }

    near_enriched: list[dict[str, Any]] = []
    near_fulltext: list[dict[str, Any]] = []
    for row in near_manual:
        left, right = selected_records.get(row["id_a"], {}), selected_records.get(row["id_b"], {})
        near_enriched.append({
            "id_a": row["id_a"], "source_a": row["source_a"],
            "title_a": left.get("title"), "url_a": left.get("url"),
            "content_preview_a": (left.get("content") or "")[:PREVIEW_CHARS],
            "id_b": row["id_b"], "source_b": row["source_b"],
            "title_b": right.get("title"), "url_b": right.get("url"),
            "content_preview_b": (right.get("content") or "")[:PREVIEW_CHARS],
            "jaccard_similarity": row["jaccard_similarity"],
            "simhash_distance": row["simhash_distance"],
            "split_a": split_by_id.get(row["id_a"], ""),
            "split_b": split_by_id.get(row["id_b"], ""),
            "review_decision": "", "review_notes": "",
        })
        near_fulltext.append({
            "id_a": row["id_a"], "record_a": left, "raw_reference_a": raw_refs.get(row["id_a"]),
            "id_b": row["id_b"], "record_b": right, "raw_reference_b": raw_refs.get(row["id_b"]),
            "jaccard_similarity": float(row["jaccard_similarity"]),
            "simhash_distance": int(row["simhash_distance"]),
            "review_decision": None, "review_notes": None,
            "local_only": True,
        })

    short_rows = [
        _warning_row(record, split_by_id, raw_refs, "content_too_short",
                     int(config["quality"]["min_content_words"]))
        for record in sorted(warning_records["content_too_short"], key=lambda item: item["id"])
    ]
    leakage_rows = [
        _warning_row(record, split_by_id, raw_refs, "title_at_content_start_possible_leakage",
                     int(config["quality"]["min_content_words"]))
        for record in sorted(warning_records["title_at_content_start_possible_leakage"],
                             key=lambda item: item["id"])
    ]

    components = _components(near_manual)
    cross_split_rows: list[dict[str, Any]] = []
    for row in near_manual:
        left, right = row["id_a"], row["id_b"]
        component = components[left]
        member_splits = sorted({split_by_id.get(identity, "") for identity in component["members"]})
        split_a, split_b = split_by_id.get(left, ""), split_by_id.get(right, "")
        cross_split_rows.append({
            "component_id": component["component_id"],
            "component_size": len(component["members"]),
            "component_member_ids": "|".join(component["members"]),
            "component_splits": "|".join(member_splits),
            "component_cross_split": len(member_splits) > 1,
            "id_a": left, "split_a": split_a, "id_b": right, "split_b": split_b,
            "pair_cross_split": bool(split_a and split_b and split_a != split_b),
            "jaccard_similarity": row["jaccard_similarity"],
            "simhash_distance": row["simhash_distance"],
            "review_decision": "", "review_notes": "",
        })

    write_csv(output / "near_duplicate_enriched.csv", near_enriched)
    write_jsonl(output / "near_duplicate_fulltext_local.jsonl", near_fulltext)
    write_csv(output / "short_content_review.csv", short_rows)
    write_csv(output / "title_leakage_review.csv", leakage_rows)
    write_csv(output / "cross_split_candidate_report.csv", cross_split_rows)

    annotation_candidates = list(root.rglob("annotation_1_category_mapping.csv"))
    annotation_status: dict[str, Any] = {
        "found": bool(annotation_candidates),
        "applied": False,
        "mapping_file_modified": False,
        "paths": [str(path.resolve()) for path in annotation_candidates],
    }
    if annotation_candidates:
        source_rows = _read_csv(annotation_candidates[0])
        proposal = []
        for row in source_rows:
            item = dict(row)
            item["proposal_status"] = "pending_user_approval"
            item["applied_to_category_mapping_yaml"] = False
            proposal.append(item)
        write_csv(output / "category_mapping_proposal.csv", proposal)
        annotation_status["proposal_rows"] = len(proposal)
    write_json(output / "category_mapping_annotation_status.json", annotation_status)

    short_ids = {row["id"] for row in short_rows}
    leakage_ids = {row["id"] for row in leakage_rows}
    pair_cross_split = sum(bool(row["pair_cross_split"]) for row in cross_split_rows)
    component_ids = {row["component_id"] for row in cross_split_rows}
    cross_components = {
        row["component_id"] for row in cross_split_rows if row["component_cross_split"]
    }
    current_statistics = json.loads((reports / "cleaning_statistics.json").read_text(encoding="utf-8"))
    incremental_statistics = (
        json.loads((reports / "incremental_statistics.json").read_text(encoding="utf-8"))
        if (reports / "incremental_statistics.json").is_file() else {}
    )
    vnexpress_boundary = int(
        incremental_statistics.get("skipped_already_normalized", {}).get("vnexpress", 0)
    )
    pairs_with_appended_vnexpress: list[dict[str, Any]] = []
    if vnexpress_boundary:
        for item in near_fulltext:
            appended_sides = []
            for side in ("a", "b"):
                reference = item.get(f"raw_reference_{side}") or {}
                if ("vnexpress_articles.jsonl" in str(reference.get("raw_file", ""))
                        and int(reference.get("raw_row", 0)) > vnexpress_boundary):
                    appended_sides.append(side)
            if appended_sides:
                pairs_with_appended_vnexpress.append({
                    "id_a": item["id_a"], "id_b": item["id_b"],
                    "appended_sides": appended_sides,
                })
    appended_leakage_ids = [
        row["id"] for row in leakage_rows
        if row["source"] == "vnexpress"
        and int(row.get("raw_row") or 0) > vnexpress_boundary
    ] if vnexpress_boundary else []
    summary = {
        "near_duplicate": {
            "annotation_expected_manual_pairs": 25,
            "actual_manual_pairs": len(near_manual),
            "difference": len(near_manual) - 25,
            "mismatch_explanation": (
                "The repository now contains a post-incremental report regenerated after 20,000 "
                "VnExpress records were appended. The historical 25-row CSV was overwritten, so "
                "an exact pair-by-pair historical diff cannot be reconstructed from current local "
                "artifacts. Current evidence is exported without forcing the count to 25."
            ) if len(near_manual) != 25 else None,
            "vnexpress_previous_normalized_boundary": vnexpress_boundary,
            "current_pairs_involving_appended_vnexpress": pairs_with_appended_vnexpress,
            "connected_components": len(component_ids),
            "pair_cross_split_count": pair_cross_split,
            "component_cross_split_count": len(cross_components),
        },
        "warnings": {
            "annotation_expected_content_too_short": 95,
            "actual_content_too_short": len(short_rows),
            "cleaning_statistics_content_too_short": current_statistics.get(
                "soft_warning_counts", {}).get("content_too_short"),
            "annotation_expected_title_leakage": 35,
            "actual_title_leakage": len(leakage_rows),
            "cleaning_statistics_title_leakage": current_statistics.get(
                "soft_warning_counts", {}).get("title_at_content_start_possible_leakage"),
            "overlap_id_count": len(short_ids & leakage_ids),
            "overlap_ids": sorted(short_ids & leakage_ids),
            "title_leakage_mismatch_explanation": (
                f"The extra current leakage warning is from appended VnExpress record(s): "
                f"{', '.join(appended_leakage_ids)}."
            ) if len(leakage_rows) != 35 else None,
        },
        "evidence": {
            "normalized_records_scanned": sum(1 for path in normalized_paths for _ in iter_records(path)),
            "raw_references_found": len(raw_refs),
            "selected_ids": len(target_ids),
            "missing_raw_references": sorted(target_ids - set(raw_refs)),
            "missing_near_records": sorted(near_ids - set(selected_records)),
        },
        "category_annotation": annotation_status,
        "official_data_modified": False,
    }
    write_json(output / "validation_summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export complete local evidence for manual review")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.yaml"))
    args = parser.parse_args()
    summary = build_manual_review_reports(args.root.resolve(), args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
