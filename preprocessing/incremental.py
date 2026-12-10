from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .category_mapper import CategoryNormalizer
from .config import load_config
from .dedup import (enrich_near_duplicate_rows, exact_deduplicate,
                    near_duplicate_groups, remove_auto_near_duplicates)
from .loaders import LoadError, iter_records
from .main import _length_summary, _split_stats
from .merge import normalize_record
from .profiling import profile_file
from .quality_filter import assess_quality
from .reports import distribution_rows, file_sha256, write_csv, write_json, write_jsonl
from .schema import CANONICAL_FIELDS, TRAINING_FIELDS, to_training_record
from .splitter import split_records

SOURCES = ("vnexpress", "dantri", "tuoitre")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    errors: list[LoadError] = []
    records = [record for _, record in iter_records(path, errors)]
    if errors:
        raise ValueError(f"Existing pipeline state is malformed: {path} ({len(errors)} errors)")
    return records


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _merge_category_rows(path: Path, new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    if path.is_file():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                counts[(row.get("original", ""), row.get("normalized", "khac"))] += int(row.get("count", 0))
    for row in new_rows:
        counts[(str(row["original"]), str(row["normalized"]))] += int(row["count"])
    return [{"original": original, "normalized": normalized, "count": count,
             "requires_review": normalized == "khac" and bool(original)}
            for (original, normalized), count in sorted(counts.items())]


def run_incremental(args: Any) -> dict[str, Any]:
    inputs = {"vnexpress": Path(args.vnexpress), "dantri": Path(args.dantri), "tuoitre": Path(args.tuoitre)}
    missing_inputs = [f"{source}: {path}" for source, path in inputs.items() if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError("Missing input dataset(s): " + "; ".join(missing_inputs))
    output = Path(args.output_dir)
    state_paths = [output / "normalized" / f"{source}.jsonl" for source in SOURCES]
    state_paths.append(output / "processed" / "unified_clean.jsonl")
    missing_state = [str(path) for path in state_paths if not path.is_file()]
    if missing_state:
        raise FileNotFoundError("Incremental mode requires existing pipeline state: " + "; ".join(missing_state))

    config = load_config(args.config)
    profiles = {source: profile_file(path, source) for source, path in inputs.items()}
    profile_report = {
        "generated_before_cleaning": True, "incremental_run": True, "inputs": profiles,
        "total_valid_records": sum(item["valid_records"] for item in profiles.values()),
        "total_malformed_records": sum(item["malformed_records"] for item in profiles.values()),
    }
    if args.profile_only:
        if not args.dry_run:
            write_json(output / "reports" / "data_profile.json", profile_report)
        return {"mode": "incremental-profile-only", "profile": profile_report}
    if args.strict and profile_report["total_malformed_records"]:
        raise ValueError("Strict mode: malformed input records detected")

    existing_normalized = {source: _load_jsonl(output / "normalized" / f"{source}.jsonl") for source in SOURCES}
    existing_ids = {source: {str(record["id"]) for record in records if record.get("id")}
                    for source, records in existing_normalized.items()}
    previous_clean = _load_jsonl(output / "processed" / "unified_clean.jsonl")
    previous_clean_count = len(previous_clean)
    previous_stats = _load_json(output / "reports" / "cleaning_statistics.json", {})
    rejected_path = output / "reports" / "rejected_records.jsonl"
    previous_rejected = _load_jsonl(rejected_path) if rejected_path.is_file() else []

    categories = CategoryNormalizer.from_file(args.category_mapping)
    new_normalized: dict[str, list[dict[str, Any]]] = defaultdict(list)
    new_accepted: list[dict[str, Any]] = []
    new_rejected: list[dict[str, Any]] = []
    new_warnings_by_id: dict[str, list[str]] = {}
    new_warning_counts: Counter[str] = Counter()
    new_warning_counts_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    raw_counts: Counter[str] = Counter()
    skipped_existing: Counter[str] = Counter()
    new_seen: dict[str, set[str]] = defaultdict(set)
    duplicate_new_raw_ids: Counter[str] = Counter()

    for source in SOURCES:
        load_errors: list[LoadError] = []
        for row_number, raw in iter_records(inputs[source], load_errors):
            raw_counts[source] += 1
            raw_id = raw.get("id")
            identity = str(raw_id).strip() if isinstance(raw_id, str) else ""
            if identity and identity in existing_ids[source]:
                skipped_existing[source] += 1
                continue
            if identity and identity in new_seen[source]:
                duplicate_new_raw_ids[source] += 1
                continue
            if identity:
                new_seen[source].add(identity)
            record, normalization_warnings = normalize_record(raw, source, categories, config["cleaning"])
            new_normalized[source].append(record)
            quality = assess_quality(record, config["quality"], normalization_warnings)
            record_identity = str(record.get("id") or f"{source}:row:{row_number}")
            new_warnings_by_id[record_identity] = quality.warnings
            new_warning_counts.update(quality.warnings)
            new_warning_counts_by_source[source].update(quality.warnings)
            if quality.eligible:
                enriched = dict(record)
                enriched["_warnings"] = quality.warnings
                new_accepted.append(enriched)
            else:
                new_rejected.append({
                    "source_file": source, "row": row_number, "id": record.get("id"),
                    "url": record.get("url"), "reasons": quality.hard_rejections,
                    "warnings": quality.warnings, "incremental": True,
                })
        for error in load_errors:
            new_rejected.append({
                "source_file": source, "row": error.row, "id": None, "url": None,
                "reasons": ["malformed_record"], "warnings": [error.error], "incremental": True,
            })
    if args.strict and new_rejected:
        raise ValueError(f"Strict mode: {len(new_rejected)} new records failed hard validation")

    dedup_input = [dict(record, _warnings=[]) for record in previous_clean] + new_accepted
    dedup_input.sort(key=lambda record: (record["source"], record["id"], record["url"]))
    clean, duplicate_rows = exact_deduplicate(dedup_input)
    exact_duplicate_count = len(duplicate_rows)
    near_rows, groups = near_duplicate_groups(clean, config["dedup"])
    near_rows = enrich_near_duplicate_rows(near_rows, clean)
    clean, near_removed_rows = remove_auto_near_duplicates(clean, near_rows)
    duplicate_rows.extend(near_removed_rows)
    for record in clean:
        record.pop("_warnings", None)
    clean.sort(key=lambda record: (record["source"], record["id"]))
    training = [to_training_record(record) for record in clean]
    splits_full = split_records(clean, groups, config["split"], args.seed)
    split_stats = _split_stats(splits_full, groups)
    if any(split_stats["leakage"].values()):
        raise RuntimeError(f"Split leakage detected: {split_stats['leakage']}")

    all_rejected = previous_rejected + new_rejected
    rejection_reasons = Counter(reason for row in all_rejected for reason in row.get("reasons", []))
    warning_counts = Counter(previous_stats.get("soft_warning_counts", {})) + new_warning_counts
    old_by_source = previous_stats.get("soft_warning_counts_by_source", {})
    warning_by_source = {
        source: Counter(old_by_source.get(source, {})) + new_warning_counts_by_source[source]
        for source in SOURCES
    }
    unknown_count = int(previous_stats.get("unknown_category_records", 0)) + sum(categories.unknown.values())
    cleaning_stats = {
        "mode": "incremental", "raw_valid_records": dict(raw_counts),
        "hard_rejected_records": len(all_rejected), "new_hard_rejected_records": len(new_rejected),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "soft_warning_counts": dict(sorted(warning_counts.items())),
        "soft_warning_counts_by_source": {s: dict(sorted(c.items())) for s, c in warning_by_source.items()},
        "exact_duplicate_records_removed": exact_duplicate_count,
        "near_duplicate_pairs_review": len(near_rows),
        "near_duplicate_auto_groups": sum(row["decision"] == "auto_group" for row in near_rows),
        "near_duplicate_records_removed": len(near_removed_rows),
        "final_clean_records": len(clean),
        "retention_rate": round(len(clean) / max(sum(raw_counts.values()), 1), 8),
        "by_source_before": dict(raw_counts),
        "by_source_after": dict(Counter(record["source"] for record in clean)),
        "unknown_category_records": unknown_count,
        "unknown_category_rate": round(unknown_count / max(sum(raw_counts.values()), 1), 8),
    }
    length_statistics = {"overall": _length_summary(clean), "by_source": {}, "by_category": {}}
    for source in SOURCES:
        length_statistics["by_source"][source] = _length_summary([r for r in clean if r["source"] == source])
    for category in sorted({r["category"] for r in clean}):
        length_statistics["by_category"][category] = _length_summary([r for r in clean if r["category"] == category])

    rng = random.Random(args.seed)
    samples: list[dict[str, Any]] = []
    for source in SOURCES:
        pool = [record for record in clean if record["source"] == source]
        for record in rng.sample(pool, min(len(pool), int(config["review_sample_per_source"]))):
            samples.append({
                "id": record["id"], "source": source, "url": record["url"], "title": record["title"],
                "content_words": len(record["content"].split()), "category": record["category"],
                "content_preview": record["content"][:300],
                "warnings": "|".join(new_warnings_by_id.get(record["id"], [])),
            })
    category_rows = _merge_category_rows(output / "reports" / "category_mapping_report.csv", categories.rows())
    incremental_stats = {
        "previous_clean_records": previous_clean_count,
        "raw_records": dict(raw_counts), "skipped_already_normalized": dict(skipped_existing),
        "new_records_normalized": {source: len(new_normalized[source]) for source in SOURCES},
        "new_training_eligible_before_dedup": len(new_accepted),
        "new_hard_rejected": len(new_rejected),
        "duplicate_new_raw_ids_skipped": dict(duplicate_new_raw_ids),
        "final_clean_records": len(clean), "net_clean_growth": len(clean) - previous_clean_count,
    }

    if not args.dry_run:
        write_json(output / "reports" / "data_profile.json", profile_report)
        for source in SOURCES:
            if new_normalized[source]:
                write_jsonl(
                    output / "normalized" / f"{source}.jsonl",
                    existing_normalized[source] + new_normalized[source], CANONICAL_FIELDS,
                )
        write_jsonl(output / "processed" / "unified_clean.jsonl", clean, CANONICAL_FIELDS)
        write_jsonl(output / "processed" / "training_ready.jsonl", training, TRAINING_FIELDS)
        for name in ("train", "validation", "test"):
            write_jsonl(
                output / "splits" / f"{name}.jsonl",
                [to_training_record(record) for record in splits_full[name]], TRAINING_FIELDS,
            )
        write_jsonl(output / "reports" / "rejected_records.jsonl", all_rejected)
        write_csv(output / "reports" / "duplicate_records.csv", duplicate_rows)
        write_csv(
            output / "reports" / "near_duplicate_review.csv", near_rows,
            ["id_a", "source_a", "url_a", "title_a", "content_a",
             "id_b", "source_b", "url_b", "title_b", "content_b",
             "jaccard_similarity", "simhash_distance", "decision"],
        )
        write_csv(output / "reports" / "category_mapping_report.csv", category_rows)
        write_csv(output / "reports" / "source_distribution.csv", distribution_rows(clean, "source"))
        write_csv(output / "reports" / "category_distribution.csv", distribution_rows(clean, "category"))
        write_csv(output / "reports" / "quality_sample.csv", samples)
        write_json(output / "reports" / "cleaning_statistics.json", cleaning_stats)
        write_json(output / "reports" / "length_statistics.json", length_statistics)
        write_json(output / "reports" / "split_statistics.json", split_stats)
        write_json(output / "reports" / "incremental_statistics.json", incremental_stats)
        config_copy = output / "reports" / "effective_config.yaml"
        config_copy.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=True), encoding="utf-8")
        output_files = sorted(
            path for directory in ("normalized", "processed", "splits", "reports")
            for path in (output / directory).rglob("*")
            if path.is_file() and path.name != "manifest.json"
        )
        manifest = {
            "pipeline_version": __version__, "seed": args.seed, "mode": "incremental",
            "run_time_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "inputs": {
                source: {"path": str(path.resolve()), "sha256": file_sha256(path)}
                for source, path in inputs.items()
            },
            "outputs": {str(path.resolve()): file_sha256(path) for path in output_files},
            "incremental_statistics": incremental_stats,
            "transformations": [
                "profile_all", "detect_unseen_ids", "normalize_new_only", "quality_filter_new_only",
                "global_exact_dedup", "global_near_duplicate_review", "merge", "group_aware_split",
            ],
        }
        write_json(output / "reports" / "manifest.json", manifest)
    return {
        "mode": "incremental-dry-run" if args.dry_run else "incremental",
        "profile": profile_report, "incremental": incremental_stats,
        "cleaning": cleaning_stats, "splits": split_stats,
    }
