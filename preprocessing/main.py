from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import yaml

from . import __version__
from .category_mapper import CategoryNormalizer
from .config import load_config
from .dedup import (enrich_near_duplicate_rows, exact_deduplicate,
                    near_duplicate_groups, remove_auto_near_duplicates)
from .loaders import LoadError, iter_records
from .merge import normalize_record
from .profiling import profile_file
from .quality_filter import assess_quality
from .reports import distribution_rows, file_sha256, write_csv, write_json, write_jsonl
from .schema import CANONICAL_FIELDS, TRAINING_FIELDS, to_training_record
from .splitter import leakage_statistics, split_records

LOG = logging.getLogger("preprocessing")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a clean Vietnamese news headline dataset")
    parser.add_argument("--vnexpress", required=True)
    parser.add_argument("--dantri", required=True)
    parser.add_argument("--tuoitre", required=True)
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--config", default="configs/preprocessing.yaml")
    parser.add_argument("--category-mapping", default="configs/category_mapping.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--incremental", action="store_true",
                        help="Normalize only IDs not present in data/normalized, then refresh downstream outputs")
    return parser


def _split_stats(splits: dict[str, list[dict[str, Any]]], groups: dict[str, str]) -> dict[str, Any]:
    total = sum(map(len, splits.values())) or 1
    data: dict[str, Any] = {"total": total, "splits": {}}
    for name, records in splits.items():
        data["splits"][name] = {
            "count": len(records), "ratio": round(len(records) / total, 8),
            "source": dict(Counter(r["source"] for r in records)),
            "category": dict(Counter(r["category"] for r in records)),
        }
    data["leakage"] = leakage_statistics(splits, groups)
    return data


def _length_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def summarize(values: list[int]) -> dict[str, Any]:
        ordered = sorted(values)
        if not ordered:
            return {"count": 0, "mean": None, "median": None, "quantiles": {}}
        quantiles = {str(p): ordered[round((len(ordered) - 1) * p)] for p in (.05, .25, .5, .75, .95)}
        return {"count": len(ordered), "mean": round(mean(ordered), 2), "median": median(ordered),
                "min": ordered[0], "max": ordered[-1], "quantiles": quantiles}
    return {
        "units": {"title": "whitespace_words", "content": "whitespace_words", "paragraphs": "non_empty_lines"},
        "title": summarize([len(record["title"].split()) for record in records]),
        "content": summarize([len(record["content"].split()) for record in records]),
        "paragraphs": summarize([len([line for line in record["content"].splitlines() if line.strip()]) for record in records]),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "incremental", False):
        from .incremental import run_incremental
        return run_incremental(args)
    inputs = {"vnexpress": Path(args.vnexpress), "dantri": Path(args.dantri), "tuoitre": Path(args.tuoitre)}
    missing = [f"{source}: {path}" for source, path in inputs.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input dataset(s): " + "; ".join(missing))
    config = load_config(args.config)
    output = Path(args.output_dir)
    profiles = {source: profile_file(path, source) for source, path in inputs.items()}
    profile_report = {
        "generated_before_cleaning": True,
        "inputs": profiles,
        "total_valid_records": sum(item["valid_records"] for item in profiles.values()),
        "total_malformed_records": sum(item["malformed_records"] for item in profiles.values()),
    }
    if not args.dry_run:
        write_json(output / "reports" / "data_profile.json", profile_report)
    if args.profile_only:
        return {"mode": "profile-only", "profile": profile_report}
    if args.strict and profile_report["total_malformed_records"]:
        raise ValueError("Strict mode: malformed input records detected")

    categories = CategoryNormalizer.from_file(args.category_mapping)
    normalized_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    warnings_by_id: dict[str, list[str]] = {}
    warning_counts: Counter[str] = Counter()
    warning_counts_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    raw_counts: Counter[str] = Counter()
    for source in ("vnexpress", "dantri", "tuoitre"):
        load_errors: list[LoadError] = []
        for row_number, raw in iter_records(inputs[source], load_errors):
            raw_counts[source] += 1
            record, normalization_warnings = normalize_record(raw, source, categories, config["cleaning"])
            normalized_by_source[source].append(record)
            quality = assess_quality(record, config["quality"], normalization_warnings)
            identity = record.get("id") or f"{source}:row:{row_number}"
            warnings_by_id[str(identity)] = quality.warnings
            warning_counts.update(quality.warnings)
            warning_counts_by_source[source].update(quality.warnings)
            if quality.eligible:
                enriched = dict(record)
                enriched["_warnings"] = quality.warnings
                accepted.append(enriched)
            else:
                rejected.append({"source_file": source, "row": row_number, "id": record.get("id"),
                                 "url": record.get("url"), "reasons": quality.hard_rejections,
                                 "warnings": quality.warnings})
        for error in load_errors:
            rejected.append({"source_file": source, "row": error.row, "id": None, "url": None,
                             "reasons": ["malformed_record"], "warnings": [error.error]})
    if args.strict and rejected:
        raise ValueError(f"Strict mode: {len(rejected)} records failed hard validation")

    dedup_input = sorted(accepted, key=lambda record: (record["source"], record["id"], record["url"]))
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
    split_training = {name: [to_training_record(record) for record in records]
                      for name, records in splits_full.items()}
    split_stats = _split_stats(splits_full, groups)
    if any(split_stats["leakage"].values()):
        raise RuntimeError(f"Split leakage detected: {split_stats['leakage']}")
    if len({record["id"] for record in clean}) != len(clean):
        raise RuntimeError("Final clean dataset contains duplicate IDs")

    rejection_reasons = Counter(reason for row in rejected for reason in row["reasons"])
    cleaning_stats = {
        "raw_valid_records": dict(raw_counts),
        "hard_rejected_records": len(rejected),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "soft_warning_counts": dict(sorted(warning_counts.items())),
        "soft_warning_counts_by_source": {source: dict(sorted(counts.items()))
                                             for source, counts in sorted(warning_counts_by_source.items())},
        "exact_duplicate_records_removed": exact_duplicate_count,
        "near_duplicate_pairs_review": len(near_rows),
        "near_duplicate_auto_groups": sum(row["decision"] == "auto_group" for row in near_rows),
        "near_duplicate_records_removed": len(near_removed_rows),
        "final_clean_records": len(clean),
        "retention_rate": round(len(clean) / max(sum(raw_counts.values()), 1), 8),
        "by_source_before": dict(raw_counts),
        "by_source_after": dict(Counter(record["source"] for record in clean)),
        "unknown_category_records": sum(categories.unknown.values()),
        "unknown_category_rate": round(sum(categories.unknown.values()) / max(sum(raw_counts.values()), 1), 8),
    }
    length_statistics = {"overall": _length_summary(clean), "by_source": {}, "by_category": {}}
    for source in sorted(inputs):
        length_statistics["by_source"][source] = _length_summary([r for r in clean if r["source"] == source])
    for category in sorted({r["category"] for r in clean}):
        length_statistics["by_category"][category] = _length_summary([r for r in clean if r["category"] == category])
    rng = random.Random(args.seed)
    samples: list[dict[str, Any]] = []
    for source in sorted(inputs):
        pool = [record for record in clean if record["source"] == source]
        chosen = rng.sample(pool, min(len(pool), int(config["review_sample_per_source"])))
        for record in chosen:
            samples.append({"id": record["id"], "source": source, "url": record["url"],
                            "title": record["title"], "content_words": len(record["content"].split()),
                            "category": record["category"], "content_preview": record["content"][:300],
                            "warnings": "|".join(warnings_by_id.get(record["id"], []))})

    if not args.dry_run:
        for source, records in normalized_by_source.items():
            write_jsonl(output / "normalized" / f"{source}.jsonl", records, CANONICAL_FIELDS)
        write_jsonl(output / "processed" / "unified_clean.jsonl", clean, CANONICAL_FIELDS)
        write_jsonl(output / "processed" / "training_ready.jsonl", training, TRAINING_FIELDS)
        for name in ("train", "validation", "test"):
            write_jsonl(output / "splits" / f"{name}.jsonl", split_training[name], TRAINING_FIELDS)
        write_jsonl(output / "reports" / "rejected_records.jsonl", rejected)
        write_csv(output / "reports" / "duplicate_records.csv", duplicate_rows)
        write_csv(output / "reports" / "near_duplicate_review.csv", near_rows,
                  ["id_a", "source_a", "url_a", "title_a", "content_a",
                   "id_b", "source_b", "url_b", "title_b", "content_b",
                   "jaccard_similarity", "simhash_distance", "decision"])
        write_csv(output / "reports" / "category_mapping_report.csv", categories.rows())
        write_csv(output / "reports" / "source_distribution.csv", distribution_rows(clean, "source"))
        write_csv(output / "reports" / "category_distribution.csv", distribution_rows(clean, "category"))
        write_csv(output / "reports" / "quality_sample.csv", samples)
        write_json(output / "reports" / "cleaning_statistics.json", cleaning_stats)
        write_json(output / "reports" / "length_statistics.json", length_statistics)
        write_json(output / "reports" / "split_statistics.json", split_stats)
        config_copy = output / "reports" / "effective_config.yaml"
        config_copy.parent.mkdir(parents=True, exist_ok=True)
        config_copy.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=True), encoding="utf-8")
        output_files = sorted(path for directory in ("normalized", "processed", "splits", "reports")
                              for path in (output / directory).rglob("*")
                              if path.is_file() and path.name != "manifest.json")
        manifest = {
            "pipeline_version": __version__, "seed": args.seed,
            "run_time_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "inputs": {source: {"path": str(path.resolve()), "sha256": file_sha256(path)} for source, path in inputs.items()},
            "outputs": {str(path.resolve()): file_sha256(path) for path in output_files},
            "transformations": ["profile", "normalize", "clean", "quality_filter", "exact_dedup",
                                "near_duplicate_review", "merge", "group_aware_split"],
        }
        write_json(output / "reports" / "manifest.json", manifest)
    return {"mode": "dry-run" if args.dry_run else "full", "profile": profile_report,
            "cleaning": cleaning_stats, "splits": split_stats}


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        result = run(_parser().parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
