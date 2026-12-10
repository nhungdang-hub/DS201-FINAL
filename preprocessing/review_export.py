from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .dedup import enrich_near_duplicate_rows
from .reports import write_csv

NEAR_REVIEW_FIELDS = [
    "id_a", "source_a", "url_a", "title_a", "content_a",
    "id_b", "source_b", "url_b", "title_b", "content_b",
    "jaccard_similarity", "simhash_distance", "decision",
]


def export_full_text(report_path: str | Path, dataset_path: str | Path) -> dict[str, int]:
    report_path, dataset_path = Path(report_path), Path(dataset_path)
    with report_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    required_ids = {row[key] for row in rows for key in ("id_a", "id_b")}
    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("id") in required_ids:
                records.append(record)
    enriched = enrich_near_duplicate_rows(rows, records)
    write_csv(report_path, enriched, NEAR_REVIEW_FIELDS)
    found_ids = {record["id"] for record in records}
    return {
        "pairs": len(rows),
        "required_ids": len(required_ids),
        "found_ids": len(found_ids),
        "missing_ids": len(required_ids - found_ids),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Attach full article text to near-duplicate review CSV")
    parser.add_argument("--report", dest="report_path", default="data/reports/near_duplicate_review.csv")
    parser.add_argument("--dataset", dest="dataset_path", default="data/processed/unified_clean.jsonl")
    result = export_full_text(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["missing_ids"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
