"""Load and audit the shared headline dataset without modifying its splits."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import unicodedata

DATASET_ID = "hnhung/DS201"
REVISION = "f893f4ada30aae3c915e07a8330ed96ab06e0848"
SIZES = {"train": 24000, "validation": 3000, "test": 3000}
FIELDS = ("id", "text", "summary", "source")
SOURCES = {"dantri", "tuoitre", "vnexpress"}


def load_data(dataset_id=DATASET_ID, revision=REVISION):
    """Load a pinned dataset revision; no shuffling, filtering or resplitting."""
    from datasets import load_dataset

    return load_dataset(dataset_id, revision=revision)


def normalize(text):
    """Normalize only for audit comparisons, not for model inputs."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def valid(value):
    return isinstance(value, str) and bool(value.strip())


def length_stats(lengths):
    """Whitespace-unit counts with linear-interpolated percentiles."""
    if not lengths:
        return None
    values = sorted(lengths)

    def percentile(p):
        pos = (len(values) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(values) - 1)
        return round(values[lo] + (pos - lo) * (values[hi] - values[lo]), 2)

    return {"min": values[0], "mean": round(sum(values) / len(values), 2),
            "median": percentile(.5), "p90": percentile(.9),
            "p95": percentile(.95), "p99": percentile(.99), "max": values[-1]}


def audit(dataset, expected_sizes=None):
    """Check exact split/schema, values, duplicates, and first-line title matches."""
    expected_sizes = SIZES if expected_sizes is None else expected_sizes
    errors, warnings, splits = [], [], {}
    ids, hashes = {}, {}
    if set(dataset) != set(expected_sizes):
        errors.append("unexpected split names")

    for name, rows in dataset.items():
        invalid = Counter({field: 0 for field in FIELDS})
        id_counts, hash_counts, sources = Counter(), Counter(), Counter()
        schema_errors = title_matches = 0
        lengths = {"text": [], "summary": []}
        for row in rows:
            schema_errors += set(row) != set(FIELDS)
            for field in FIELDS:
                invalid[field] += not valid(row.get(field))
            if valid(row.get("id")):
                id_counts[row["id"]] += 1
            if valid(row.get("source")):
                sources[row["source"]] += 1
            for field in lengths:
                if valid(row.get(field)):
                    lengths[field].append(len(row[field].split()))
            if valid(row.get("text")):
                text = row["text"]
                hash_counts[sha256(normalize(text).encode("utf-8")).hexdigest()] += 1
                if valid(row.get("summary")):
                    first = next((line for line in text.splitlines() if line.strip()), "")
                    title_matches += normalize(first) == normalize(row["summary"])

        ids[name], hashes[name] = set(id_counts), set(hash_counts)
        declared = getattr(rows, "features", None)
        declared_ok = (declared is None or
                       (set(declared) == set(FIELDS) and
                        all(getattr(declared[f], "dtype", None) == "string" for f in FIELDS)))
        result = {
            "rows": len(rows), "schema_errors": schema_errors,
            "declared_schema_ok": declared_ok if declared is not None else None,
            "invalid_values": dict(invalid), "source_counts": dict(sorted(sources.items())),
            "unexpected_sources": sorted(set(sources) - SOURCES),
            "duplicate_ids": sum(n - 1 for n in id_counts.values()),
            "duplicate_articles": sum(n - 1 for n in hash_counts.values()),
            "first_line_title_matches": title_matches,
            "whitespace_lengths": {field: length_stats(v) for field, v in lengths.items()},
        }
        splits[name] = result
        if len(rows) != expected_sizes.get(name):
            errors.append(f"{name}: unexpected row count")
        for key in ("schema_errors", "duplicate_ids", "duplicate_articles", "unexpected_sources"):
            if result[key]:
                errors.append(f"{name}: {key}")
        if not declared_ok or any(invalid.values()):
            errors.append(f"{name}: invalid schema or values")
        if title_matches:
            warnings.append(f"{name}: {title_matches} first-line title matches; review needed")

    overlaps = {}
    for a, b in combinations(dataset, 2):
        key = f"{a}:{b}"
        overlaps[key] = {"ids": len(ids[a] & ids[b]), "articles": len(hashes[a] & hashes[b])}
        if any(overlaps[key].values()):
            errors.append(f"{key}: cross-split overlap")
    return {"status": "FAIL" if errors else "REVIEW" if warnings else "PASS",
            "splits": splits, "overlaps": overlaps, "errors": errors, "warnings": warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("validation.json"))
    args = parser.parse_args()
    report = {"dataset": DATASET_ID, "revision": REVISION, **audit(load_data())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
