from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .utils import file_sha256


TARGETS = {"train": 24_000, "validation": 3_000, "test": 3_000}
FIELDS = ("id", "text", "summary", "source")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            row = json.loads(line)
            if tuple(row) != FIELDS:
                raise ValueError(f"Unexpected schema at {path}:{number}: {tuple(row)}")
            if any(not isinstance(row[field], str) or not row[field].strip() for field in FIELDS):
                raise ValueError(f"Missing/empty field at {path}:{number}")
            rows.append(row)
    return rows


def _source_quotas(rows: list[dict[str, Any]], target: int) -> dict[str, int]:
    """Allocate an exact target using proportional largest remainders."""
    counts = Counter(row["source"] for row in rows)
    if target > len(rows):
        raise ValueError(f"Target {target} exceeds available records {len(rows)}")
    exact = {source: target * count / len(rows) for source, count in counts.items()}
    quotas = {source: int(value) for source, value in exact.items()}
    remaining = target - sum(quotas.values())
    order = sorted(counts, key=lambda source: (-(exact[source] - quotas[source]), source))
    for source in order[:remaining]:
        quotas[source] += 1
    return quotas


def _rank(identity: str, split: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}\0{split}\0{identity}".encode("utf-8")).hexdigest()


def _sample(rows: list[dict[str, Any]], target: int, split: str, seed: int) -> tuple[list[dict], dict]:
    quotas = _source_quotas(rows, target)
    by_source: dict[str, list[dict]] = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    selected_ids = set()
    for source, quota in quotas.items():
        ranked = sorted(by_source[source], key=lambda row: (_rank(row["id"], split, seed), row["id"]))
        selected_ids.update(row["id"] for row in ranked[:quota])
    selected = [row for row in rows if row["id"] in selected_ids]
    if len(selected) != target:
        raise AssertionError(f"Expected {target} rows for {split}, got {len(selected)}")
    return selected, {"target": target, "source_quotas": quotas,
                      "source_counts": dict(Counter(row["source"] for row in selected))}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def create_scaled_dataset(input_dir: Path, output_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Create a deterministic 30k derivative without changing the release files."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "name": "v1.2-30k",
        "parent_split_dir": input_dir.as_posix(),
        "selection": "within_existing_splits_stratified_by_source",
        "seed": seed,
        "requested_total": sum(TARGETS.values()),
        "ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "schema": list(FIELDS),
        "splits": {},
    }
    all_ids: set[str] = set()
    content_hashes: set[str] = set()
    for split, target in TARGETS.items():
        source_path = input_dir / f"{split}.jsonl"
        rows = _read_jsonl(source_path)
        selected, stats = _sample(rows, target, split, seed)
        overlap = all_ids.intersection(row["id"] for row in selected)
        if overlap:
            raise ValueError(f"Cross-split IDs detected in {split}: {sorted(overlap)[:5]}")
        all_ids.update(row["id"] for row in selected)
        duplicates = []
        for row in selected:
            digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if digest in content_hashes:
                duplicates.append(row["id"])
            content_hashes.add(digest)
        if duplicates:
            raise ValueError(f"Exact duplicate content across selected splits: {duplicates[:5]}")
        destination = split_dir / f"{split}.jsonl"
        _write_jsonl(destination, selected)
        manifest["splits"][split] = {
            **stats,
            "parent_records": len(rows),
            "parent_sha256": file_sha256(source_path),
            "sha256": file_sha256(destination),
        }
    manifest["actual_total"] = len(all_ids)
    manifest["integrity"] = {
        "unique_ids": len(all_ids),
        "cross_split_ids": 0,
        "exact_duplicate_content_across_splits": 0,
        "parent_files_modified": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Create deterministic 30k TV1 dataset splits")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = create_scaled_dataset(args.input_dir, args.output_dir, args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
