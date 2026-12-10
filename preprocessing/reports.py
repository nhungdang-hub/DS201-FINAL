from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    temporary = _atomic_path(path)
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], fields: tuple[str, ...] | None = None) -> None:
    path = Path(path)
    temporary = _atomic_path(path)
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            item = {field: row.get(field) for field in fields} if fields else row
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    temporary = _atomic_path(path)
    names = fieldnames or sorted({key for row in rows for key in row})
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def distribution_rows(records: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    counts = Counter(str(record.get(field)) for record in records)
    total = len(records) or 1
    return [{field: value, "count": count, "ratio": round(count / total, 8)}
            for value, count in sorted(counts.items())]

