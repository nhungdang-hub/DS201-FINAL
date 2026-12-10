from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LoadError:
    path: str
    row: int
    error: str
    preview: str


def detect_format(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    raise ValueError(f"Unsupported input format: {suffix}")


def iter_records(path: str | Path, errors: list[LoadError] | None = None) -> Iterator[tuple[int, dict[str, Any]]]:
    path = Path(path)
    fmt = detect_format(path)
    if fmt == "jsonl":
        with path.open("r", encoding="utf-8-sig") as handle:
            for row, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise TypeError("record is not a JSON object")
                    yield row, item
                except (json.JSONDecodeError, TypeError) as exc:
                    if errors is not None:
                        errors.append(LoadError(str(path), row, str(exc), line[:200].strip()))
    elif fmt == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row, item in enumerate(csv.DictReader(handle), 2):
                yield row, dict(item)
    else:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        items = data if isinstance(data, list) else data.get("records") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("JSON input must be an array or contain a records array")
        for row, item in enumerate(items, 1):
            if isinstance(item, dict):
                yield row, item
            elif errors is not None:
                errors.append(LoadError(str(path), row, "record is not a JSON object", repr(item)[:200]))

