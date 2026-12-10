from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def category_key(value: str) -> str:
    value = unicodedata.normalize("NFD", value.strip().lower().replace("đ", "d"))
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


class CategoryNormalizer:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = {category_key(k): v for k, v in mapping.items()}
        self.counts: Counter[tuple[str, str]] = Counter()
        self.unknown: Counter[str] = Counter()

    @classmethod
    def from_file(cls, path: str | Path) -> "CategoryNormalizer":
        with Path(path).open("r", encoding="utf-8") as handle:
            data: Any = yaml.safe_load(handle) or {}
        mapping = data.get("mapping", data)
        if not isinstance(mapping, dict):
            raise ValueError("Category mapping must be a mapping")
        return cls({str(k): str(v) for k, v in mapping.items()})

    def normalize(self, value: Any) -> str:
        original = "" if value is None else str(value).strip()
        normalized = self.mapping.get(category_key(original), "khac")
        self.counts[(original, normalized)] += 1
        if original and category_key(original) not in self.mapping:
            self.unknown[original] += 1
        return normalized

    def rows(self) -> list[dict[str, Any]]:
        return [{"original": key[0], "normalized": key[1], "count": count,
                 "requires_review": key[1] == "khac" and bool(key[0])}
                for key, count in sorted(self.counts.items())]

