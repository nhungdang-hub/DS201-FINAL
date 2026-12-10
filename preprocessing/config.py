from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "quality": {"min_content_words": 100, "min_title_words": 5, "max_title_words": 30},
    "dedup": {
        "near_duplicate_review_similarity": 0.88,
        "near_duplicate_auto_similarity": 0.98,
        "shingle_size": 5,
        "simhash_max_distance": 8,
        "sketch_size": 64,
        "rare_sketch_keys": 8,
        "max_candidate_bucket": 200,
    },
    "split": {"train": 0.8, "validation": 0.1, "test": 0.1},
    "review_sample_per_source": 20,
    "cleaning": {
        "remove_exact_lines": [
            "Xem thêm", "Đọc thêm", "Tin liên quan", "Quảng cáo", "ADVERTISEMENT"
        ]
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return deepcopy(DEFAULT_CONFIG)
    with Path(path).open("r", encoding="utf-8") as handle:
        supplied = yaml.safe_load(handle) or {}
    if not isinstance(supplied, dict):
        raise ValueError("Configuration root must be a mapping")
    return _merge(DEFAULT_CONFIG, supplied)

