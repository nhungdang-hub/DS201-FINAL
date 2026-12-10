from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from .loaders import LoadError, detect_format, iter_records
from .normalize import canonicalize_url, normalize_timestamp


def _stats(values: list[int], unit: str) -> dict[str, Any]:
    if not values:
        return {"unit": unit, "count": 0, "mean": None, "median": None, "quantiles": {}}
    ordered = sorted(values)
    def q(p: float) -> int:
        return ordered[round((len(ordered) - 1) * p)]
    return {"unit": unit, "count": len(values), "mean": round(mean(values), 2),
            "median": median(values), "min": ordered[0], "max": ordered[-1],
            "quantiles": {str(p): q(p) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}}


def profile_file(path: str | Path, source: str) -> dict[str, Any]:
    errors: list[LoadError] = []
    fields: Counter[str] = Counter()
    types: dict[str, Counter[str]] = defaultdict(Counter)
    nulls: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    title_words: list[int] = []
    content_words: list[int] = []
    paragraph_counts: list[int] = []
    ids: Counter[str] = Counter()
    urls: Counter[str] = Counter()
    timestamp_status: Counter[str] = Counter()
    published_months: Counter[str] = Counter()
    total = 0
    for _, record in iter_records(path, errors):
        total += 1
        fields.update(record.keys())
        for key, value in record.items():
            types[key][type(value).__name__] += 1
            if value is None or (isinstance(value, str) and not value.strip()):
                nulls[key] += 1
        title = record.get("title")
        content = record.get("content")
        if isinstance(title, str):
            title_words.append(len(title.split()))
        if isinstance(content, str):
            content_words.append(len(content.split()))
            paragraph_counts.append(len([p for p in content.splitlines() if p.strip()]))
        categories[str(record.get("category"))] += 1
        if record.get("id") is not None:
            ids[str(record["id"])] += 1
        canonical, _ = canonicalize_url(record.get("url"), source)
        if canonical:
            urls[canonical] += 1
        for field in ("published_at", "crawled_at"):
            normalized_time, issue = normalize_timestamp(record.get(field))
            timestamp_status[f"{field}:{issue or 'valid_timezone_aware'}"] += 1
            if field == "published_at" and normalized_time:
                published_months[normalized_time[:7]] += 1
    denominator = total or 1
    all_fields = sorted(fields)
    return {
        "source": source, "path": str(Path(path).resolve()), "format": detect_format(path),
        "file_size_bytes": Path(path).stat().st_size, "valid_records": total,
        "malformed_records": len(errors), "actual_fields": all_fields,
        "field_presence": dict(sorted(fields.items())),
        "data_types": {k: dict(v) for k, v in sorted(types.items())},
        "null_counts": {k: nulls[k] for k in all_fields},
        "null_rates": {k: round(nulls[k] / denominator, 6) for k in all_fields},
        "title_length": _stats(title_words, "whitespace_words"),
        "content_length": _stats(content_words, "whitespace_words"),
        "paragraph_count": _stats(paragraph_counts, "non_empty_lines"),
        "category_distribution": dict(categories.most_common()),
        "timestamp_status": dict(timestamp_status),
        "published_month_distribution_utc": dict(sorted(published_months.items())),
        "duplicate_id_values": sum(1 for count in ids.values() if count > 1),
        "duplicate_id_records": sum(count - 1 for count in ids.values() if count > 1),
        "duplicate_url_values": sum(1 for count in urls.values() if count > 1),
        "duplicate_url_records": sum(count - 1 for count in urls.values() if count > 1),
        "load_errors": [vars(error) for error in errors[:1000]],
    }

