from __future__ import annotations

from typing import Any

from .category_mapper import CategoryNormalizer
from .cleaner import clean_content, clean_inline
from .normalize import canonicalize_url, normalize_source, normalize_timestamp
from .schema import CANONICAL_FIELDS


def normalize_record(raw: dict[str, Any], expected_source: str,
                     categories: CategoryNormalizer, cleaning_config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    source = normalize_source(raw.get("source"))
    if source and source != expected_source:
        warnings.append("source_file_mismatch")
    url, url_warnings = canonicalize_url(raw.get("url"), source)
    warnings.extend(url_warnings)
    published_at, published_issue = normalize_timestamp(raw.get("published_at"))
    crawled_at, crawled_issue = normalize_timestamp(raw.get("crawled_at"))
    if published_issue and raw.get("published_at") not in (None, ""):
        warnings.append("invalid_published_at:" + published_issue)
    if crawled_issue:
        warnings.append("invalid_crawled_at:" + crawled_issue)
    content, content_warnings = clean_content(
        raw.get("content"), cleaning_config.get("remove_exact_lines", []))
    warnings.extend(content_warnings)
    record = {
        "id": clean_inline(raw.get("id")),
        "source": source,
        "url": url,
        "title": clean_inline(raw.get("title")),
        "content": content,
        "description": clean_inline(raw.get("description")),
        "category": categories.normalize(raw.get("category")),
        "published_at": published_at,
        "crawled_at": crawled_at,
    }
    return {field: record[field] for field in CANONICAL_FIELDS}, sorted(set(warnings))

