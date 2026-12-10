from __future__ import annotations

from typing import Any

CANONICAL_FIELDS = (
    "id", "source", "url", "title", "content", "description", "category",
    "published_at", "crawled_at",
)
TRAINING_FIELDS = ("id", "text", "summary", "source")
SOURCES = {"vnexpress", "dantri", "tuoitre"}
CANONICAL_CATEGORIES = {
    "thoi_su", "the_gioi", "kinh_doanh", "cong_nghe", "giao_duc",
    "suc_khoe", "doi_song", "the_thao", "phap_luat", "du_lich", "khac",
}


def validate_canonical(record: dict[str, Any], strict_keys: bool = True) -> list[str]:
    errors: list[str] = []
    if strict_keys and tuple(record) != CANONICAL_FIELDS:
        errors.append("invalid_schema_fields")
    for field in ("id", "source", "url", "title", "content", "crawled_at"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            errors.append(f"invalid_{field}")
    for field in ("description", "category", "published_at"):
        if record.get(field) is not None and not isinstance(record[field], str):
            errors.append(f"invalid_{field}")
    if record.get("source") not in SOURCES:
        errors.append("invalid_source")
    if record.get("category") not in CANONICAL_CATEGORIES:
        errors.append("invalid_category")
    return sorted(set(errors))


def to_training_record(record: dict[str, Any]) -> dict[str, str]:
    return {"id": record["id"], "text": record["content"],
            "summary": record["title"], "source": record["source"]}

