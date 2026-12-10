from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .schema import validate_canonical


@dataclass
class QualityResult:
    hard_rejections: list[str]
    warnings: list[str]

    @property
    def eligible(self) -> bool:
        return not self.hard_rejections


def _comparable(value: str | None) -> str:
    return re.sub(r"\W+", " ", (value or "").casefold()).strip()


def assess_quality(record: dict[str, Any], config: dict[str, Any], extra_warnings: list[str] | None = None) -> QualityResult:
    hard = validate_canonical(record)
    warnings = list(extra_warnings or [])
    title = record.get("title") or ""
    content = record.get("content") or ""
    description = record.get("description") or ""
    title_words, content_words = len(title.split()), len(content.split())
    if content_words < int(config["min_content_words"]):
        warnings.append("content_too_short")
    if title_words < int(config["min_title_words"]):
        warnings.append("title_too_short")
    if title_words > int(config["max_title_words"]):
        warnings.append("title_too_long")
    content_cmp, title_cmp, desc_cmp = _comparable(content), _comparable(title), _comparable(description)
    if content_cmp and content_cmp == title_cmp:
        hard.append("content_equals_title")
    if content_cmp and desc_cmp and content_cmp == desc_cmp:
        warnings.append("content_equals_description")
    first_line = content.split("\n", 1)[0] if content else ""
    if _comparable(first_line) == title_cmp and title_cmp:
        warnings.append("title_at_content_start_possible_leakage")
    if content.count("<") + content.count(">") > max(10, len(content) // 20):
        warnings.append("html_markup_residue")
    return QualityResult(sorted(set(hard)), sorted(set(warnings)))

