from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

from bs4 import BeautifulSoup

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _base(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = CONTROL_RE.sub("", html.unescape(value)).replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", value)


def clean_inline(value: Any) -> str | None:
    value = _base(value)
    if value is None:
        return None
    text = BeautifulSoup(value, "html.parser").get_text(" ") if "<" in value and ">" in value else value
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def clean_content(value: Any, remove_exact_lines: list[str] | None = None) -> tuple[str | None, list[str]]:
    warnings: list[str] = []
    value = _base(value)
    if value is None:
        return None, warnings
    if "<" in value and ">" in value:
        soup = BeautifulSoup(value, "html.parser")
        for element in soup(["script", "style", "noscript"]):
            element.decompose()
        value = soup.get_text("\n")
    blocked = {line.casefold() for line in (remove_exact_lines or [])}
    paragraphs: list[str] = []
    for raw in value.split("\n"):
        line = re.sub(r"[\t\f\v ]+", " ", raw).strip()
        if not line or line.casefold() in blocked:
            continue
        if paragraphs and line == paragraphs[-1]:
            warnings.append("removed_adjacent_duplicate_paragraph")
            continue
        paragraphs.append(line)
    text = "\n".join(paragraphs).strip()
    return text or None, sorted(set(warnings))

