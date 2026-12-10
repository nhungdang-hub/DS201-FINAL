from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_KEYS = {"fbclid", "gclid", "utm_campaign", "utm_content", "utm_medium",
                 "utm_source", "utm_term"}
SOURCE_HOSTS = {
    "vnexpress": ("vnexpress.net",),
    "dantri": ("dantri.com.vn",),
    "tuoitre": ("tuoitre.vn",),
}


def normalize_source(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    key = re.sub(r"[^a-z]", "", value.strip().lower())
    return {"vnexpress": "vnexpress", "dantri": "dantri", "tuoitre": "tuoitre"}.get(key)


def canonicalize_url(value: Any, source: str | None = None) -> tuple[str | None, list[str]]:
    warnings: list[str] = []
    if not isinstance(value, str) or not value.strip():
        return None, ["invalid_url"]
    try:
        parts = urlsplit(value.strip())
        host = (parts.hostname or "").lower().rstrip(".")
        if parts.scheme.lower() not in {"http", "https"} or not host:
            return None, ["invalid_url"]
        if source and source in SOURCE_HOSTS and not any(host == h or host.endswith("." + h) for h in SOURCE_HOSTS[source]):
            warnings.append("url_source_hostname_mismatch")
        query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                           if k.lower() not in TRACKING_KEYS])
        path = re.sub(r"/{2,}", "/", parts.path) or "/"
        netloc = host
        if parts.port and parts.port not in {80, 443}:
            netloc += f":{parts.port}"
        return urlunsplit(("https", netloc, path.rstrip("/") or "/", query, "")), warnings
    except (ValueError, UnicodeError):
        return None, ["invalid_url"]


def normalize_timestamp(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, "missing_timestamp"
    raw = value.strip()
    try:
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    except ValueError:
        return None, "invalid_timestamp"
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None, "timestamp_without_timezone"
    utc = parsed.astimezone(timezone.utc)
    rendered = utc.isoformat(timespec="microseconds").replace("+00:00", "Z")
    return rendered.replace(".000000Z", "Z"), None

