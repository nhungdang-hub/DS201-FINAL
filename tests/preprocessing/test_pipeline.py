from __future__ import annotations

import json
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import pytest

from preprocessing.category_mapper import CategoryNormalizer, category_key
from preprocessing.cleaner import clean_content, clean_inline
from preprocessing.config import DEFAULT_CONFIG
from preprocessing.dedup import (enrich_near_duplicate_rows, exact_deduplicate,
                                 near_duplicate_groups, remove_auto_near_duplicates)
from preprocessing.loaders import LoadError, iter_records
from preprocessing.incremental import run_incremental
from preprocessing.merge import normalize_record
from preprocessing.normalize import canonicalize_url, normalize_timestamp
from preprocessing.quality_filter import assess_quality
from preprocessing.schema import CANONICAL_FIELDS, TRAINING_FIELDS, to_training_record, validate_canonical
from preprocessing.splitter import leakage_statistics, split_records


@pytest.fixture
def mapping() -> CategoryNormalizer:
    return CategoryNormalizer({"Thời sự": "thoi_su", "Kinh doanh": "kinh_doanh", "khác": "khac"})


@pytest.fixture
def raw() -> dict:
    return {"id": "vnexpress_1", "source": "vnexpress", "url": "https://vnexpress.net/a-1.html",
            "title": "Đây là một tiêu đề hợp lệ", "content": " ".join(["Nội dung bài báo"] * 110),
            "description": "Sapo", "category": "Thời sự",
            "published_at": "2026-01-01T07:00:00+07:00", "crawled_at": "2026-01-01T01:00:00Z"}


def test_read_valid_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"id":"1"}\n', encoding="utf-8")
    assert list(iter_records(path)) == [(1, {"id": "1"})]


def test_malformed_jsonl_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"id":"1"}\nnot-json\n', encoding="utf-8")
    errors: list[LoadError] = []
    assert len(list(iter_records(path, errors))) == 1
    assert errors[0].row == 2


def test_missing_field_is_invalid(raw: dict, mapping: CategoryNormalizer) -> None:
    raw.pop("title")
    record, warnings = normalize_record(raw, "vnexpress", mapping, {})
    assert "invalid_title" in assess_quality(record, DEFAULT_CONFIG["quality"], warnings).hard_rejections


def test_wrong_type_is_invalid(raw: dict, mapping: CategoryNormalizer) -> None:
    raw["source"] = 7
    record, warnings = normalize_record(raw, "vnexpress", mapping, {})
    assert "invalid_source" in assess_quality(record, DEFAULT_CONFIG["quality"], warnings).hard_rejections


def test_unicode_nfc() -> None:
    assert clean_inline("a\u0301") == "á"


def test_html_entities_and_tags() -> None:
    assert clean_inline("<b>A &amp; B</b>") == "A & B"


def test_script_and_style_removed() -> None:
    text, _ = clean_content("<style>x</style><p>Nội dung</p><script>bad()</script>")
    assert text == "Nội dung"


def test_category_normalization(mapping: CategoryNormalizer) -> None:
    assert mapping.normalize("THOI-SU") == "thoi_su"
    assert category_key("Sức khoẻ") == "suc_khoe"


def test_unknown_category(mapping: CategoryNormalizer) -> None:
    assert mapping.normalize("Ô tô") == "khac"
    assert mapping.unknown["Ô tô"] == 1


def test_timestamp_to_utc() -> None:
    assert normalize_timestamp("2026-01-01T07:00:00+07:00") == ("2026-01-01T00:00:00Z", None)


def test_timestamp_without_timezone() -> None:
    value, issue = normalize_timestamp("2026-01-01T07:00:00")
    assert value is None and issue == "timestamp_without_timezone"


def test_url_canonicalization() -> None:
    url, warnings = canonicalize_url("http://www.vnexpress.net/a?utm_source=x&id=2#z", "vnexpress")
    assert url == "https://www.vnexpress.net/a?id=2" and not warnings


@pytest.mark.parametrize(("field", "reason"), [("content", "invalid_content"), ("title", "invalid_title")])
def test_empty_required_text(raw: dict, mapping: CategoryNormalizer, field: str, reason: str) -> None:
    raw[field] = ""
    record, warnings = normalize_record(raw, "vnexpress", mapping, {})
    assert reason in assess_quality(record, DEFAULT_CONFIG["quality"], warnings).hard_rejections


def test_short_content_is_soft_warning(raw: dict, mapping: CategoryNormalizer) -> None:
    raw["content"] = "Quá ngắn"
    record, warnings = normalize_record(raw, "vnexpress", mapping, {})
    result = assess_quality(record, DEFAULT_CONFIG["quality"], warnings)
    assert result.eligible and "content_too_short" in result.warnings


def test_content_equal_title_is_hard_rejection(raw: dict, mapping: CategoryNormalizer) -> None:
    raw["content"] = raw["title"]
    record, warnings = normalize_record(raw, "vnexpress", mapping, {})
    assert "content_equals_title" in assess_quality(record, DEFAULT_CONFIG["quality"], warnings).hard_rejections


def _record(identity: str, source: str, content: str, url: str | None = None) -> dict:
    return {"id": identity, "source": source, "url": url or f"https://{source}.example/{identity}",
            "title": "Tiêu đề khác biệt hợp lệ", "content": content, "description": None,
            "category": "khac", "published_at": None, "crawled_at": "2026-01-01T00:00:00Z"}


def test_duplicate_url() -> None:
    a, b = _record("a", "vnexpress", "một " * 110, "https://x/a"), _record("b", "dantri", "hai " * 120, "https://x/a")
    kept, report = exact_deduplicate([a, b])
    assert len(kept) == 1 and "url" in report[0]["reasons"]


def test_exact_content_duplicate_cross_source() -> None:
    content = "nội dung duy nhất " * 110
    kept, report = exact_deduplicate([_record("a", "vnexpress", content), _record("b", "tuoitre", content)])
    assert len(kept) == 1 and "content_sha256" in report[0]["reasons"]


def test_near_duplicate_detection() -> None:
    base = " ".join(f"từ{i}" for i in range(150))
    changed = base.replace("từ75", "thayđổi")
    rows, groups = near_duplicate_groups([_record("a", "vnexpress", base), _record("b", "dantri", changed)],
                                         {"shingle_size": 3, "simhash_max_distance": 12,
                                          "near_duplicate_review_similarity": .85,
                                          "near_duplicate_auto_similarity": .99})
    assert rows and rows[0]["decision"] == "manual_review"
    assert groups["a"] == groups["b"]


def test_only_auto_near_duplicate_is_removed() -> None:
    records = [_record("a", "vnexpress", "nội dung " * 100), _record("b", "dantri", "nội dung khác " * 100)]
    rows = [{"id_a": "a", "id_b": "b", "decision": "manual_review", "jaccard_similarity": .9}]
    kept, report = remove_auto_near_duplicates(records, rows)
    assert len(kept) == 2 and report == []
    rows[0]["decision"] = "auto_group"
    kept, report = remove_auto_near_duplicates(records, rows)
    assert len(kept) == 1 and len(report) == 1


def test_near_duplicate_review_rows_include_full_text() -> None:
    records = [_record("a", "vnexpress", "toàn văn a"), _record("b", "dantri", "toàn văn b")]
    rows = [{"id_a": "a", "source_a": "vnexpress", "id_b": "b", "source_b": "dantri"}]
    enriched = enrich_near_duplicate_rows(rows, records)
    assert enriched[0]["content_a"] == "toàn văn a"
    assert enriched[0]["content_b"] == "toàn văn b"
    assert enriched[0]["title_a"] == records[0]["title"]


def test_same_topic_different_content_not_duplicate() -> None:
    left = "giá vàng thị trường " * 80
    right = "đội tuyển bóng đá thi đấu " * 80
    rows, _ = near_duplicate_groups([_record("a", "vnexpress", left), _record("b", "dantri", right)],
                                    DEFAULT_CONFIG["dedup"])
    assert rows == []


def test_groups_do_not_cross_splits() -> None:
    records = [_record(str(i), "vnexpress", f"nội dung {i} " * 100) for i in range(20)]
    groups = {str(i): ("shared" if i < 2 else str(i)) for i in range(20)}
    splits = split_records(records, groups, DEFAULT_CONFIG["split"], 42)
    assert leakage_statistics(splits, groups)["duplicate_groups_across_splits"] == 0


def test_split_reproducible() -> None:
    records = [_record(str(i), "vnexpress", f"nội dung {i} " * 100) for i in range(30)]
    groups = {str(i): str(i) for i in range(30)}
    one = split_records(records, groups, DEFAULT_CONFIG["split"], 42)
    two = split_records(records, groups, DEFAULT_CONFIG["split"], 42)
    assert [[r["id"] for r in one[k]] for k in one] == [[r["id"] for r in two[k]] for k in two]


def test_schema_has_exact_nine_fields(raw: dict, mapping: CategoryNormalizer) -> None:
    record, _ = normalize_record(raw, "vnexpress", mapping, {})
    assert tuple(record) == CANONICAL_FIELDS and validate_canonical(record) == []


def test_training_schema_has_exact_four_fields(raw: dict, mapping: CategoryNormalizer) -> None:
    record, _ = normalize_record(raw, "vnexpress", mapping, {})
    training = to_training_record(record)
    assert tuple(training) == TRAINING_FIELDS and training["text"] == record["content"]


def test_cleaning_does_not_mutate_raw(raw: dict, mapping: CategoryNormalizer) -> None:
    original = deepcopy(raw)
    normalize_record(raw, "vnexpress", mapping, {})
    assert raw == original


def test_incremental_normalizes_only_unseen_ids(tmp_path: Path) -> None:
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    (data / "normalized").mkdir()
    (data / "processed").mkdir()
    (data / "reports").mkdir()

    hosts = {"vnexpress": "vnexpress.net", "dantri": "dantri.com.vn", "tuoitre": "tuoitre.vn"}
    existing = {}
    for source in ("vnexpress", "dantri", "tuoitre"):
        existing[source] = {
            "id": f"{source}_old", "source": source, "url": f"https://{hosts[source]}/{source}-old",
            "title": "Đây là tiêu đề cũ hợp lệ", "content": (f"nội dung riêng {source} " * 110).strip(),
            "description": None, "category": "khac", "published_at": None,
            "crawled_at": "2026-01-01T00:00:00Z",
        }
        (data / "normalized" / f"{source}.jsonl").write_text(
            json.dumps(existing[source], ensure_ascii=False) + "\n", encoding="utf-8")
    old_clean = [existing[source] for source in ("vnexpress", "dantri", "tuoitre")]
    (data / "processed" / "unified_clean.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in old_clean), encoding="utf-8")

    new_record = {
        "id": "vnexpress_new", "source": "vnexpress", "url": "https://vnexpress.net/new",
        "title": "Đây là tiêu đề mới hợp lệ", "content": ("bản tin hoàn toàn mới " * 110).strip(),
        "description": None, "category": "Thời sự",
        "published_at": "2026-01-02T07:00:00+07:00", "crawled_at": "2026-01-02T01:00:00Z",
    }
    raw_paths = {}
    for source in ("vnexpress", "dantri", "tuoitre"):
        rows = [existing[source]] + ([new_record] if source == "vnexpress" else [])
        path = data / "raw" / f"{source}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        raw_paths[source] = str(path)
    args = Namespace(
        **raw_paths, output_dir=str(data), config="configs/preprocessing.yaml",
        category_mapping="configs/category_mapping.yaml", seed=42,
        dry_run=True, profile_only=False, strict=False, incremental=True,
    )
    result = run_incremental(args)
    assert result["incremental"]["new_records_normalized"] == {
        "vnexpress": 1, "dantri": 0, "tuoitre": 0}
    assert result["incremental"]["skipped_already_normalized"] == {
        "vnexpress": 1, "dantri": 1, "tuoitre": 1}

