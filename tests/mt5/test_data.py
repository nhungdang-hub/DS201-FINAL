"""Offline tests: synthetic rows, no Hub downloads."""
from models.mt5.data import audit, length_stats, normalize


def row(identity, text, summary="Tiêu đề", source="dantri"):
    return dict(id=identity, text=text, summary=summary, source=source)


def test_clean_data():
    result = audit({"train": [row("a", "Nội dung A")],
                    "test": [row("b", "Nội dung B")]}, {"train": 1, "test": 1})
    assert result["status"] == "PASS"
    assert result["overlaps"]["train:test"] == {"ids": 0, "articles": 0}


def test_normalized_duplicate():
    assert normalize("Ha\u0300  Nội\n") == "Hà Nội"
    result = audit({"train": [row("a", "Ha\u0300  Nội")],
                    "test": [row("b", "Hà Nội")]}, {"train": 1, "test": 1})
    assert result["status"] == "FAIL"
    assert result["overlaps"]["train:test"]["articles"] == 1


def test_duplicate_ids_and_articles():
    result = audit({"train": [row("a", "Nội dung"), row("a", "Nội dung")]}, {"train": 2})
    assert result["status"] == "FAIL"
    assert result["splits"]["train"]["duplicate_ids"] == 1
    assert result["splits"]["train"]["duplicate_articles"] == 1


def test_cross_split_id():
    result = audit({"train": [row("a", "Nội dung A")],
                    "test": [row("a", "Nội dung B")]}, {"train": 1, "test": 1})
    assert result["status"] == "FAIL"
    assert result["overlaps"]["train:test"]["ids"] == 1


def test_invalid_values_schema_and_source():
    bad = row("a", " ", None, "unknown")
    del bad["id"]
    result = audit({"train": [bad]}, {"train": 1})
    info = result["splits"]["train"]
    assert result["status"] == "FAIL"
    assert info["schema_errors"] == 1
    assert info["invalid_values"] == {"id": 1, "text": 1, "summary": 1, "source": 0}
    assert info["unexpected_sources"] == ["unknown"]


def test_title_match_is_review_not_deletion():
    result = audit({"train": [row("a", "\nTiêu  đề\nNội dung")]}, {"train": 1})
    assert result["status"] == "REVIEW"
    assert result["splits"]["train"]["first_line_title_matches"] == 1
    assert result["splits"]["train"]["rows"] == 1


def test_wrong_split_and_count():
    result = audit({"train": []}, {"train": 1, "test": 1})
    assert result["status"] == "FAIL"
    assert "unexpected split names" in result["errors"]


def test_length_stats():
    assert length_stats([]) is None
    assert length_stats([1, 2, 3, 4]) == {
        "min": 1, "mean": 2.5, "median": 2.5, "p90": 3.7,
        "p95": 3.85, "p99": 3.97, "max": 4}
