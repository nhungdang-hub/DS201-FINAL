import json

import pytest

from methods.contrastive_decoding.validation import file_sha256, id_order_sha256, load_pilot


@pytest.fixture
def pilot_inputs(tmp_path):
    rows = [dict(id=i, text=f"Article {i}", summary=f"Headline {i}", source="source")
            for i in ("a", "b")]
    files = (tmp_path / "baseline.jsonl", tmp_path / "group.jsonl")
    for file in files:
        file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "pilot_ids.json").write_text('["b","a"]', encoding="utf-8")
    baseline = tmp_path / "baseline_pilot.jsonl"
    baseline.write_text("".join(json.dumps({
        "id": r["id"], "source": r["source"], "reference": r["summary"], "prediction": "prediction",
    }) + "\n" for r in rows), encoding="utf-8")
    return {
        "id": "dataset", "split": "validation", "baseline_revision": "rev1", "group_revision": "rev2",
        "pilot_rows": 2, "validation_rows": 2,
        "pilot_id_order_sha256": id_order_sha256(["b", "a"]),
        "validation_order_sha256": id_order_sha256(["a", "b"]),
        "validation_file_sha256": file_sha256(files[0]),
        "baseline_pilot_sha256": file_sha256(baseline),
    }, files


def test_validation_audit_preserves_exact_pilot_order(pilot_inputs, tmp_path):
    config, files = pilot_inputs
    rows, baseline, audit = load_pilot(config, tmp_path, files)
    assert [r["id"] for r in rows] == ["b", "a"]
    assert baseline["b"]["reference"] == rows[0]["summary"]
    assert audit["pilot_field_mismatch_counts"] == {"id": 0, "summary": 0, "text": 0, "source": 0}


@pytest.mark.parametrize("field", ["text", "summary", "source"])
def test_validation_audit_rejects_changed_field(pilot_inputs, tmp_path, field):
    config, files = pilot_inputs
    rows = list(map(json.loads, files[1].read_text(encoding="utf-8").splitlines()))
    rows[0][field] = "different"
    files[1].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=f"'{field}': \\['a'\\]"):
        load_pilot(config, tmp_path, files)


def test_validation_audit_rejects_changed_pilot_order(pilot_inputs, tmp_path):
    config, files = pilot_inputs
    (tmp_path / "pilot_ids.json").write_text('["a","b"]', encoding="utf-8")
    with pytest.raises(ValueError, match="Pilot ID/order"):
        load_pilot(config, tmp_path, files)


def test_validation_audit_rejects_test_split(pilot_inputs, tmp_path):
    config, files = pilot_inputs
    with pytest.raises(ValueError, match="only validation"):
        load_pilot({**config, "split": "test"}, tmp_path, files)
