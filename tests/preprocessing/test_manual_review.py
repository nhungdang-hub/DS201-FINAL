from preprocessing.manual_review import _components


def test_near_components_are_transitive() -> None:
    rows = [
        {"id_a": "a", "id_b": "b"},
        {"id_a": "b", "id_b": "c"},
        {"id_a": "x", "id_b": "y"},
    ]
    result = _components(rows)
    assert result["a"]["component_id"] == result["c"]["component_id"]
    assert result["a"]["component_id"] != result["x"]["component_id"]
    assert result["a"]["members"] == ["a", "b", "c"]
