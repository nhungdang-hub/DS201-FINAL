from preprocessing.apply_review import _derive_actions
from preprocessing.review_decisions import _pipe


def test_pipe_parser_is_stable() -> None:
    assert _pipe("a | b|c ") == ["a", "b", "c"]
    assert _pipe("") == []


def test_review_actions_fail_closed() -> None:
    decisions = [
        {"record_type": "near_component", "approval_status": "USER_APPROVED",
         "remove_ids": ["drop_near"], "action": "REMOVE_DUPLICATES"},
        {"record_type": "short_content", "approval_status": "USER_APPROVED",
         "id": "drop_short", "action": "REMOVE"},
        {"record_type": "title_leakage", "approval_status": "USER_APPROVED",
         "id": "fix", "action": "FIX"},
        {"record_type": "short_content", "approval_status": "UNRESOLVED_NOT_APPLIED",
         "id": "review", "action": "REVIEW"},
    ]
    actions = _derive_actions(decisions)
    assert actions["effective_drop"] == {"drop_near", "drop_short"}
    assert actions["fix_ids"] == {"fix"}
    assert [row["id"] for row in actions["unresolved"]] == ["review"]
