"""Source integration checks, independent of checkpoints and dataset."""
from pathlib import Path

import pytest
from evaluation.metrics import score_rows
from methods.input_selection.input_selector import METHODS, TokenBudget, select_input

ROOT = Path(__file__).resolve().parents[2]


def test_selector_copies_match():
    a = ROOT / "methods/input_selection/input_selector.py"
    b = ROOT / "visualization/input_selector.py"
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("method", list(METHODS))
def test_selection_budget_and_determinism(method):
    budget = TokenBudget(lambda s: len(s.split()) + 1, lambda s: s.split(), lambda v: " ".join(v))
    article = " ".join(["Hà Nội tổ chức sự kiện lớn.", "Đại diện cho biết chi tiết mới.", "Người dân tham gia ngày hội."] * 10)
    selected, info = select_input(article, budget, 25, method)
    assert selected
    if method == "IS0":
        assert selected == article
    else:
        assert budget.count(selected) <= 25
    assert (selected, info) == select_input(article, budget, 25, method)
    assert select_input("Tin ngắn.", budget, 25, method)[0] == "Tin ngắn."


def test_group_evaluator_identity():
    rows = [{"id": "synthetic", "prediction": "Hà Nội", "reference": "Hà Nội"}]
    assert score_rows(rows)["synthetic"]["rougeL"] == 1.0
