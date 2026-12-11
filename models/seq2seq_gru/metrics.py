from __future__ import annotations

import re
from typing import Iterable

from rouge_score import rouge_scorer


class UnicodeTokenizer:
    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text.casefold(), flags=re.UNICODE)


def rouge_scores(predictions: Iterable[str], references: Iterable[str]) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                      use_stemmer=False, tokenizer=UnicodeTokenizer())
    totals = {key: 0.0 for key in ("rouge1", "rouge2", "rougeL")}
    pairs = list(zip(predictions, references))
    for prediction, reference in pairs:
        scores = scorer.score(reference, prediction)
        for key in totals: totals[key] += scores[key].fmeasure
    return {key: value / max(len(pairs), 1) for key, value in totals.items()}


def lead_one(text: str) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    match = re.search(r"(?<=[.!?…])\s+", first_line)
    return first_line[:match.start()].strip() if match else first_line
