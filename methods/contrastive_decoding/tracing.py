"""Sparse probability tracing for the returned sequence."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenTrace:
    step: int
    parent_beam: int
    token_id: int
    context_logprob: float
    no_context_logprob: float
    cad_logprob: float
    cumulative_logprob: float
    top_cad: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class StepScores:
    cad: Tensor
    logits: Tensor
    context: Tensor | None = None
    no_context: Tensor | None = None

    def selected(
        self, step: int, parents: Tensor, tokens: Tensor, totals: Tensor, top_k: int
    ) -> tuple[TokenTrace, ...]:
        """Record only the selected candidates, with each parent's top CAD tokens."""
        assert self.context is not None and self.no_context is not None
        probabilities = torch.stack(
            (self.context[parents, tokens], self.no_context[parents, tokens],
             self.cad[parents, tokens], totals), dim=1
        ).tolist()
        values, indices = self.cad.topk(min(top_k, self.cad.shape[1]), dim=1)
        parent_ids = parents.tolist()
        values, indices = values.tolist(), indices.tolist()
        return tuple(
            TokenTrace(step, parent, token, *scores,
                       tuple((i, v) for i, v in zip(indices[parent], values[parent]) if math.isfinite(v)))
            for parent, token, scores in zip(parent_ids, tokens.tolist(), probabilities, strict=True)
        )
