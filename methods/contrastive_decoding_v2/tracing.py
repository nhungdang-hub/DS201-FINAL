"""Trace the winning lineage and selected alternatives at the same prefix."""

from dataclasses import dataclass, fields
import math

from torch import Tensor

from methods.contrastive_decoding.tracing import StepScores, TokenTrace


@dataclass(frozen=True)
class CandidateTrace:
    token_id: int
    context_logprob: float
    no_context_logprob: float
    context_logit: float
    no_context_logit: float
    fused_logit: float
    fused_logprob: float
    guarded_logprob: float | None
    legally_allowed: bool
    contextually_plausible: bool
    kept: bool


@dataclass(frozen=True)
class GuardedTokenTrace(TokenTrace):
    candidate_count: int
    plausible_before_fallback: int
    fallback_used: bool
    context_top_logit: float
    context_threshold_logit: float | None
    candidates: tuple[CandidateTrace, ...]
    top_context_ids: tuple[int, ...]
    top_fused_ids: tuple[int, ...]


@dataclass(frozen=True)
class GuardedStepScores(StepScores):
    context_logits: Tensor | None = None
    prior_logits: Tensor | None = None
    fused_logits: Tensor | None = None
    fused_logprobs: Tensor | None = None
    legal: Tensor | None = None
    plausible: Tensor | None = None
    allowed: Tensor | None = None
    fallback: Tensor | None = None
    thresholds: Tensor | None = None
    watch: tuple[int, ...] = ()

    def selected(self, step, parents, tokens, totals, top_k):
        basics = super().selected(step, parents, tokens, totals, top_k)
        limit = min(top_k, self.cad.shape[1])
        top_context = self.context.topk(limit, dim=1).indices.tolist()
        top_fused = self.fused_logprobs.topk(limit, dim=1).indices.tolist()
        results = []
        for base in basics:
            parent = base.parent_beam
            ids = tuple(dict.fromkeys((base.token_id, *self.watch, *top_context[parent],
                                        *top_fused[parent], *(i for i, _ in base.top_cad))))
            candidates = []
            for token in ids:
                if not 0 <= token < self.cad.shape[1]:
                    continue
                after = self.cad[parent, token].item()
                candidates.append(CandidateTrace(
                    token, self.context[parent, token].item(), self.no_context[parent, token].item(),
                    self.context_logits[parent, token].item(), self.prior_logits[parent, token].item(),
                    self.fused_logits[parent, token].item(), self.fused_logprobs[parent, token].item(),
                    after if math.isfinite(after) else None, bool(self.legal[token]),
                    bool(self.plausible[parent, token]), bool(self.allowed[parent, token]),
                ))
            results.append(GuardedTokenTrace(
                **{field.name: getattr(base, field.name) for field in fields(TokenTrace)},
                candidate_count=self.allowed[parent].sum().item(),
                plausible_before_fallback=(self.legal & self.plausible[parent]).sum().item(),
                fallback_used=bool(self.fallback[parent]),
                context_top_logit=self.context_logits[parent].max().item(),
                context_threshold_logit=None if self.thresholds is None else self.thresholds[parent].item(),
                candidates=tuple(candidates), top_context_ids=tuple(top_context[parent]),
                top_fused_ids=tuple(top_fused[parent]),
            ))
        return tuple(results)
