"""Beam search for a potentially sparse candidate lattice."""

from collections.abc import Callable

import torch
from torch import Tensor

from methods.contrastive_decoding.beam_search import SearchResult
from methods.contrastive_decoding.tracing import StepScores


def sparse_beam_search(
    score: Callable[[Tensor], StepScores], start: Tensor, eos: int, width: int,
    limit: int, length_penalty: float, early_stopping: bool, trace_top_k: int | None,
) -> SearchResult:
    """Extend the I39 ranking policy to fewer than width finite expansions."""
    running = start
    totals = torch.zeros(1, device=start.device)
    paths = [()]
    finished = []

    for step in range(1, limit + 1):
        scores = score(running)
        vocab = scores.cad.shape[1]
        cumulative = (scores.cad + totals[:, None]).flatten()
        values, flat = cumulative.topk(min(2 * width, cumulative.numel()))
        finite = values.isfinite()
        values, flat = values[finite], flat[finite]
        parents, tokens = flat.div(vocab, rounding_mode="floor"), flat.remainder(vocab)
        candidates = torch.cat((running[parents], tokens[:, None]), dim=1)
        stopped = (tokens == eos) | (step == limit)
        if trace_top_k is not None:
            entries = scores.selected(step, parents, tokens, values, trace_top_k)
            candidate_paths = [paths[parent] + (entry,)
                               for parent, entry in zip(parents.tolist(), entries, strict=True)]

        for i in stopped[:width].nonzero().flatten().tolist():
            total = values[i].item()
            # Match the FP32 length normalization in the original search.
            sequence_score = (values[i] / (step ** length_penalty)).item()
            finished.append((sequence_score, total, tuple(candidates[i].tolist()),
                             candidate_paths[i] if trace_top_k is not None else ()))
        finished.sort(key=lambda candidate: candidate[0], reverse=True)
        del finished[width:]

        live = (~stopped).nonzero().flatten()[:width]
        if live.numel() == 0:
            break
        running, totals = candidates[live], values[live]
        if trace_top_k is not None:
            paths = [candidate_paths[i] for i in live.tolist()]
        if len(finished) == width and (early_stopping or
                                      (totals[0] / (step ** length_penalty)).item() <= finished[-1][0]):
            break

    if not finished:
        raise RuntimeError("No finite finished hypothesis after guarded beam search")
    sequence_score, total, ids, trace = finished[0]
    reason = "eos" if ids[-1] == eos else "max_new_tokens"
    return SearchResult(ids, total, sequence_score, reason, step, trace)
