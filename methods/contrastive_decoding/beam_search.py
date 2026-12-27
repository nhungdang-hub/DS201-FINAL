"""Deterministic single-example search for one EOS token."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .tracing import StepScores, TokenTrace


@dataclass(frozen=True)
class SearchResult:
    token_ids: tuple[int, ...]
    cumulative_logprob: float
    sequence_score: float
    stop_reason: str
    steps: int
    trace: tuple[TokenTrace, ...] = ()


def greedy_search(
    score: Callable[[Tensor], StepScores], start: Tensor, eos: int, limit: int, trace_top_k: int | None
) -> SearchResult:
    prefix = start
    total = torch.zeros(1, device=start.device)
    trace = []
    for step in range(1, limit + 1):
        scores = score(prefix)
        token = scores.logits.argmax(dim=-1)
        total = total + scores.cad[0, token]
        prefix = torch.cat((prefix, token[:, None]), dim=1)
        if trace_top_k is not None:
            trace.extend(scores.selected(step, torch.zeros_like(token), token, total, trace_top_k))
        if token.item() == eos:
            break
    ids = tuple(prefix[0].tolist())
    reason = "eos" if ids[-1] == eos else "max_new_tokens"
    return SearchResult(ids, total.item(), total.item(), reason, step, tuple(trace))


def beam_search(
    score: Callable[[Tensor], StepScores],
    start: Tensor,
    eos: int,
    width: int,
    limit: int,
    length_penalty: float,
    early_stopping: bool,
    trace_top_k: int | None,
) -> SearchResult:
    """Use the Transformers 4.57.6 beam policy for plain, deterministic decoding."""
    device = start.device
    inactive = float("-inf")
    running = start.expand(width, 1)
    running_scores = torch.full((width,), inactive, device=device)
    running_scores[0] = 0
    finished = running.new_zeros((width, limit + 1))
    finished_scores = torch.full_like(running_scores, inactive)
    finished_totals = finished_scores.clone()
    finished_lengths = running.new_zeros(width)
    running_history = running.new_zeros((width, 0))
    finished_history = running.new_zeros((width, limit))
    trace_history = []

    for step in range(1, limit + 1):
        scores = score(running)
        vocab = scores.cad.shape[1]
        if vocab < 2:
            raise ValueError("Beam search requires at least two vocabulary entries")
        cumulative = scores.cad + running_scores[:, None]
        totals, flat = cumulative.flatten().topk(2 * width)
        parents, tokens = flat.div(vocab, rounding_mode="floor"), flat.remainder(vocab)
        candidates = torch.cat((running[parents], tokens[:, None]), dim=1)
        stopped = (tokens == eos) | (step == limit)
        eligible = stopped & (torch.arange(2 * width, device=device) < width) & totals.isfinite()
        if trace_top_k is not None:
            trace_history.append(scores.selected(step, parents, tokens, totals, trace_top_k))
            candidate_history = torch.cat(
                (running_history[parents], torch.arange(2 * width, device=device)[:, None]), dim=1
            )

        # EOS enters the finished set only from the top width candidates. At
        # the length cap, eligible continuations finish with their actual token.
        normalized = totals / (step ** length_penalty)
        merged_scores = torch.cat((finished_scores, normalized.masked_fill(~eligible, inactive)))
        finished_scores, order = merged_scores.topk(width)
        candidate_lengths = eligible.to(torch.long) * step
        finished_lengths = torch.cat((finished_lengths, candidate_lengths))[order]
        finished_totals = torch.cat((finished_totals, totals))[order]
        padded = torch.nn.functional.pad(candidates, (0, limit - step))
        finished = torch.cat((finished, padded))[order]
        if trace_top_k is not None:
            padded_history = torch.nn.functional.pad(candidate_history, (0, limit - step))
            finished_history = torch.cat((finished_history, padded_history))[order]

        running_scores, live = totals.masked_fill(stopped, inactive).topk(width)
        running = candidates[live]
        if trace_top_k is not None:
            running_history = candidate_history[live]

        if step == limit:
            break
        if bool(finished_lengths.all()):
            best_open = running_scores[0] / (step ** length_penalty)
            if early_stopping or bool(best_open <= finished_scores[-1]):
                break

    generated_length = finished_lengths[0].item()
    if generated_length == 0:
        raise RuntimeError("Beam search did not find a finalized sequence")
    ids = tuple(finished[0, :generated_length + 1].tolist())
    reason = "eos" if ids[-1] == eos else "max_new_tokens"
    trace = ()
    if trace_top_k is not None:
        trace = tuple(
            entries[index] for entries, index in
            zip(trace_history[:generated_length], finished_history[0, :generated_length].tolist(), strict=True)
        )
    return SearchResult(ids, finished_totals[0].item(), finished_scores[0].item(), reason, step, trace)
