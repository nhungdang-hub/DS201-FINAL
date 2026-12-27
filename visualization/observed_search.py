"""I46H copies of I39 and I42B search with read-only observer calls.
Unmodified production search remains the oracle; observer is not used for ranking.
"""
from collections.abc import Callable
import torch
from torch import Tensor
from methods.contrastive_decoding.tracing import StepScores
from methods.contrastive_decoding.beam_search import SearchResult

def observed_beam_search(
    score: Callable[[Tensor], StepScores],
    start: Tensor,
    eos: int,
    width: int,
    limit: int,
    length_penalty: float,
    early_stopping: bool,
    trace_top_k: int | None,
    observer,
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
        previous = running
        previous_totals = running_scores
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

        observer(step, previous, previous_totals, scores, parents, tokens, totals, eligible,
                 running, running_scores, [(finished[j, :int(finished_lengths[j])+1].tolist(), finished_totals[j].item(), finished_scores[j].item()) for j in range(width) if finished_lengths[j].item()])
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


def observed_sparse_beam_search(
    score: Callable[[Tensor], StepScores], start: Tensor, eos: int, width: int,
    limit: int, length_penalty: float, early_stopping: bool, trace_top_k: int | None, observer,
) -> SearchResult:
    """Extend the I39 ranking policy to fewer than width finite expansions."""
    running = start
    totals = torch.zeros(1, device=start.device)
    paths = [()]
    finished = []

    for step in range(1, limit + 1):
        previous = running
        previous_totals = totals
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
        eligible = stopped & (torch.arange(len(stopped), device=start.device) < width)
        observer(step, previous, previous_totals, scores, parents, tokens, values, eligible,
                 candidates[live], values[live], [(list(x[2]), x[1], x[0]) for x in finished])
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
