"""Model-independent context-aware decoding for one article at a time."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import math
from typing import Protocol

import torch
from torch import Tensor

from .beam_search import SearchResult, beam_search, greedy_search
from .tracing import StepScores


class CADAdapter(Protocol):
    """A single model and vocabulary shared by both encoder branches."""

    device: torch.device
    decoder_start_token_id: int
    eos_token_id: int

    def prepare(self, article: str | None) -> Callable[[Tensor], Tensor]:
        """Encode once and return a raw next-logit scorer for full decoder prefixes.

        None means use a valid encoder input with the task prefix alone.
        The scorer receives LongTensor [beam, prefix_length] on device and
        returns floating Tensor [beam, vocabulary] on the same device.
        """
        ...


@dataclass(frozen=True)
class CADConfig:
    alpha: float = 0.0
    beam_size: int = 3
    max_new_tokens: int = 64
    length_penalty: float = 1.0
    early_stopping: bool = True
    trace_top_k: int | None = None
    suppressed_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if type(self.beam_size) is not int or self.beam_size < 1:
            raise ValueError("beam_size must be a positive integer")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not math.isfinite(self.length_penalty):
            raise ValueError("length_penalty must be finite")
        if type(self.early_stopping) is not bool:
            raise ValueError("early_stopping must be a boolean")
        if self.trace_top_k is not None and (type(self.trace_top_k) is not int or self.trace_top_k < 0):
            raise ValueError("trace_top_k must be None or a non-negative integer")
        if any(type(token) is not int or token < 0 for token in self.suppressed_token_ids):
            raise ValueError("Suppressed IDs must be non-negative integers")


def combine_logits(context: Tensor, no_context: Tensor, alpha: float) -> Tensor:
    """Combine aligned raw logits in FP32, preserving exact context logits at alpha zero."""
    if context.shape != no_context.shape or context.device != no_context.device:
        raise ValueError("CAD branches must have matching shapes and devices")
    if not context.is_floating_point() or not no_context.is_floating_point():
        raise ValueError("CAD branches must emit floating-point raw logits")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative")
    context, no_context = context.float(), no_context.float()
    if alpha == 0:
        return context
    return (1 + alpha) * context - alpha * no_context


@torch.inference_mode()
def decode(adapter: CADAdapter, article: str, config: CADConfig) -> SearchResult:
    """Decode a single article with the custom greedy or beam path at every alpha."""
    if not isinstance(article, str):
        raise TypeError("article must be a string")
    start = torch.tensor([[adapter.decoder_start_token_id]], dtype=torch.long, device=adapter.device)
    contextual = adapter.prepare(article)
    prior = adapter.prepare(None)

    def score(prefixes: Tensor) -> StepScores:
        context, no_context = contextual(prefixes), prior(prefixes)
        if context.ndim != 2 or context.shape[0] != prefixes.shape[0] or context.device != prefixes.device:
            raise ValueError("Expected [beam, vocabulary] logits on the prefix device")
        if not 0 <= adapter.eos_token_id < context.shape[1]:
            raise ValueError("EOS token is outside the adapter vocabulary")
        combined = combine_logits(context, no_context, config.alpha)
        allowed = None
        if config.suppressed_token_ids:
            if (max(config.suppressed_token_ids) >= context.shape[1]
                    or adapter.eos_token_id in config.suppressed_token_ids):
                raise ValueError("Suppressed IDs must be in the vocabulary and exclude EOS")
            allowed = torch.ones(context.shape[1], dtype=torch.bool, device=context.device)
            allowed[list(config.suppressed_token_ids)] = False
            combined = combined.masked_fill(~allowed, -torch.inf)
        normalized = _normalize(combined, allowed)
        if config.trace_top_k is None:
            return StepScores(normalized, combined)
        context_logprobs = _normalize(context.float(), allowed)
        prior_logprobs = _normalize(no_context.float(), allowed)
        return StepScores(normalized, combined, context_logprobs, prior_logprobs)

    if config.beam_size == 1:
        return greedy_search(score, start, adapter.eos_token_id, config.max_new_tokens, config.trace_top_k)
    return beam_search(
        score, start, adapter.eos_token_id, config.beam_size, config.max_new_tokens,
        config.length_penalty, config.early_stopping, config.trace_top_k,
    )


def _normalize(logits: Tensor, allowed: Tensor | None) -> Tensor:
    if allowed is None:
        logprobs = logits.log_softmax(dim=-1)
        valid = torch.isfinite(logprobs).all()
    else:
        logprobs = logits.masked_fill(~allowed, -torch.inf).log_softmax(dim=-1)
        valid = (torch.isfinite(logprobs) == allowed).all()
    if not bool(valid):
        raise FloatingPointError("Non-finite CAD log-probabilities on eligible tokens")
    return logprobs


def generate_cad(
    model, tokenizer, article: str, alpha: float = 0.0, beam_size: int = 3,
    max_input_tokens: int = 768, max_new_tokens: int = 64, *, task_prefix: str = "",
    length_penalty: float = 1.0, early_stopping: bool = True, trace_top_k: int | None = None,
) -> tuple[str, dict]:
    """Convenience entry point for HF T5 and mT5 checkpoints."""
    from .mt5_adapter import T5CADAdapter

    adapter = T5CADAdapter(model, tokenizer, max_input_tokens, task_prefix)
    config = CADConfig(alpha, beam_size, max_new_tokens, length_penalty, early_stopping, trace_top_k)
    result = decode(adapter, article, config)
    prediction = tokenizer.decode(list(result.token_ids[1:]), skip_special_tokens=True)
    return prediction, {**asdict(config), **asdict(result), "max_input_tokens": max_input_tokens,
                        "task_prefix": task_prefix, "decoder_cache": False}
