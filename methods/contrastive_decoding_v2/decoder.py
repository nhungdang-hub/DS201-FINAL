"""Guarded CAD. The default configuration uses the unchanged I39 decoder."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor

from methods.contrastive_decoding.beam_search import beam_search, greedy_search, SearchResult
from methods.contrastive_decoding.cad_decoder import (
    CADAdapter, CADConfig as VanillaConfig, combine_logits, decode as decode_v1,
)
from methods.contrastive_decoding.mt5_adapter import T5CADAdapter
from methods.contrastive_decoding.tracing import StepScores

from .beam import sparse_beam_search
from .tracing import GuardedStepScores
from .vocabulary import LegalVocabulary


@dataclass(frozen=True)
class CADConfig(VanillaConfig):
    legal_mask: bool = False
    plausibility_beta: float | None = None
    suppress_unk: bool = True
    guard_trace_details: bool = False
    trace_watch_ids: tuple[int, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        for key in ("legal_mask", "suppress_unk", "guard_trace_details"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        beta = self.plausibility_beta
        if beta is not None and (type(beta) not in (int, float) or not math.isfinite(beta) or not 0 < beta <= 1):
            raise ValueError("plausibility_beta must be None or a number in (0, 1]")
        if any(type(i) is not int or i < 0 for i in self.trace_watch_ids):
            raise ValueError("trace_watch_ids must contain nonnegative integers")
        if (self.guard_trace_details or self.trace_watch_ids) and self.trace_top_k is None:
            raise ValueError("Enable trace_top_k for guard diagnostics")


def t5_vocabulary(adapter: T5CADAdapter) -> LegalVocabulary:
    return LegalVocabulary.from_tokenizer(
        adapter.tokenizer, adapter.model.config.vocab_size, adapter.eos_token_id
    )


def valid_tokens(context: Tensor, legal: Tensor, beta: float | None):
    """Apply the contextual threshold, keeping the best legal contextual token if empty."""
    thresholds = None
    plausible = torch.ones_like(context, dtype=torch.bool)
    if beta is not None:
        peak = context.amax(dim=-1, keepdim=True)
        log_beta = math.log(beta)
        thresholds = (peak + log_beta).squeeze(1)
        plausible = (context - peak) >= log_beta
    allowed = plausible & legal
    empty = ~allowed.any(dim=-1)
    if beta is not None:
        best_legal = context.masked_fill(~legal, -torch.inf).argmax(dim=-1, keepdim=True)
        allowed.scatter_(1, best_legal, allowed.gather(1, best_legal) | empty[:, None])
    return allowed, plausible, empty, thresholds


def make_scorer(adapter: CADAdapter, article: str, config: CADConfig,
                vocabulary: LegalVocabulary | None = None):
    if not isinstance(article, str):
        raise TypeError("article must be a string")
    intrinsic = None
    if config.legal_mask:
        if vocabulary is None:
            if not isinstance(adapter, T5CADAdapter):
                raise ValueError("Non-T5 adapters must provide LegalVocabulary for legal masking")
            vocabulary = t5_vocabulary(adapter)
        if vocabulary.eos_id != adapter.eos_token_id:
            raise ValueError("Vocabulary EOS differs from adapter EOS")
        intrinsic = vocabulary.mask(adapter.device, suppress_unk=config.suppress_unk)
    context_scorer, prior_scorer = adapter.prepare(article), adapter.prepare(None)
    legal = None

    def score(prefixes: Tensor) -> StepScores:
        nonlocal legal
        context, prior = context_scorer(prefixes), prior_scorer(prefixes)
        if context.ndim != 2 or context.shape[0] != prefixes.shape[0] or context.device != prefixes.device:
            raise ValueError("Expected [beam, vocabulary] logits on the prefix device")
        fused = combine_logits(context, prior, config.alpha)
        context, prior = context.float(), prior.float()
        if not bool((context.isfinite() & prior.isfinite() & fused.isfinite()).all()):
            raise FloatingPointError("Non-finite raw or fused logits")
        size = context.shape[1]
        if legal is None:
            if not 0 <= adapter.eos_token_id < size:
                raise ValueError("EOS is outside the adapter vocabulary")
            if intrinsic is not None and intrinsic.numel() != size:
                raise ValueError("Tokenizer mask size differs from the projected vocabulary")
            ids = config.suppressed_token_ids
            if ids and (max(ids) >= size or adapter.eos_token_id in ids):
                raise ValueError("Suppressed IDs must be in range and exclude EOS")
            legal = (intrinsic.clone() if intrinsic is not None else
                     torch.ones(size, dtype=torch.bool, device=prefixes.device))
            if ids:
                legal[list(ids)] = False
        if legal.numel() != size:
            raise ValueError("Adapter changed its vocabulary size during inference")

        allowed, plausible, fallback, thresholds = valid_tokens(context, legal, config.plausibility_beta)
        filtered = fused.masked_fill(~allowed, -torch.inf)
        normalized = filtered.log_softmax(dim=-1)
        if not bool((normalized.isfinite() == allowed).all()):
            raise FloatingPointError("Invalid normalization on the candidate set")
        if config.trace_top_k is None:
            return StepScores(normalized, filtered)
        return GuardedStepScores(
            cad=normalized, logits=filtered,
            context=context.log_softmax(dim=-1), no_context=prior.log_softmax(dim=-1),
            context_logits=context, prior_logits=prior,
            fused_logits=fused, fused_logprobs=fused.log_softmax(dim=-1),
            legal=legal, plausible=plausible, allowed=allowed, fallback=fallback,
            thresholds=thresholds, watch=config.trace_watch_ids,
        )

    return score


@torch.inference_mode()
def decode(adapter: CADAdapter, article: str, config: VanillaConfig,
           *, vocabulary: LegalVocabulary | None = None) -> SearchResult:
    """Reuse I39 for vanilla decoding and run the sparse search for guarded beam."""
    if not isinstance(config, CADConfig):
        return decode_v1(adapter, article, config)
    guarded = config.legal_mask or config.plausibility_beta is not None
    if not guarded and not (config.guard_trace_details or config.trace_watch_ids):
        return decode_v1(adapter, article, config)
    score = make_scorer(adapter, article, config, vocabulary)
    start = torch.tensor([[adapter.decoder_start_token_id]], dtype=torch.long, device=adapter.device)
    if config.beam_size == 1:
        return greedy_search(score, start, adapter.eos_token_id, config.max_new_tokens, config.trace_top_k)
    search = sparse_beam_search if guarded else beam_search
    return search(score, start, adapter.eos_token_id, config.beam_size, config.max_new_tokens,
                  config.length_penalty, config.early_stopping, config.trace_top_k)


def generate_cad(
    model, tokenizer, article: str, alpha: float = 0.0, beam_size: int = 3,
    max_input_tokens: int = 768, max_new_tokens: int = 64, *, task_prefix: str = "",
    length_penalty: float = 1.0, early_stopping: bool = True, trace_top_k: int | None = None,
    legal_mask: bool = False, plausibility_beta: float | None = None,
    suppress_unk: bool = True, vocabulary: LegalVocabulary | None = None,
) -> tuple[str, dict]:
    """T5 and mT5 convenience API with the same original positional arguments."""
    adapter = T5CADAdapter(model, tokenizer, max_input_tokens, task_prefix)
    config = CADConfig(alpha, beam_size, max_new_tokens, length_penalty, early_stopping, trace_top_k,
                       legal_mask=legal_mask, plausibility_beta=plausibility_beta, suppress_unk=suppress_unk)
    result = decode(adapter, article, config, vocabulary=vocabulary)
    text = tokenizer.decode(list(result.token_ids[1:]), skip_special_tokens=True)
    base_fields = VanillaConfig.__dataclass_fields__
    settings = {key: value for key, value in asdict(config).items() if key in base_fields}
    if legal_mask or plausibility_beta is not None:
        settings.update(legal_mask=legal_mask, plausibility_beta=plausibility_beta, suppress_unk=suppress_unk)
    return text, {**settings, **asdict(result), "max_input_tokens": max_input_tokens,
                  "task_prefix": task_prefix, "decoder_cache": False}
