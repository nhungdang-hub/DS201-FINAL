import json
from dataclasses import asdict

import pytest
import torch

from methods.contrastive_decoding import CADConfig as V1Config, decode as v1
from methods.contrastive_decoding_v2 import CADConfig, LegalVocabulary, decode
from methods.contrastive_decoding_v2.decoder import make_scorer, valid_tokens


class Tokenizer:
    pad_token_id = 0
    unk_token_id = 2

    def get_vocab(self):
        return {"<pad>": 0, "</s>": 1, "<unk>": 2, "A": 3, "B": 4,
                "▁<extra_id_4>": 5, "<extra_id_88>": 7}


class Adapter:
    device = torch.device("cpu")
    eos_token_id = 1
    decoder_start_token_id = 0

    def __init__(self, context, prior=None):
        self.fns = {True: context, False: prior or context}
        self.prefixes = {True: [], False: []}

    def prepare(self, article):
        contextual = article is not None
        def score(prefixes):
            self.prefixes[contextual].append(prefixes.tolist())
            return torch.tensor([self.fns[contextual](tuple(row)) for row in prefixes.tolist()])
        return score


@pytest.fixture(scope="module", autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("alpha", [0.0, .25, 2.0])
@pytest.mark.parametrize("width", [1, 3])
def test_guard_off_identical_to_v1_with_trace_and_old_config(alpha, width):
    adapter = Adapter(lambda p: [-7., 3., 0., 2.] if len(p) < 3 else [-5., 7., -7., -8.],
                      lambda _p: [-2., .3, -.6, -2.2])
    old = V1Config(alpha, width, 6, 1.0, True, 2, (2,))
    new = CADConfig(alpha, width, 6, 1.0, True, 2, (2,))
    expected = v1(adapter, "article", old)
    assert decode(adapter, "article", old) == decode(adapter, "article", new) == expected


def test_tokenizer_vocab_holes_sentinel_pad_eos_and_unknown():
    vocab = LegalVocabulary.from_tokenizer(Tokenizer(), 9, 1)
    assert vocab.sentinel_ids == (5, 7)
    assert vocab.unsupported_ids == (6, 8)
    assert vocab.mask(torch.device("cpu"), suppress_unk=True).nonzero().flatten().tolist() == [1, 3, 4]
    assert vocab.mask(torch.device("cpu"), suppress_unk=False)[2]
    same = Tokenizer()
    same.pad_token_id = same.unk_token_id = 1
    assert LegalVocabulary.from_tokenizer(same, 9, 1).mask(torch.device("cpu"), suppress_unk=True)[1]


def test_per_beam_plausibility_and_sparse_fallback():
    context = torch.tensor([[8., 7., 6.], [8., 4., 5.], [2., 5., 9.]])
    mask, plausible, fallback, _ = valid_tokens(context, torch.tensor([False, True, True]), .1)
    assert mask.tolist() == [[False, True, True], [False, False, True], [False, False, True]]
    assert plausible.tolist() == [[True, True, True], [True, False, False], [False, False, True]]
    assert fallback.tolist() == [False, True, False]


def test_positive_alpha_over_amplification_and_step_trace():
    adapter = Adapter(
        lambda p: [-8., -5., -5., 4., 3., -4., -4., -4.] if len(p) == 1 else
        [-8., 10., -6., -5., -6., -7., -5., -4.],
        lambda p: [-4., -4., -5., 3., 4., -40., -4., -4.] if len(p) == 1 else
        [-8., 10., -6., -5., -6., -7., -5., -4.],
    )
    vanilla = decode(adapter, "article", CADConfig(1., 1, 2))
    assert vanilla.token_ids == (0, 5, 1)
    beta_only = decode(adapter, "article", CADConfig(1., 1, 2, plausibility_beta=.1))
    assert beta_only.token_ids == (0, 3, 1)
    vocab = LegalVocabulary.from_tokenizer(Tokenizer(), 8, 1)
    settings = CADConfig(1., 1, 2, trace_top_k=3, legal_mask=True, plausibility_beta=.1,
                         trace_watch_ids=(5, 6))
    result = decode(adapter, "article", settings, vocabulary=vocab)
    assert result.token_ids == (0, 3, 1)
    entry = result.trace[0]
    sentinel = next(c for c in entry.candidates if c.token_id == 5)
    assert entry.top_fused_ids[0] == 5
    assert entry.top_context_ids[:2] == (3, 4)
    assert sentinel.context_logprob < -7. and sentinel.no_context_logprob < -40
    assert sentinel.context_logit == -4. and sentinel.no_context_logit == -40.
    assert sentinel.fused_logit == 2 * sentinel.context_logit - sentinel.no_context_logit
    assert sentinel.fused_logprob > -.1
    assert not sentinel.kept and sentinel.guarded_logprob is None
    assert entry.candidate_count == 2
    assert sum(torch.exp(torch.tensor(value)).item() for _, value in entry.top_cad) == pytest.approx(1)
    assert result.cumulative_logprob == pytest.approx(sum(x.cad_logprob for x in result.trace))
    json.dumps(asdict(result), allow_nan=False)


def test_legal_only_rejects_pad_unknown_sentinel_and_unsupported_during_search():
    adapter = Adapter(lambda _: [14., 0., 13., 4., 3., 22., 19., 17.])
    vocab = LegalVocabulary.from_tokenizer(Tokenizer(), 8, 1)
    result = decode(adapter, "article", CADConfig(.5, 3, 3, legal_mask=True), vocabulary=vocab)
    assert set(result.token_ids[1:]) <= {1, 3, 4}
    assert len(result.token_ids) == 4


@pytest.mark.parametrize("width", [1, 3, 10])
def test_singleton_eos_stops_immediately_without_invalid_beam_entries(width):
    adapter = Adapter(lambda _: [2., 11., 0., -9.])
    result = decode(adapter, "article", CADConfig(.5, width, 64, trace_top_k=4, plausibility_beta=1))
    assert result.token_ids == (0, 1)
    assert result.steps == 1 and result.stop_reason == "eos"
    assert result.sequence_score == 0 and result.trace[0].cad_logprob == 0
    assert len(adapter.prefixes[True]) == 1
    assert len(result.trace[0].top_cad) == 1


def test_empty_intersection_keeps_one_legal_token_and_marks_fallback():
    adapter = Adapter(lambda p: [100., 1., 3., 4., 5., 80., 79., 78.])
    vocab = LegalVocabulary.from_tokenizer(Tokenizer(), 8, 1)
    cfg = CADConfig(1., 3, 2, trace_top_k=3, legal_mask=True, plausibility_beta=.1)
    result = decode(adapter, "article", cfg, vocabulary=vocab)
    assert result.token_ids == (0, 4, 4)
    assert result.stop_reason == "max_new_tokens"
    assert all(t.fallback_used and t.candidate_count == 1 and t.plausible_before_fallback == 0 for t in result.trace)
    assert result.sequence_score == 0


def test_guarded_positive_alpha_sync_reorders_beams_and_retains_history():
    def logits(prefix):
        if len(prefix) == 1:
            return [-15., -12., 3., 2.9, -11.]
        if prefix == (0, 2):
            return [0., -12., 0., 0., 0.]
        if prefix == (0, 3):
            return [-12., -12., -12., -12., 8.]
        return [-12., 8., -12., -12., -12.]

    adapter = Adapter(logits, lambda _: [0.] * 5)
    config = CADConfig(.25, 2, 3, trace_top_k=1, plausibility_beta=.1)
    result = decode(adapter, "article", config)
    assert result.token_ids == (0, 3, 4, 1)
    assert tuple(t.parent_beam for t in result.trace) == (0, 1, 0)
    assert adapter.prefixes[True] == adapter.prefixes[False]
    assert adapter.prefixes[True][2][0] == [0, 3, 4]
    assert result == decode(adapter, "article", config)


def test_finish_without_eos_only_at_cap():
    adapter = Adapter(lambda _: [-3000., -900., 1000., 999.])
    result = decode(adapter, "article", CADConfig(2., 3, 3, trace_top_k=3, plausibility_beta=.1))
    assert result.token_ids == (0, 2, 2, 2)
    assert result.stop_reason == "max_new_tokens"
    assert result.sequence_score == pytest.approx(result.cumulative_logprob / 3)
    for entry in result.trace:
        assert all(torch.isfinite(torch.tensor(x)) for _, x in entry.top_cad)


@pytest.mark.parametrize("beta", [0, 1.1, float("nan"), float("inf"), True])
def test_invalid_beta_fails(beta):
    with pytest.raises(ValueError, match="plausibility_beta"):
        CADConfig(plausibility_beta=beta)


def test_no_mix_of_raw_inf_with_masking():
    broken = Adapter(lambda _: [0., 1., 2.], lambda _: [0., 1., -torch.inf])
    with pytest.raises(FloatingPointError):
        decode(broken, "article", CADConfig(1., 3, 3, plausibility_beta=.1))


def test_reject_explicit_eos_suppression_when_guarded():
    adapter = Adapter(lambda _: [0., 1., 2.])
    cfg = CADConfig(0., 3, 3, plausibility_beta=.1, suppressed_token_ids=(1,))
    with pytest.raises(ValueError, match="exclude EOS"):
        make_scorer(adapter, "article", cfg)(torch.tensor([[0]]))


def test_alpha_zero_guard_off_diagnostic_uses_identical_tokens():
    adapter = Adapter(lambda _: [-2., 3., 1., -3.])
    plain = decode(adapter, "article", CADConfig(0., 3, 3))
    diagnostic = decode(adapter, "article", CADConfig(
        0., 3, 3, trace_top_k=2, guard_trace_details=True, trace_watch_ids=(3,)
    ))
    assert diagnostic.token_ids == plain.token_ids
    assert diagnostic.sequence_score == plain.sequence_score
    assert diagnostic.trace[0].candidate_count == 4


@pytest.mark.parametrize("architecture", ["mt5", "t5"])
def test_actual_hf_tiny_model_adapter_and_convenience_api(architecture):
    from transformers import MT5Config, MT5ForConditionalGeneration, T5Config, T5ForConditionalGeneration
    from methods.contrastive_decoding import generate_cad as generate_v1
    from methods.contrastive_decoding_v2 import T5CADAdapter, generate_cad, t5_vocabulary

    class LocalTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            ids = [3, 4, 1] if text else [1]
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}

        def decode(self, ids, **kwargs):
            return " ".join(str(i) for i in ids if i not in {0, 1})

    config_type, model_type = ((MT5Config, MT5ForConditionalGeneration) if architecture == "mt5"
                               else (T5Config, T5ForConditionalGeneration))
    torch.manual_seed(42)
    model = model_type(config_type(
        vocab_size=9, d_model=12, d_kv=4, d_ff=20, num_heads=3, num_layers=1, num_decoder_layers=1,
        eos_token_id=1, pad_token_id=0, decoder_start_token_id=0, dropout_rate=0,
    )).eval()
    tokenizer = LocalTokenizer()
    assert generate_v1(model, tokenizer, "article", .5, 3, 768, 4, trace_top_k=2) == generate_cad(
        model, tokenizer, "article", .5, 3, 768, 4, trace_top_k=2
    )
    adapter = T5CADAdapter(model, tokenizer)
    vocabulary = t5_vocabulary(adapter)
    result = decode(adapter, "article", CADConfig(
        .5, 3, 4, trace_top_k=3, legal_mask=True, plausibility_beta=.1,
    ), vocabulary=vocabulary)
    assert result.token_ids[0] == 0 and set(result.token_ids[1:]) <= {1, 3, 4}
    assert [t.token_id for t in result.trace] == list(result.token_ids[1:])
