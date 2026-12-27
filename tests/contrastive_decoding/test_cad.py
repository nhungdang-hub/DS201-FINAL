import inspect

import pytest
import torch
from transformers import (
    GenerationConfig, MT5Config, MT5ForConditionalGeneration,
    T5Config, T5ForConditionalGeneration, T5Tokenizer,
)
import sentencepiece as spm

from methods.contrastive_decoding import CADConfig, combine_logits, decode, generate_cad
from methods.contrastive_decoding.mt5_adapter import T5CADAdapter


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    temp = tmp_path_factory.mktemp("spm")
    corpus = temp / "corpus.txt"
    corpus.write_text("bài báo tiêu đề thành phố chữ mới\nabc def ghi\n" * 4, encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(temp / "tiny"), vocab_size=40,
        hard_vocab_limit=False, pad_id=0, eos_id=1, unk_id=2, bos_id=-1, minloglevel=2,
    )
    return T5Tokenizer(str(temp / "tiny.model"), legacy=True, extra_ids=0)


def tiny_model(kind, seed):
    torch.manual_seed(seed)
    config_type, model_type = {
        "mt5": (MT5Config, MT5ForConditionalGeneration),
        "t5": (T5Config, T5ForConditionalGeneration),
    }[kind]
    return model_type(config_type(
        vocab_size=43, d_model=24, d_kv=8, d_ff=48, num_layers=1, num_decoder_layers=1,
        num_heads=3, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
        dropout_rate=0.0,
    )).eval()


def test_alpha_zero_logits_are_exact():
    context = torch.tensor([[1.5, -2.5, 0.0]])
    prior = torch.tensor([[9.0, 3.0, -5.0]])
    assert torch.equal(combine_logits(context, prior, 0), context)
    torch.testing.assert_close(combine_logits(context, prior, .5), 1.5 * context - .5 * prior)


@pytest.mark.parametrize("kind,seed", [("mt5", 7), ("mt5", 11), ("mt5", 32), ("t5", 7)])
@pytest.mark.parametrize("width,limit,penalty,early", [
    (1, 8, 1.0, False), (3, 1, 1.0, True), (3, 8, 1.0, True), (3, 8, .4, False),
])
def test_alpha_zero_matches_hf_cached_generate(tokenizer, kind, seed, width, limit, penalty, early):
    model = tiny_model(kind, seed)
    adapter = T5CADAdapter(model, tokenizer, 20)
    article = "bài báo tiêu đề " * 4
    baseline = model.generate(
        **adapter.encode_input(article),
        generation_config=GenerationConfig(
            num_beams=width, max_new_tokens=limit, length_penalty=penalty,
            early_stopping=early, eos_token_id=1, pad_token_id=0, decoder_start_token_id=0,
            use_cache=True, do_sample=False, forced_eos_token_id=None,
        ),
        return_dict_in_generate=True, output_scores=True,
    )
    result = decode(adapter, article, CADConfig(0, width, limit, penalty, early, 2))
    assert list(result.token_ids) == baseline.sequences[0].tolist()
    assert len(result.trace) == len(result.token_ids) - 1
    if width > 1:
        assert result.sequence_score == pytest.approx(baseline.sequences_scores[0].item(), abs=1e-5)
        assert [token.parent_beam for token in result.trace] == baseline.beam_indices[0].tolist()


def test_empty_encoder_input_mask_prefix_and_reuse(tokenizer):
    model = tiny_model("mt5", 13)
    plain = T5CADAdapter(model, tokenizer, 8)
    prior = plain.encode_input(None)
    assert prior["input_ids"].tolist() == [[1]]
    assert prior["attention_mask"].tolist() == [[1]]
    adapter = T5CADAdapter(model, tokenizer, 8, "bài báo: ")
    assert adapter.encode_input(None)["input_ids"].shape[1] > 1
    assert all(adapter.encode_input(None)["attention_mask"][0])
    assert adapter.encode_input("abc" * 30)["input_ids"].shape[1] == 8
    calls = []
    hook = model.get_encoder().register_forward_hook(lambda _module, _inputs, output: calls.append(output[0].shape))
    result = decode(adapter, "abc def ghi", CADConfig(.5, 3, 5))
    hook.remove()
    assert result.steps > 1
    assert len(calls) == 2


class ScriptedAdapter:
    device = torch.device("cpu")
    decoder_start_token_id = 0
    eos_token_id = 1

    def __init__(self, contextual, prior=None):
        self.inputs = []
        self.prefixes = {True: [], False: []}
        self.scores = {True: contextual, False: contextual if prior is None else prior}

    def prepare(self, article):
        self.inputs.append(article)
        conditioned = article is not None

        def next_logits(prefixes):
            self.prefixes[conditioned].append(prefixes.tolist())
            return torch.tensor([self.scores[conditioned](tuple(prefix)) for prefix in prefixes.tolist()])

        return next_logits


def test_contrast_changes_greedy_and_trace_is_normalized():
    adapter = ScriptedAdapter(
        lambda p: [0., -4., 4., 3.] if len(p) == 1 else [-4., 4., 0., 0.],
        lambda p: [0., -4., 8., 0.] if len(p) == 1 else [-4., 4., 0., 0.],
    )
    result = decode(adapter, "article", CADConfig(.5, 1, 3, trace_top_k=2))
    assert result.token_ids == (0, 3, 1)
    entry = result.trace[0]
    context = torch.tensor([0., -4., 4., 3.])
    prior = torch.tensor([0., -4., 8., 0.])
    contrast = (1.5 * context - .5 * prior).log_softmax(dim=-1)
    assert entry.context_logprob == pytest.approx(context.log_softmax(dim=-1)[3].item())
    assert entry.no_context_logprob == pytest.approx(prior.log_softmax(dim=-1)[3].item())
    assert entry.cad_logprob == pytest.approx(contrast[3].item())
    assert entry.top_cad[0] == pytest.approx((3, contrast[3].item()))
    assert result.cumulative_logprob == pytest.approx(sum(t.cad_logprob for t in result.trace))
    assert result.stop_reason == "eos"
    assert adapter.inputs == ["article", None]


def test_beam_parent_reorder_and_same_prefix():
    def logits(prefix):
        if len(prefix) == 1:
            return [-12., -12., 3., 2.9, -12.]
        if prefix == (0, 2):
            return [0., -12., 0., 0., 0.]
        if prefix == (0, 3):
            return [-12., -12., -12., -12., 8.]
        return [-12., 8., -12., -12., -12.]

    adapter = ScriptedAdapter(logits, lambda _: [0.] * 5)
    result = decode(adapter, "article", CADConfig(.25, 2, 3, trace_top_k=1))
    assert result.token_ids == (0, 3, 4, 1)
    assert tuple(t.parent_beam for t in result.trace) == (0, 1, 0)
    assert adapter.prefixes[True] == adapter.prefixes[False]
    assert adapter.prefixes[True][1] == [[0, 2], [0, 3]]
    assert adapter.prefixes[True][2][0] == [0, 3, 4]
    assert result.sequence_score == pytest.approx(sum(t.cad_logprob for t in result.trace) / 3)


def test_length_penalty_changes_final_winner_and_counts_eos():
    def logits(prefix):
        return [-9., 2.0, 1.9, -9.] if len(prefix) == 1 else [-9., 8., -9., -9.]

    adapter = ScriptedAdapter(logits)
    short = decode(adapter, "article", CADConfig(0, 2, 4, length_penalty=0))
    long = decode(adapter, "article", CADConfig(0, 2, 4, length_penalty=1))
    assert short.token_ids == (0, 1)
    assert long.token_ids == (0, 2, 1)
    assert long.sequence_score == pytest.approx(long.cumulative_logprob / 2)
    assert short.steps == long.steps == 2


@pytest.mark.parametrize("width", [1, 3])
def test_max_new_tokens_without_forced_eos(width):
    adapter = ScriptedAdapter(lambda _: [-8., -20., 6., 2., 1.])
    result = decode(adapter, "article", CADConfig(2, width, 4))
    assert result.token_ids == (0, 2, 2, 2, 2)
    assert result.steps == 4
    assert result.stop_reason == "max_new_tokens"
    assert not result.trace


def test_stability_with_large_logits_and_reject_nonfinite():
    result = decode(ScriptedAdapter(lambda _: [-2000., -998., 998., 999.]),
                    "article", CADConfig(2, 3, 2, trace_top_k=3))
    assert all(torch.isfinite(torch.tensor(t.cad_logprob)) for t in result.trace)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        decode(ScriptedAdapter(lambda _: [0., 1., float("nan")]), "article", CADConfig())
    for bad in (-.25, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            CADConfig(alpha=bad)


def test_reference_free_deterministic_api(tokenizer):
    model = tiny_model("mt5", 32)
    arguments = (model, tokenizer, "bài báo", .5, 3, 768, 5)
    assert generate_cad(*arguments, trace_top_k=2) == generate_cad(*arguments, trace_top_k=2)
    assert "reference" not in inspect.signature(generate_cad).parameters
    with pytest.raises(TypeError, match="reference"):
        generate_cad(*arguments, reference="reference headline")


def test_gru_style_suppression_applies_after_logit_contrast():
    adapter = ScriptedAdapter(lambda _: [12., 0., 2., 10.], lambda _: [0., 1., 3., 1.])
    result = decode(adapter, "article", CADConfig(.5, 3, 2, trace_top_k=4, suppressed_token_ids=(0, 3)))
    assert result.token_ids == (0, 2, 2)
    assert {token for token, _ in result.trace[0].top_cad} == {1, 2}


def test_beam_ranking_is_invariant_to_per_prefix_logit_offsets():
    def contextual(prefix):
        if len(prefix) == 1:
            return [-9., -9., 3., 2.95, -9.]
        if prefix[1] == 3:
            return [-9., 8., -9., -9., -9.]
        return [0., 0., 0., 0., 0.]

    def shifted(prefix):
        shift = 100.0 if len(prefix) > 1 and prefix[1] == 2 else 0.0
        return [score + shift for score in contextual(prefix)]

    config = CADConfig(.5, 2, 3)
    prior = lambda _prefix: [0.] * 5
    baseline = decode(ScriptedAdapter(contextual, prior), "article", config)
    modified = decode(ScriptedAdapter(shifted, prior), "article", config)
    assert baseline.token_ids == modified.token_ids == (0, 3, 1)
    assert baseline.sequence_score == pytest.approx(modified.sequence_score)
