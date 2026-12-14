"""Regression coverage for the selected inference profile and evaluation protocol."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest
import torch
from transformers import MT5Config, MT5ForConditionalGeneration
import yaml

from models.mt5 import evaluate, group_evaluate, inference, train
from models.mt5.utils import load_config
from scripts.mt5.provenance import historical_config

ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / "configs/mt5/best.yaml"
EXPERIMENTS = FINAL.parent / "experiments"


@pytest.fixture
def selected_checkpoint(tmp_path, monkeypatch):
    profile = load_config(FINAL)
    historical = load_config(EXPERIMENTS / "length_768.yaml")
    model = MT5ForConditionalGeneration(MT5Config(
        vocab_size=16, d_model=8, d_kv=4, d_ff=16, num_layers=1, num_decoder_layers=1,
        num_heads=2, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
    ))
    checkpoint = tmp_path / "best.pt"
    payload = dict(format=2, kind="best", run_id="synthetic", config=historical,
                   state={"epoch": 5}, model=model.state_dict())
    torch.save(payload, checkpoint)
    profile["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
    profile_path = tmp_path / "best.yaml"
    profile_path.write_text(yaml.safe_dump(profile), encoding="utf-8")

    class FixedTokenizer:
        def __call__(self, texts, *, max_length, **kwargs):
            assert max_length == 768
            return {"input_ids": torch.tensor([[2, 1]] * len(texts)),
                    "attention_mask": torch.ones((len(texts), 2), dtype=torch.long)}

        def batch_decode(self, ids, **kwargs):
            return ["Hà Nội!"] * len(ids)

    monkeypatch.setattr(inference, "load_tokenizer", lambda *a, **k: FixedTokenizer())
    monkeypatch.setattr(inference, "load_model", lambda *a, **k: model)
    monkeypatch.setattr(inference, "verify", lambda *a, **k: None)
    return checkpoint, profile_path, payload, model


def test_profile_preserves_recorded_greedy_configs():
    final = load_config(FINAL)
    run = load_config(EXPERIMENTS / "length_768.yaml")
    assert final["training_evaluation_generation"] == run["generation"]
    assert run["generation"]["num_beams"] == 1
    assert final["generation"] == dict(run["generation"], num_beams=4, do_sample=False)
    for key in ("data", "model", "seed", "training"):
        assert run[key] == final[key]
    assert final["data"]["max_source_length"] == 768
    assert final["best_epoch"] == 5 and final["seed"] == 42
    assert historical_config()["data"]["max_source_length"] == 1024
    assert historical_config()["generation"]["num_beams"] == 1


def test_training_cli_rejects_inference_profile(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(FINAL),
                                    "--output-dir", str(tmp_path), "--allow-full"])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    assert "matching config" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["hash", "epoch", "kind", "training_decoding"])
def test_selected_profile_rejects_wrong_provenance(selected_checkpoint, change):
    checkpoint, profile_path, payload, _ = selected_checkpoint
    if change == "hash":
        payload["run_id"] = "different"
    elif change == "epoch":
        payload["state"]["epoch"] = 4
    elif change == "kind":
        payload["kind"] = "last"
    elif change == "training_decoding":
        payload["config"]["generation"]["num_beams"] = 4
    torch.save(payload, checkpoint)
    if change == "hash":
        with pytest.raises(ValueError, match="SHA256"):
            inference.HeadlineGenerator(checkpoint, config_path=profile_path)
        return
    profile = load_config(profile_path)
    profile["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
    profile_path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        inference.HeadlineGenerator(checkpoint, config_path=profile_path)


@pytest.mark.parametrize("with_profile,override,expected", [(True, None, 4), (False, 4, 4), (False, None, 1)])
def test_inference_cli_beam_passthrough(selected_checkpoint, tmp_path, monkeypatch,
                                        with_profile, override, expected):
    checkpoint, profile_path, _, model = selected_checkpoint
    generated = []
    original = model.generate

    def record(*args, **kwargs):
        generated.append(kwargs["num_beams"])
        assert kwargs["max_new_tokens"] == 64 and kwargs["do_sample"] is False
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "generate", record)
    source, dest = tmp_path / "news.jsonl", tmp_path / "predictions.jsonl"
    source.write_text('{"id":"1","text":"Nội dung tổng hợp"}\n', encoding="utf-8")
    argv = ["inference", "--checkpoint", str(checkpoint), "--input", str(source),
            "--output", str(dest), "--device", "cpu"]
    if with_profile:
        argv += ["--config", str(profile_path)]
    if override:
        argv += ["--num-beams", str(override)]
    monkeypatch.setattr(sys, "argv", argv)
    inference.main()
    assert generated == [expected, expected]
    assert json.loads(dest.read_text(encoding="utf-8"))["prediction"] == "Hà Nội!"


def test_group_metric_source_and_vietnamese_tokenization():
    assert sha256(Path(group_evaluate.__file__).read_bytes()).hexdigest() == (
        "fda803b68a1da9bd21693b470b514499de68726a6ab6ae68b76dca5f6a2c22fe"
    )
    assert group_evaluate.tokens("HA\u0300, Nội!") == ["hà", "nội"]


def test_profile_evaluation_uses_group_metric_and_preserves_checkpoint_config(
        selected_checkpoint, tmp_path, monkeypatch):
    checkpoint, profile_path, payload, _ = selected_checkpoint
    bundle = tmp_path / "bundle"
    from models.mt5 import offline

    identity = {"dataset": {"splits": {}}}
    monkeypatch.setattr(evaluate, "deployment", lambda path: (path, identity))
    payload["identity"] = identity
    torch.save(payload, checkpoint)
    profile = load_config(profile_path)
    profile["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
    profile_path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    monkeypatch.setattr(offline, "deployment", lambda path: (path, identity))
    monkeypatch.setattr(evaluate, "local_dataset", lambda *a: {"validation": [
        {"id": "v1", "text": "Nội dung tổng hợp", "summary": "HA\u0300 Nội", "source": "dantri"},
    ]})
    dest = tmp_path / "evaluation"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--checkpoint", str(checkpoint),
                                    "--config", str(profile_path), "--offline-input", str(bundle),
                                    "--output-dir", str(dest), "--device", "cpu"])
    evaluate.main()
    report = json.loads((dest / "metrics.json").read_bytes())
    assert [report[key] for key in ("rouge1", "rouge2", "rougeL")] == [100.0] * 3
    assert report["num_beams"] == 4 and report["rouge_scale"] == "0-100"
    provenance = report["provenance"]
    assert provenance["generation"]["num_beams"] == 4 and provenance["test_evaluated"] is False
    assert provenance["checkpoint_sha256"] == profile["checkpoint_sha256"]
    assert provenance["predictions_sha256"] == sha256((dest / "predictions.jsonl").read_bytes()).hexdigest()
    assert provenance["config_sha256"] != provenance["inference_profile_sha256"]
    assert payload["config"]["generation"]["num_beams"] == 1
