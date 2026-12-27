from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts.mt5 import i42b_guarded_cad as runner


class Tokenizer:
    pad_token_id = 0
    unk_token_id = 2

    def get_vocab(self):
        return {"<pad>": 0, "</s>": 1, "<unk>": 2, "A": 3, "B": 4,
                **{f"▁<extra_id_{i}>": i + 5 for i in range(100)}}

    def __call__(self, text, *, return_tensors=None, max_length=None, **kwargs):
        pieces = [4] * len(text.split())
        ids = (pieces if max_length is None else pieces[:max_length - 1]) + [1]
        if return_tensors:
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, token_ids, **kwargs):
        return "synthetic headline" if 3 in token_ids else ""


class Model(torch.nn.Module):
    config = SimpleNamespace(is_encoder_decoder=True, model_type="mt5", vocab_size=117,
                             pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)

    def __init__(self):
        super().__init__()
        self.placeholder = torch.nn.Parameter(torch.ones(1))

    def get_encoder(self):
        return lambda input_ids, **kw: SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1).float())

    def forward(self, decoder_input_ids, **kwargs):
        width, length = decoder_input_ids.shape
        logits = torch.full((width, length, 117), -30.)
        logits[:, -1, 3 if length == 1 else 1] = 9.
        return SimpleNamespace(logits=logits)

    def generate(self, **kwargs):
        return torch.tensor([[0, 3, 1]])


@contextmanager
def toy_checkpoint(*args):
    yield Model().eval(), Tokenizer()


def test_resume_and_zip_with_cpu_orchestration(tmp_path, monkeypatch):
    # GPU hooks are replaced for orchestration only. No real-run measurements are produced.
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        check_resume(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(original_threads)


def check_resume(tmp_path, monkeypatch):
    config = runner.i39.read_config()
    config["model"]["max_input_tokens"] = 5
    config["generation"]["max_new_tokens"] = 4
    config["preflight"]["warmup_samples"] = 1
    settings = runner.read_settings()
    settings["diagnostic_cases"] = [{"method": "CAD3", "id": "0", "step": 2, "token": 9}]
    ids = [str(i) for i in range(12)]
    rows = [dict(id=i, text="w " * (int(i) + 1), summary=f"headline {i}", source="synthetic") for i in ids]
    base = {r["id"]: {"id": r["id"], "reference": r["summary"], "source": r["source"],
                     "prediction": "synthetic headline"} for r in rows}
    prior = {"comparisons": [
        {"id": i, "truncated": int(i) + 2 > 5, "hf_token_ids": [0, 3, 1], "beam_size": width}
        for i in ids for width in (1, 3)
    ]}
    histories = {"CAD3": {"0": {"token_ids": [0, 3, 9, 1], "alpha": 1.}},
                 "CAD1": base, "CAD2": base}
    historical = tmp_path / "history"
    (historical / "pilot").mkdir(parents=True)
    (historical / "pilot/truncation.csv").write_text("id,input_tokens,truncated\n" + "".join(
        f"{i},{int(i)+2},{str(int(i)+2>5).lower()}\n" for i in ids
    ))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    runner.i39.write_json(inputs / "pilot_ids.json", ids)
    monkeypatch.setattr(runner, "load_inputs", lambda *args: (rows, base, {}, {}, prior, histories))
    monkeypatch.setattr(runner, "identity", lambda *args: {"execution": "synthetic_cpu"})
    monkeypatch.setattr(runner.i39, "prepare_gpu", lambda *args: None)
    monkeypatch.setattr(runner.i39, "load_checkpoint", toy_checkpoint)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(runner, "evaluate", lambda predictions, *args: {
        "counts": {method: len(items) for method, items in predictions.items()}, "synthetic_cpu": True
    })
    checkpoint = tmp_path / "unused.zip"
    output = tmp_path / "pilot"
    preflight_dir = tmp_path / "preflight"
    native_replay = runner.replay

    def interrupt_preflight(*args):
        raise RuntimeError("diagnostic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "replay", interrupt_preflight)
        with pytest.raises(RuntimeError, match="diagnostic interruption"):
            runner.run_preflight(config, settings, checkpoint, inputs, historical, preflight_dir)
    incomplete = runner.read_json(preflight_dir / "guarded_preflight.json")
    assert incomplete["status"] == "FAIL" and len(incomplete["baseline_pairs"]) == 24
    assert runner.replay is native_replay
    preflight = runner.run_preflight(config, settings, checkpoint, inputs, historical, preflight_dir)
    passed = runner.read_json(preflight)
    assert passed["status"] == "PASS" and len(passed["guarded_smoke"]) == 10
    assert passed["diagnostics"]["CAD3/0/2"]["observations"]["both"]["watched"]["kept"] is False

    def generate():
        return runner.run_pilot(config, settings, checkpoint, inputs, historical, output, preflight)

    native_decode = runner.decode
    calls = 0

    def interrupt_pilot(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 7:
            raise RuntimeError("pilot interruption")
        return native_decode(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "decode", interrupt_pilot)
        with pytest.raises(RuntimeError, match="pilot interruption"):
            generate()
    assert len(runner.read_jsonl(output / ".G01.partial.jsonl")) == 5
    archive = generate()
    with ZipFile(archive) as collected:
        assert collected.testzip() is None
        assert {f"predictions_val_G0{i}.jsonl" for i in range(1, 6)} <= set(collected.namelist())
        assert "SHA256SUMS.txt" in collected.namelist()
    manifest = runner.read_json(output / "pilot_manifest.json")
    assert manifest["status"] == "COMPLETE" and all(i["rows"] == 12 for i in manifest["methods"].values())
