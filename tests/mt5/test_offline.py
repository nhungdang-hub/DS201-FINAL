"""I06 deployment regression using synthetic assets and the existing test doubles."""
from pathlib import Path
import random
import shutil
from unittest.mock import Mock

import pytest
import torch

from models.mt5 import kaggle, model, offline
from models.mt5.checkpoints import (KaggleCheckpoints, atomic_verified, cleanup_diagnostic,
                                    preflight, read_checkpoint, run_lock, seal_run, verify_evidence)
from models.mt5.kaggle import deny_network
from models.mt5.model import load_model
from models.mt5.tokenizer import load_tokenizer
from models.mt5.train import fit
from models.mt5.utils import load_config, seed_everything
from test_mt5 import FakeTokenizer, TinyDouble, rows


def test_i01_online_loader_identity(monkeypatch):
    datasets = pytest.importorskip("datasets")
    expected = object()
    monkeypatch.setattr(datasets, "load_dataset", lambda name, revision: expected
                        if (name, revision) == (offline.DATASET_ID, offline.DATA_REV) else None)
    assert offline.load_data() is expected


def test_dataset_roundtrip_no_network(rows, tmp_path):
    ds = pytest.importorskip("datasets")
    sizes = {"train": 3, "validation": 1}
    original = ds.DatasetDict(train=ds.Dataset.from_list(rows[:3]), validation=ds.Dataset.from_list(rows[3:]))
    fingerprints = offline.data_fingerprints(original, sizes)
    saved = tmp_path / "dataset"
    original.save_to_disk(str(saved))
    with deny_network():
        cloned = offline.local_dataset(saved, fingerprints, sizes)
        assert [dict(x) for x in cloned["train"]] == rows[:3]
        with pytest.raises(FileNotFoundError):
            offline.local_dataset(tmp_path / "missing", fingerprints, sizes)
        with pytest.raises(ValueError, match="content/IDs"):
            altered = {**fingerprints, "train": {**fingerprints["train"], "content_sha256": "incorrect"}}
            offline.local_dataset(saved, altered, sizes)
    reordered = ds.DatasetDict(train=original["train"].select([2, 1, 0]), validation=original["validation"])
    assert offline.data_fingerprints(reordered, sizes)["train"]["id_order_sha256"] != fingerprints["train"]["id_order_sha256"]


def test_local_model_missing_assets_fail_fast(tmp_path):
    pytest.importorskip("transformers")
    with deny_network():
        for loader in (load_model, load_tokenizer):
            with pytest.raises(FileNotFoundError):
                loader(tmp_path / "absent", local_files_only=True)
            with pytest.raises((OSError, ValueError, TypeError)):
                loader(tmp_path, local_files_only=True)


@pytest.mark.parametrize(
    ("gpu", "device_type", "mode", "dtype"),
    [
        pytest.param(False, "cpu", "fp32", "torch.float32", id="cpu-fp32"),
        pytest.param(True, "cuda", "bf16", "torch.bfloat16", id="mocked-cuda-bf16"),
    ],
)
def test_inspect_passes_precision_to_batch_probe(rows, tmp_path, monkeypatch, gpu, device_type, mode, dtype):
    import json

    for name, value in offline.OFFLINE.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if gpu:
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", Mock())
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)

    identity = {"dataset": {"splits": {}}, "model": {}}
    fake_model = Mock()
    monkeypatch.setattr(kaggle, "deployment", lambda bundle: (bundle, identity))
    monkeypatch.setattr(kaggle, "local_dataset", lambda path, splits: {"train": rows})
    monkeypatch.setattr(kaggle, "load_assets", lambda bundle: (fake_model, FakeTokenizer(), {}))
    batch_probe = Mock(return_value={"logits_dtype": dtype})
    monkeypatch.setattr(model, "inspect_batch", batch_probe)

    output = tmp_path / "inspection.json"
    kaggle.inspect(tmp_path, output, gpu=gpu, backward=True)

    batch_probe.assert_called_once()
    probed_model, batch, device = batch_probe.call_args.args
    assert probed_model is fake_model
    assert batch["rows"] == rows[:1]
    assert device.type == device_type
    fake_model.to.assert_called_once_with(device)
    assert batch_probe.call_args.kwargs == {"mode": mode}
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["mode"] == mode
    assert report["train_row_probe"]["logits_dtype"] == dtype


def test_manifest_detects_missing_and_mutated_files(tmp_path, monkeypatch):
    files = ["dataset_identity.json", "dataset_audit.json", "source_identity.json",
             "dataset/dataset_dict.json", "wheelhouse/resolved.txt", "wheelhouse/dependencies.json",
             "source/models/mt5/data.py", "source/scripts/mt5/kaggle_environment.py",
             *("model/" + n for n in offline.MODEL_FILES)]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    weights = tmp_path / "model/pytorch_model.bin"
    monkeypatch.setattr(offline, "WEIGHT_SHA256", offline.digest(weights))
    offline.seal(tmp_path)
    offline.verify_bundle(tmp_path)
    weights.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        offline.verify_bundle(tmp_path)
    weights.unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete"):
        offline.verify_bundle(tmp_path)


def test_preflight_and_failed_atomic_save_preserve_checkpoint(tmp_path):
    target = tmp_path / "best.pt"
    target.write_bytes(b"previous")
    with pytest.raises(OSError, match="Insufficient"):
        preflight(tmp_path, 1 << 62, reserve=0)

    def bad_reload(_):
        raise ValueError("invalid data")
    with pytest.raises(ValueError, match="invalid"):
        atomic_verified(target, lambda fp: fp.write(b"new"), bad_reload)
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]
    with run_lock(tmp_path), pytest.raises(RuntimeError, match="Another process"):
        with run_lock(tmp_path):
            pass


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[2] / "configs/mt5/smoke.yaml"
    result = load_config(path)
    result["training"].update(max_epochs=2, batch_size=2, eval_batch_size=2, device="cpu", precision="fp32")
    return result


def run_fit(root, rows, config, identity, resume=None, stop=None, local=False):
    root.mkdir(parents=True, exist_ok=True)
    model = TinyDouble()
    ck = KaggleCheckpoints(root, config, identity, model, reserve=0)
    state = fit(model, FakeTokenizer(), rows, rows, config, root, resume is not None or local,
                stop, checkpoints=ck, resume_from=resume / "last.pt" if resume else None,
                previous_best=resume / "best.pt" if resume else None)
    (root / "model.json").write_text("{}")
    return state, model


def test_resume_across_directories_matches_uninterrupted(rows, config, tmp_path):
    first, second, control = (tmp_path / x for x in ("pilot", "resume", "control"))
    identity = {"dataset": "pinned-ds", "model": "pinned-model"}
    seed_everything(42)
    run_fit(first, rows, config, identity, stop=1)
    best = read_checkpoint(first / "best.pt")
    last = read_checkpoint(first / "last.pt")
    assert best["kind"] == "best" and not {"optimizer", "scheduler", "rng"} & best.keys()
    assert last["kind"] == "last" and {"optimizer", "scheduler", "scaler", "rng"} <= last.keys()
    assert (first / "best.pt").stat().st_size < (first / "last.pt").stat().st_size
    report = seal_run(first)
    assert verify_evidence(first) == report
    with pytest.raises(ValueError, match="identity"):
        run_fit(tmp_path / "bad", rows, config, {"dataset": "other"}, resume=first)
    state, model = run_fit(second, rows, config, identity, resume=first)
    after_resume_rng = (random.random(), torch.rand(4))
    seed_everything(42)
    expected, expected_model = run_fit(control, rows, config, identity)
    assert state["epoch"] == expected["epoch"] == 2 and state["global_step"] == expected["global_step"]
    assert all(a["train_loss"] == b["train_loss"] and a["rougeL"] == b["rougeL"]
               for a, b in zip(state["history"], expected["history"]))
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), expected_model.parameters()))
    assert random.random() == after_resume_rng[0] and torch.equal(torch.rand(4), after_resume_rng[1])
    assert verify_evidence(first) == report


def test_recover_interrupted_best_promotion(rows, config, tmp_path):
    identity = {"input": "same"}
    run_fit(tmp_path, rows, config, identity, stop=1)
    (tmp_path / "best.pt").rename(tmp_path / "best.next.pt")
    state, _ = run_fit(tmp_path, rows, config, identity, local=True)
    assert state["epoch"] == 2
    assert (tmp_path / "best.pt").exists() and not (tmp_path / "best.next.pt").exists()


def test_cleanup_requires_independent_verified_copy(rows, config, tmp_path):
    outputs = tmp_path / "outputs"
    local = outputs / "smoke"
    run_fit(local, rows, config, {"dataset": "fixture"}, stop=1)
    seal_run(local)
    saved = tmp_path / "persisted"
    shutil.copytree(local, saved)
    for name, source, confirmation in (("baseline", saved, True), ("smoke", saved, False), ("smoke", local, True)):
        with pytest.raises(ValueError):
            cleanup_diagnostic(outputs, name, source, confirmed=confirmation)
    (outputs / "pilot").symlink_to(saved, target_is_directory=True)
    with pytest.raises(ValueError):
        cleanup_diagnostic(outputs, "pilot", saved, confirmed=True)
    history = saved / "history.json"
    original = history.read_bytes()
    history.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        cleanup_diagnostic(outputs, "smoke", saved, confirmed=True)
    assert (local / "last.pt").exists()
    history.write_bytes(original)
    cleanup_diagnostic(outputs, "smoke", saved, confirmed=True)
    assert not (local / "last.pt").exists() and (local / "history.json").is_file()
    assert (saved / "last.pt").is_file()


def test_kaggle_config_invariants():
    root = Path(__file__).resolve().parents[2]
    for stage in ("smoke", "overfit32", "pilot", "baseline"):
        before = load_config(root / f"configs/mt5/{stage}.yaml")
        after = load_config(root / f"configs/mt5/kaggle_{stage}.yaml")
        assert after["data"] == before["data"] and after["model"] == before["model"]
        assert after["generation"] == before["generation"]
        assert after["training"]["precision"] == "bf16" and after["training"]["device"] == "cuda"
        for key in ("learning_rate", "weight_decay", "gradient_clip", "warmup_ratio", "max_epochs", "early_stopping_patience"):
            assert after["training"][key] == before["training"][key]
        assert (after["training"]["batch_size"] * after["training"]["gradient_accumulation_steps"]
                == before["training"]["batch_size"] * before["training"]["gradient_accumulation_steps"])
