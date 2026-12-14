"""CPU regressions for overlay handling and I14 provenance using synthetic payloads."""
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from zipfile import ZipFile, ZipInfo

import pytest
import torch

from models.mt5 import checkpoints, evaluate
from models.mt5.offline import digest
from models.mt5.utils import load_config
from scripts.mt5 import export_best, model_selection, pack_best
from scripts.mt5.length_analysis import verified_predictions
from scripts.mt5.provenance import (HISTORICAL_RUN, SOURCE, best_state, historical_config,
                                    historical_selection, read_json, verify_completed_run)

EVIDENCE = SOURCE / "reports/mt5/experiments/model_selection"


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def run_prep_cell(repo, archive, tmp_path, monkeypatch, *, pinned=True):
    notebook = read_json(SOURCE / "notebooks/prepare_mt5_kaggle.ipynb")
    cell = next(c for c in notebook["cells"] if c["id"] == "i06-04")
    base = "b91ee0846f06ed6fb2efbd3577e42760f9baa0b0"
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: base if pinned else "wrong")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    exec(compile("".join(cell["source"]), "prepare_mt5_kaggle.ipynb", "exec"), {
        "CLONE_IF_MISSING": False, "REPO": repo, "OVERLAY": archive, "BASE": base,
        "BUNDLE": tmp_path / "bundle", "CPU_PYTHON": sys.executable, "subprocess": subprocess,
    })


def test_preparation_accepts_real_git_archive(tmp_path, monkeypatch):
    if not shutil.which("git"):
        pytest.skip("Git is required to build the archive fixture")
    repo = tmp_path / "fixture_repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    paths = ("configs/mt5/kaggle_baseline.yaml", "models/mt5/evaluate.py",
             "scripts/mt5/kaggle_environment.py", "tests/mt5/test_offline.py",
             "requirements-mt5-kaggle.txt")
    for name in paths:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "--", *paths], check=True)
    # git archive supports trees, so this fixture needs no commit.
    tree = subprocess.check_output(["git", "-C", str(repo), "write-tree"], text=True).strip()
    archive = tmp_path / "I06.zip"
    subprocess.run(["git", "-C", str(repo), "archive", "--format=zip", "-o", str(archive), tree, *paths],
                   check=True)
    with ZipFile(archive) as zipped:
        assert {"models/", "configs/", "tests/mt5/"}.issubset(zipped.namelist())
    destination = tmp_path / "pinned_tree"
    destination.mkdir()
    run_prep_cell(destination, archive, tmp_path, monkeypatch)
    assert all((destination / name).read_text(encoding="utf-8") == name for name in paths)


@pytest.mark.parametrize("bad,mode,pinned,existing_link,match", [
    ("models/mt5/../../outside", 0, True, False, "Unexpected overlay member"),
    ("models/mt5/link", stat.S_IFLNK, True, False, "Unexpected overlay member"),
    ("models/mt5/fifo", stat.S_IFIFO, True, False, "Unexpected overlay member"),
    ("configs/seq2seq_gru/", stat.S_IFDIR, True, False, "Overlay directories"),
    ("requirements-mt5-kaggle.txt.extra", 0, True, False, "Unexpected overlay member"),
    ("tests/mt5/test_offline.py.extra", 0, True, False, "Unexpected overlay member"),
    ("models/mt5/valid.py", 0, False, False, "Expected b91ee08"),
    ("models/mt5/linked.py", 0, True, True, "Unexpected overlay member"),
])
def test_preparation_rejects_invalid_archive_before_extraction(tmp_path, monkeypatch, bad, mode,
                                                               pinned, existing_link, match):
    destination = tmp_path / "pinned_tree"
    destination.mkdir()
    if existing_link:
        (destination / "models").mkdir()
        safe = destination / "other"
        safe.mkdir()
        (destination / "models/mt5").symlink_to(safe, target_is_directory=True)
    archive = tmp_path / "I06.zip"
    info = ZipInfo(bad)
    info.external_attr = mode << 16
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("scripts/mt5/kaggle_environment.py", "valid")
        zipped.writestr(info, "" if bad.endswith("/") else "bad")
    with pytest.raises(ValueError, match=match):
        run_prep_cell(destination, archive, tmp_path, monkeypatch, pinned=pinned)
    assert not (destination / "scripts").exists()


def input_identity(cfg):
    return {
        "dataset": {"id": cfg["data"]["dataset_id"], "revision": cfg["data"]["revision"],
                    "release": "v1.2-30k", "splits": {"train": {"rows": 24000}, "validation": {"rows": 3000}}},
        "model": cfg["model"],
        "input_manifest": "a" * 64,
    }


@pytest.fixture
def completed_run(tmp_path):
    root = tmp_path / "baseline"
    root.mkdir()
    source = EVIDENCE.parent / "baseline"
    for name in checkpoints.ARTIFACTS:
        if not name.endswith(".pt"):
            shutil.copy2(source / name, root / name)
    run = read_json(root / "run.json")
    cfg = run["config"]
    identity = input_identity(cfg)
    env = run["environment"]
    ck_identity = dict(identity, runtime={
        "torch": env["packages"]["torch"], "cuda": env["cuda"], "gpu": env["gpu"], "bf16": env["bf16"],
    })
    history = read_json(root / "history.json")
    state = best_state(history["history"][history["best_epoch"] - 1])
    common = dict(format=2, run_id="synthetic-run", config=cfg, identity=ck_identity,
                  model={"weight": torch.zeros(1)})
    torch.save(dict(common, kind="best", state=state), root / "best.pt")
    torch.save(dict(common, kind="last", state=history), root / "last.pt")
    write_json(root / "persistence.json", checkpoints.evidence(root))
    return root, cfg, identity


def test_matching_baseline_and_completed_run(completed_run):
    root, cfg, identity = completed_run
    assert verify_completed_run(root, cfg, identity, baseline=True)[2] == digest(root / "best.pt")
    assert verify_completed_run(root, cfg, identity)[2] == digest(root / "best.pt")


@pytest.mark.parametrize("field,value,match", [
    ("dataset", {"id": "different-dataset"}, "Checkpoint identity: dataset"),
    ("model", {"revision": "different-model"}, "Checkpoint identity: model"),
    ("input_manifest", "b" * 64, "Checkpoint identity: input_manifest"),
    ("runtime", {"bf16": False}, "Checkpoint identity: runtime"),
    ("config", {}, "Checkpoint: config"),
    ("kind", "last", "Checkpoint: kind"),
    ("run_id", "another-run", "Checkpoint pair"),
])
def test_completed_run_rejects_foreign_checkpoint_even_when_resealed(completed_run, field, value, match):
    root, cfg, identity = completed_run
    target = root / "best.pt"
    ck = checkpoints.read_checkpoint(target)
    if field in identity or field == "runtime":
        ck["identity"][field] = value
    else:
        ck[field] = value
    temporary = target.with_suffix(".other")
    torch.save(ck, temporary)
    temporary.replace(target)
    write_json(root / "persistence.json", checkpoints.evidence(root))
    with pytest.raises(ValueError, match=match):
        verify_completed_run(root, cfg, identity)


@pytest.mark.parametrize("field,value", [("validation_records", 2999), ("train_records", 23999),
                                         ("resolved_precision", "fp32")])
def test_baseline_rejects_wrong_protocol(completed_run, field, value):
    root, cfg, identity = completed_run
    run = read_json(root / "run.json")
    run[field] = value
    write_json(root / "run.json", run)
    write_json(root / "persistence.json", checkpoints.evidence(root))
    with pytest.raises(ValueError, match=f"Run protocol: {field}"):
        verify_completed_run(root, cfg, identity, baseline=True)


def test_model_selection_rejects_baseline_before_writing(completed_run, tmp_path, monkeypatch):
    from models.mt5 import offline

    baseline, _, identity = completed_run
    bundle, study, scratch = (tmp_path / name for name in ("bundle", "study", "scratch"))
    monkeypatch.setattr(offline, "deployment", lambda path: (path, dict(identity, input_manifest="f" * 64)))
    monkeypatch.setattr(sys, "argv", ["model_selection", "--bundle", str(bundle), "--baseline", str(baseline),
                                    "--output-dir", str(study), "--scratch-dir", str(scratch), "--allow-full"])
    with pytest.raises(ValueError, match="Checkpoint identity: input_manifest"):
        model_selection.main()
    assert not study.exists() and not scratch.exists()


@pytest.fixture
def synthetic_export(tmp_path):
    package = tmp_path / "export"
    package.mkdir()
    study = tmp_path / "study"
    shutil.copytree(EVIDENCE, study)
    cfg = historical_config()
    for name in pack_best.EXPORT_ASSETS:
        (package / name).write_text(f"synthetic {name}", encoding="utf-8")
    write_json(package / "training_config.json", cfg)
    history = read_json(study / HISTORICAL_RUN / "history.json")
    verification = {
        "format": 1, "run": HISTORICAL_RUN, "split": "validation", "status": "PASS",
        "checkpoint_sha256": historical_selection()["sha256"],
        "checkpoint_state": best_state(history["history"][history["best_epoch"] - 1]),
        "exported_assets_sha256": {path.name: digest(path) for path in package.iterdir()},
        "validation_samples": 8, "precision": "bf16", "num_beams": 1, "test_evaluated": False,
        "generated_ids_identical": True, "predictions_identical": True, "identity": input_identity(cfg),
        "samples": [{"id": f"synthetic:{i}", "reference": "synthetic", "prediction": "synthetic"}
                    for i in range(8)],
    }
    write_json(package / pack_best.EXPORT_REPORT, verification)
    return package, study, tmp_path / "handoff.zip"


def test_package_contains_only_manifested_files(synthetic_export):
    package, study, target = synthetic_export
    pack_best.pack(package, study, target)
    with ZipFile(target) as archive:
        prefix = pack_best.PREFIX
        manifest = json.loads(archive.read(prefix + "manifest.json"))
        assert archive.testzip() is None
        assert set(archive.namelist()) == {prefix + name for name in manifest.keys() | {"manifest.json"}}
        assert set(manifest) == pack_best.EXPORT_ASSETS | {
            "export_verification.json", "history.json", "loss_curve.png", "rouge_curve.png",
            "experiment_summary.csv", "validation_metrics.json", "README.md",
        }
        for name, expected in manifest.items():
            with archive.open(prefix + name) as source:
                assert file_digest(source, "sha256").hexdigest() == expected
        metadata = json.loads(archive.read(prefix + "validation_metrics.json"))
        assert metadata["rougeL"] == historical_selection()["rougeL"]
        assert "checkpoint" not in archive.read(prefix + "experiment_summary.csv").decode()
    assert target.with_suffix(".zip.sha256").read_text().split()[0] == digest(target)


@pytest.mark.parametrize("mutation,match", [
    ("selected_metrics", "Selected metadata vs run history: rougeL"),
    ("selected_epoch", "Selected metadata vs run history: best_epoch"),
    ("unexpected_file", "Export file allowlist mismatch"),
    ("unexpected_directory", "Export file allowlist mismatch"),
    ("asset", "Export asset changed: runtime_versions.json"),
    ("asset_symlink", "Expected a regular file"),
    ("history", "Persisted study evidence changed: history.json"),
    ("checkpoint_hash", "Export verification: checkpoint_sha256"),
    ("export_config", "Export training configuration differs"),
    ("incomplete_verification", "Export verification: predictions_identical"),
])
def test_package_rejects_invalid_inputs(synthetic_export, mutation, match):
    package, study, target = synthetic_export
    verification_path = package / pack_best.EXPORT_REPORT
    verification = read_json(verification_path)
    selected_path = study / "current_best.json"
    if mutation.startswith("selected_"):
        selected = read_json(selected_path)
        field, value = ("rougeL", 0.99) if mutation == "selected_metrics" else ("best_epoch", 4)
        selected[field] = value
        write_json(selected_path, selected)
    elif mutation == "unexpected_file":
        (package / "unexpected.txt").touch()
    elif mutation == "unexpected_directory":
        (package / "unexpected").mkdir()
    elif mutation == "asset":
        (package / "runtime_versions.json").write_text("tampered", encoding="utf-8")
    elif mutation == "asset_symlink":
        path = package / "inference.py"
        path.unlink()
        path.symlink_to(package / "config.json")
    elif mutation == "history":
        (study / HISTORICAL_RUN / "history.json").write_text("{}", encoding="utf-8")
    elif mutation == "checkpoint_hash":
        verification["checkpoint_sha256"] = "0" * 64
    elif mutation == "export_config":
        path = package / "training_config.json"
        cfg = historical_config()
        cfg["training"]["learning_rate"] = 0.0001
        write_json(path, cfg)
        verification["exported_assets_sha256"][path.name] = digest(path)
    else:
        verification["predictions_identical"] = False
    write_json(verification_path, verification)
    with pytest.raises(ValueError, match=match):
        pack_best.pack(package, study, target)
    assert not target.exists()
    assert not target.with_suffix(".zip.sha256").exists()


def test_historical_export_rejects_another_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "other.pt"
    checkpoint.write_bytes(b"another checkpoint")
    output = tmp_path / "export"
    monkeypatch.setattr(sys, "argv", ["export_best", str(checkpoint), str(tmp_path / "bundle"), str(output)])
    with pytest.raises(ValueError, match="Checkpoint SHA256 differs"):
        export_best.main()
    assert not output.exists()


@pytest.fixture
def evaluated_predictions(tmp_path, monkeypatch):
    cfg = load_config(SOURCE / "configs/mt5/experiments/baseline.yaml")
    identity = input_identity(cfg)
    checkpoint = tmp_path / "best.pt"
    metadata = dict(format=2, kind="best", run_id="synthetic-run", identity=identity)
    torch.save(dict(metadata, config=cfg), checkpoint)
    rows = [{"id": "news:1", "text": "Tiêu đề tin tức", "summary": "Tiêu đề", "source": "news"}]
    monkeypatch.setattr(evaluate, "deployment", lambda path: (path, identity))
    monkeypatch.setattr(evaluate, "local_dataset", lambda *args: {"validation": rows})

    class FakeGenerator:
        def __init__(self, *args, **kwargs):
            self.config, self.checkpoint_metadata = cfg, metadata
            self.device, self.mode = "cuda:0", "bf16"

        def generate(self, texts, beams):
            assert beams == 1
            return ["Tiêu đề"], 1.0

    monkeypatch.setattr(evaluate, "HeadlineGenerator", FakeGenerator)
    folder = tmp_path / "evaluation"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--offline-input", str(tmp_path / "bundle"),
                                    "--checkpoint", str(checkpoint), "--output-dir", str(folder),
                                    "--batch-size", "8", "--num-beams", "1"])
    evaluate.main()
    return folder, checkpoint, digest(checkpoint), cfg, identity, rows


def test_evaluation_produces_verifiable_prediction_metadata(evaluated_predictions):
    rows = verified_predictions(*evaluated_predictions)
    assert rows["news:1"]["prediction"] == "Tiêu đề"


@pytest.mark.parametrize("field,value,match", [
    ("split", "test", "Evaluation protocol: split"),
    ("precision", "fp32", "Evaluation protocol: precision"),
    ("num_beams", 3, "Evaluation protocol: num_beams"),
    ("records", 2, "Evaluation protocol: records"),
    ("checkpoint_sha256", "0" * 64, "Prediction provenance: checkpoint_sha256"),
    ("config_sha256", "0" * 64, "Prediction provenance: config_sha256"),
    ("predictions_sha256", "0" * 64, "Prediction provenance: predictions_sha256"),
    ("identity", {}, "Prediction provenance: identity"),
])
def test_analysis_rejects_unverified_predictions(evaluated_predictions, field, value, match):
    folder, *_ = evaluated_predictions
    path = folder / "metrics.json"
    report = read_json(path)
    if field in report:
        report[field] = value
    else:
        report["provenance"][field] = value
    write_json(path, report)
    with pytest.raises(ValueError, match=match):
        verified_predictions(*evaluated_predictions)


def test_analysis_rejects_wrong_reference_even_with_updated_hash(evaluated_predictions):
    folder, *_ = evaluated_predictions
    predictions = folder / "predictions.jsonl"
    record = read_json(predictions)
    record["reference"] = "another reference"
    write_json(predictions, record)
    path = folder / "metrics.json"
    report = read_json(path)
    report["provenance"]["predictions_sha256"] = digest(predictions)
    write_json(path, report)
    with pytest.raises(ValueError, match="Prediction row: reference"):
        verified_predictions(*evaluated_predictions)
