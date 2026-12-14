"""I06 Input preparation and verification. Stdlib-only before bootstrap."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .data import DATASET_ID, FIELDS, REVISION as DATA_REV, SIZES, audit, load_data

BASE = "b91ee0846f06ed6fb2efbd3577e42760f9baa0b0"
MODEL_ID = "google/mt5-small"
MODEL_REV = "73fb5dbe4756edadc8fbe8c769b0a109493acf7a"
MODEL_FILES = ("config.json", "pytorch_model.bin", "spiece.model",
               "tokenizer_config.json", "special_tokens_map.json", "generation_config.json")
WEIGHT_SHA256 = "9daa76f0231b96162833ebfee26e886a781b72e0d95ad1a1826b9147a74a939a"
OFFLINE = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "PIP_NO_INDEX": "1"}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    sort_keys=True, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as file:
        from hashlib import file_digest
        return file_digest(file, "sha256").hexdigest()


def inventory(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(root)
    records = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink in Input: {path}")
        if path.is_file():
            records[path.relative_to(root).as_posix()] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    return records


def offline_env(cache, upstream=None):
    env = dict(os.environ if upstream is None else upstream)
    for name in ("TRANSFORMERS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                 "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE",
                 "HF_DATASETS_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE", "HF_MODULES_CACHE",
                 "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    cache = Path(cache).resolve()
    env.update(OFFLINE, HF_HOME=str(cache / "hf"), XDG_CACHE_HOME=str(cache),
               MPLCONFIGDIR=str(cache / "matplotlib"), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
               PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE="1")
    return env


def require_offline():
    if any(os.environ.get(name) != value for name, value in OFFLINE.items()):
        raise RuntimeError("Start a fresh process with I06 offline flags before any Hugging Face import")


def data_fingerprints(dataset, expected_sizes=None):
    expected_sizes = SIZES if expected_sizes is None else expected_sizes
    if set(dataset) != set(expected_sizes):
        raise ValueError("Unexpected dataset splits")
    summary, seen = {}, set()
    for split, count in expected_sizes.items():
        rows = dataset[split]
        if len(rows) != count or set(rows.features) != set(FIELDS):
            raise ValueError(f"{split}: split size/schema mismatch")
        if any(getattr(rows.features[name], "dtype", None) != "string" for name in FIELDS):
            raise ValueError(f"{split}: expected string features")
        content, ids, sources = sha256(), sha256(), Counter()
        for row in rows:
            if any(not isinstance(row[field], str) or not row[field].strip() for field in FIELDS):
                raise ValueError(f"{split}: invalid string")
            if row["id"] in seen:
                raise ValueError(f"{split}: repeated ID")
            seen.add(row["id"])
            sources[row["source"]] += 1
            content.update((json_text([row[field] for field in FIELDS]) + "\n").encode("utf-8"))
            ids.update((json_text(row["id"]) + "\n").encode("utf-8"))
        summary[split] = dict(rows=count, sources=dict(sorted(sources.items())),
                              content_sha256=content.hexdigest(), id_order_sha256=ids.hexdigest())
    return summary


def local_dataset(path, fingerprints, expected_sizes=None):
    from datasets import load_from_disk

    path = Path(path)
    if not (path / "dataset_dict.json").is_file():
        raise FileNotFoundError(f"Missing local DatasetDict: {path}")
    dataset = load_from_disk(str(path), keep_in_memory=False)
    if data_fingerprints(dataset, expected_sizes) != fingerprints:
        raise ValueError("Offline dataset content/IDs differ from prepared release")
    return dataset


def export_dataset(source, bundle):
    dataset = load_data()
    report = audit(dataset)
    if report["status"] != "PASS":
        raise ValueError(f"I01 dataset audit: {report['status']}: {report['errors']}, {report['warnings']}")
    fingerprints = data_fingerprints(dataset)
    release = json.loads((source / "dataset_30k_manifest.json").read_text(encoding="utf-8"))
    for split, summary in fingerprints.items():
        if summary["sources"] != release["splits"][split]["source_counts"]:
            raise ValueError(f"{split}: source counts differ from v1.2-30k release")
    dataset.save_to_disk(str(bundle / "dataset"))
    local_dataset(bundle / "dataset", fingerprints)
    dump(bundle / "dataset_audit.json", report)
    dump(bundle / "dataset_identity.json", dict(id=DATASET_ID, revision=DATA_REV,
                                               release="v1.2-30k", splits=fingerprints))


def export_model(bundle):
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(MODEL_ID, revision=MODEL_REV)
    if info.sha != MODEL_REV or not set(MODEL_FILES) <= {item.rfilename for item in info.siblings}:
        raise ValueError("Pinned mT5 asset list differs")
    model = bundle / "model"
    model.mkdir()
    for name in MODEL_FILES:
        hf_hub_download(MODEL_ID, name, revision=MODEL_REV, local_dir=model)
    shutil.rmtree(model / ".cache", ignore_errors=True)
    if digest(model / "pytorch_model.bin") != WEIGHT_SHA256:
        raise ValueError("Pinned mT5 weights checksum differs")


def source_paths(source):
    fixed = ["models/__init__.py", "dataset_30k_manifest.json", "release_report.json",
             "requirements-mt5-kaggle.txt", "constraints-mt5-kaggle.txt", "scripts/mt5/kaggle_environment.py"]
    groups = (("models/mt5", "*.py"), ("configs/mt5", "*.yaml"), ("tests/mt5", "test_*.py"))
    return sorted(set(fixed + [p.relative_to(source).as_posix()
                               for directory, pattern in groups for p in (source / directory).glob(pattern)]))


def stage_source(source, bundle):
    def git(*args, **kwargs):
        return subprocess.check_output(["git", "-C", str(source), *args], **kwargs)

    head = git("rev-parse", "HEAD", text=True).strip()
    if head != BASE:
        raise ValueError(f"Expected checkout of {BASE}, got {head}")
    for name in ("models/mt5/data.py", "tests/mt5/test_data.py", "tests/mt5/test_mt5.py",
                 "models/mt5/metrics.py", "dataset_30k_manifest.json", "release_report.json"):
        content = (source / name).read_bytes().replace(b"\r\n", b"\n")
        if content != git("show", f"HEAD:{name}"):
            raise ValueError(f"Protected source differs from base: {name}")
    for name in source_paths(source):
        entry = source / name
        if not entry.is_file() or entry.is_symlink():
            raise FileNotFoundError(entry)
        dest = bundle / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry, dest)
    dump(bundle / "source_identity.json", {"base_commit": head})


def seal(bundle):
    # A completed manifest is published last. All payload files are covered.
    destination = bundle / "manifest.json"
    if destination.exists():
        raise FileExistsError(destination)
    files = inventory(bundle)
    report = dict(format=1, source_commit=BASE, model=dict(id=MODEL_ID, revision=MODEL_REV),
                  dataset=dict(id=DATASET_ID, revision=DATA_REV), files=files,
                  payload_bytes=sum(item["bytes"] for item in files.values()))
    temporary = bundle / "manifest.json.tmp"
    dump(temporary, report)
    temporary.replace(destination)


def verify_bundle(root):
    root = Path(root).resolve(strict=True)
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError(f"Symlink in Input: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, expected in dict(format=1, source_commit=BASE,
                              model=dict(id=MODEL_ID, revision=MODEL_REV),
                              dataset=dict(id=DATASET_ID, revision=DATA_REV)).items():
        if manifest.get(key) != expected:
            raise ValueError(f"Wrong Input manifest field: {key}")
    actual = inventory(root)
    actual.pop("manifest.json")
    files = manifest["files"]
    missing = set(files) - set(actual)
    if missing:
        raise FileNotFoundError(f"Incomplete Input: {sorted(missing)}")
    if actual != files:
        mismatches = sorted(name for name in set(actual) | set(files) if actual.get(name) != files.get(name))
        raise ValueError(f"Input size/checksum mismatch: {mismatches}")
    required = {"dataset_identity.json", "dataset_audit.json", "source_identity.json",
                "dataset/dataset_dict.json", "wheelhouse/resolved.txt", "wheelhouse/dependencies.json",
                "source/models/mt5/data.py", "source/scripts/mt5/kaggle_environment.py",
                *("model/" + name for name in MODEL_FILES)}
    if not required <= set(files):
        raise FileNotFoundError(f"Required Input files absent from manifest: {sorted(required - set(files))}")
    if files["model/pytorch_model.bin"]["sha256"] != WEIGHT_SHA256:
        raise ValueError("Unexpected checksum for pinned mT5 weights")
    if manifest["payload_bytes"] != sum(entry["bytes"] for entry in files.values()):
        raise ValueError("Invalid Input payload size")
    return manifest


def deployment(root):
    """Return verified provenance for an already checked mount and require offline mode."""
    require_offline()
    root = Path(root).resolve(strict=True)
    # The notebook bootstrap hashes all files before this stage. Standalone CLIs also
    # hash the complete bundle unless the same verified notebook invokes them.
    manifest_path = root / "manifest.json"
    if str(root) == os.environ.get("I06_VERIFIED_INPUT") and digest(manifest_path) == os.environ.get("I06_MANIFEST_SHA256"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = verify_bundle(root)
    identity = json.loads((root / "dataset_identity.json").read_text(encoding="utf-8"))
    if (identity["id"], identity["revision"], identity["release"]) != (DATASET_ID, DATA_REV, "v1.2-30k"):
        raise ValueError("Unexpected dataset identity")
    return root, dict(dataset=identity, model=manifest["model"], input_manifest=digest(manifest_path))
