"""Execution routines for the validation-only I39 preflight and I42 pilot."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import statistics
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import torch
from transformers import AutoModelForSeq2SeqLM, GenerationConfig, T5Tokenizer
import yaml

from methods.contrastive_decoding import CADConfig, combine_logits, decode
from methods.contrastive_decoding.mt5_adapter import T5CADAdapter
from methods.contrastive_decoding.validation import file_sha256, load_pilot


ROOT = Path(__file__).resolve().parents[2]


def read_config(root: Path = ROOT) -> dict:
    return yaml.safe_load((root / "configs/mt5/cad_pilot.yaml").read_text(encoding="utf-8"))


def write_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def runtime_info() -> dict:
    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "transformers": version("transformers"), "sentencepiece": version("sentencepiece"),
        "allow_tf32": False, "deterministic_algorithms": True,
    }


def prepare_gpu(config: dict) -> None:
    for package, expected in config["versions"].items():
        if version(package) != expected:
            raise RuntimeError(f"Expected {package}=={expected}, found {version(package)}")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU runtime is required for this notebook")
    torch.manual_seed(config["model"]["seed"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@contextmanager
def load_checkpoint(config: dict, archive: Path):
    expected = config["model"]
    if file_sha256(archive) != expected["checkpoint_zip_sha256"]:
        raise ValueError("Checkpoint ZIP SHA-256 differs from the frozen I32 archive")
    with TemporaryDirectory(prefix="i39-mt5-") as temp:
        base = Path(temp)
        with ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                if not (base / entry.filename).resolve().is_relative_to(base.resolve()):
                    raise ValueError(f"Unsafe checkpoint ZIP member: {entry.filename}")
            bundle.extractall(base)
        folders = [
            path.parent for path in base.rglob("model.safetensors")
            if all((path.parent / name).is_file() for name in (
                "config.json", "spiece.model", "tokenizer_config.json", "special_tokens_map.json"
            ))
        ]
        if len(folders) != 1:
            raise ValueError(f"Expected one checkpoint folder, found {len(folders)}")
        tokenizer = T5Tokenizer.from_pretrained(
            folders[0], legacy=expected["tokenizer_legacy"], local_files_only=True
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            folders[0], local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).to("cuda:0").eval()
        observed = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "model_vocab_size": model.config.vocab_size,
            "tokenizer": type(tokenizer).__name__,
            "tokenizer_legacy": tokenizer.legacy,
            "tokenizer_length": len(tokenizer),
            "truncation_side": tokenizer.truncation_side,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "unk_token_id": tokenizer.unk_token_id,
            "decoder_start_token_id": model.config.decoder_start_token_id,
        }
        if any(expected[key] != value for key, value in observed.items()):
            raise ValueError(f"Checkpoint configuration mismatch: {observed}")
        if (model.config.model_type != "mt5" or model.config.eos_token_id != observed["eos_token_id"]
                or model.config.pad_token_id != observed["pad_token_id"]
                or any(parameter.dtype != torch.float32 for parameter in model.parameters())):
            raise ValueError("Expected the frozen mT5 architecture and FP32 weights")
        yield model, tokenizer


def cad_config(config: dict, alpha: float, *, width: int | None = None, trace: int | None = None) -> CADConfig:
    generation = config["generation"]
    width = generation["beam_size"] if width is None else width
    return CADConfig(alpha, width, generation["max_new_tokens"], generation["length_penalty"],
                     width > 1 and generation["early_stopping"], trace)


def baseline_config(config: dict, width: int) -> GenerationConfig:
    m, g = config["model"], config["generation"]
    return GenerationConfig(
        num_beams=width, early_stopping=width > 1 and g["early_stopping"],
        max_new_tokens=g["max_new_tokens"], min_length=0, do_sample=g["do_sample"],
        length_penalty=g["length_penalty"], repetition_penalty=1.0, no_repeat_ngram_size=0,
        num_return_sequences=1, num_beam_groups=1, diversity_penalty=0.0,
        use_cache=g["baseline_decoder_cache"], pad_token_id=m["pad_token_id"],
        eos_token_id=m["eos_token_id"], decoder_start_token_id=m["decoder_start_token_id"],
        bad_words_ids=None, force_words_ids=None, forced_eos_token_id=g["forced_eos_token_id"],
    )


def input_lengths(tokenizer, rows: list[dict]) -> dict[str, int]:
    return {row["id"]: len(tokenizer(row["text"], add_special_tokens=True, truncation=False)["input_ids"])
            for row in rows}


def select_preflight(rows: list[dict], lengths: dict[str, int], max_input: int, per_group: int) -> list[dict]:
    short = [row for row in rows if lengths[row["id"]] <= max_input]
    long = [row for row in rows if lengths[row["id"]] > max_input]
    if min(len(short), len(long)) < per_group:
        raise ValueError("Insufficient preflight IDs in a truncation group")
    return short[:per_group] + long[:per_group]


def run_identity(config: dict, audit: dict) -> dict:
    files = sorted((ROOT / "methods/contrastive_decoding").glob("*.py")) + [Path(__file__)]
    code_hash = hashlib.sha256(
        "\n".join(f"{path.name}:{file_sha256(path)}" for path in files).encode()
    ).hexdigest()
    return {"config": config, "dataset_audit": audit, "runtime": runtime_info(), "code_sha256": code_hash}


def build_adapter(config: dict, model, tokenizer) -> T5CADAdapter:
    return T5CADAdapter(model, tokenizer, config["model"]["max_input_tokens"], config["model"]["task_prefix"])


def decode_text(tokenizer, token_ids) -> str:
    return tokenizer.decode(list(token_ids[1:]), skip_special_tokens=True)


@torch.inference_mode()
def verify_alpha_zero_logits(model, adapter: T5CADAdapter, article: str) -> None:
    prefix = torch.tensor([[adapter.decoder_start_token_id]], device=adapter.device)
    direct = model(**adapter.encode_input(article), decoder_input_ids=prefix,
                   use_cache=False, return_dict=True).logits[:, -1, :]
    contextual, prior = adapter.prepare(article)(prefix), adapter.prepare(None)(prefix)
    torch.testing.assert_close(contextual, direct, rtol=0, atol=0)
    torch.testing.assert_close(combine_logits(contextual, prior, 0.0), direct, rtol=0, atol=0)


@torch.inference_mode()
def run_preflight(config: dict, archive: Path, pilot_dir: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "preflight.json"
    report = {"status": "RUNNING", "comparisons": []}
    write_json(path, report)
    try:
        prepare_gpu(config)
        rows, baseline, audit = load_pilot(config["dataset"], pilot_dir)
        report["identity"] = run_identity(config, audit)
        with load_checkpoint(config, archive) as (model, tokenizer):
            adapter = build_adapter(config, model, tokenizer)
            max_input = adapter.max_input_tokens
            lengths = input_lengths(tokenizer, rows)
            chosen = select_preflight(rows, lengths, max_input, config["preflight"]["rows_per_truncation_group"])
            prior = adapter.encode_input(None)
            if prior["input_ids"].tolist() != [[adapter.eos_token_id]] or prior["attention_mask"].tolist() != [[1]]:
                raise RuntimeError("Expected EOS-only input with attention mask [1] for mT5")
            width = config["generation"]["beam_size"]
            trace_k = config["preflight"]["trace_top_k"]
            verify_alpha_zero_logits(model, adapter, chosen[0]["text"])
            report["alpha_zero_logits_exact"] = True
            reference_configs = {w: baseline_config(config, w) for w in (1, width)}
            for row in chosen:
                sample_id = row["id"]
                for w, generation in reference_configs.items():
                    expected_ids = model.generate(**adapter.encode_input(row["text"]),
                                                  generation_config=generation)[0].tolist()
                    got = decode(adapter, row["text"], cad_config(config, 0.0, width=w))
                    prediction = decode_text(tokenizer, got.token_ids)
                    matched = list(got.token_ids) == expected_ids
                    frozen_matches = w != width or prediction == baseline[sample_id]["prediction"]
                    report["comparisons"].append({
                        "id": sample_id, "beam_size": w, "truncated": lengths[sample_id] > max_input,
                        "token_ids_match": matched, "frozen_v4_title_matches": frozen_matches if w == width else None,
                        "nonempty": bool(prediction.strip()), "custom_token_ids": list(got.token_ids),
                        "hf_token_ids": expected_ids,
                    })
                    print(f"{sample_id} beam={w} token_ids_match={matched}")
            if not all(c["token_ids_match"] and c["nonempty"] and c["frozen_v4_title_matches"] is not False
                       for c in report["comparisons"]):
                raise RuntimeError("A preflight comparison failed. See preflight.json.")
            for method, alpha in config["pilot_alpha"].items():
                if method == "CAD0":
                    continue
                smoke_config = cad_config(config, alpha, trace=trace_k)
                smoke = decode(adapter, chosen[0]["text"], smoke_config)
                if (not decode_text(tokenizer, smoke.token_ids).strip()
                        or [entry.token_id for entry in smoke.trace] != list(smoke.token_ids[1:])
                        or not math.isclose(sum(entry.cad_logprob for entry in smoke.trace),
                                            smoke.cumulative_logprob, rel_tol=1e-5, abs_tol=1e-5)):
                    raise RuntimeError(f"{method} positive-alpha smoke check failed")
                if method == "CAD2" and smoke != decode(adapter, chosen[0]["text"], smoke_config):
                    raise RuntimeError("CAD2 output or trace changed on repeat decoding")
                report.setdefault("positive_alpha_smoke", {})[method] = {
                    "id": chosen[0]["id"], "prediction": decode_text(tokenizer, smoke.token_ids),
                    "result": asdict(smoke),
                }
        report["status"] = "PASS"
    except Exception as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(path, report)
    return report


def load_progress(path: Path, rows: list[dict], method: str, alpha: float) -> list[dict]:
    if not path.exists():
        return []
    progress = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = [(row["id"], row["summary"], row["source"]) for row in rows[:len(progress)]]
    actual = [(row["id"], row["reference"], row["source"]) for row in progress]
    if (expected != actual or any(row["method"] != method or row["alpha"] != alpha
                                  or row["split"] != "validation" for row in progress)):
        raise ValueError(f"Invalid pilot resume data in {path.name}")
    return progress


@torch.inference_mode()
def run_pilot(config: dict, archive: Path, pilot_dir: Path, output: Path, preflight: Path) -> dict:
    prepare_gpu(config)
    rows, baseline, audit = load_pilot(config["dataset"], pilot_dir)
    identity = run_identity(config, audit)
    preflight_result = json.loads(preflight.read_text(encoding="utf-8"))
    if preflight_result["status"] != "PASS" or preflight_result["identity"] != identity:
        raise ValueError("Pilot requires a PASS from preflight with the same code, data and GPU runtime")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "pilot_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity:
            raise ValueError("The existing pilot output uses a different configuration or runtime")
    else:
        manifest = {"status": "RUNNING", "identity": identity, "methods": {},
                    "preflight_sha256": file_sha256(preflight)}
        write_json(manifest_path, manifest)
    with load_checkpoint(config, archive) as (model, tokenizer):
        adapter = build_adapter(config, model, tokenizer)
        lengths = input_lengths(tokenizer, rows)
        flags = ["id,truncated,input_tokens"] + [
            f"{r['id']},{str(lengths[r['id']] > adapter.max_input_tokens).lower()},{lengths[r['id']]}" for r in rows
        ]
        write_text(output / "truncation.csv", "\n".join(flags) + "\n")
        for method, alpha in config["pilot_alpha"].items():
            final = output / f"predictions_val_{method}.jsonl"
            partial = output / f".{method}.partial.jsonl"
            progress = load_progress(final if final.exists() else partial, rows, method, alpha)
            if final.exists() and len(progress) != len(rows):
                raise ValueError(f"Incomplete published file: {final.name}")
            if method == "CAD0" and any(r["prediction"] != baseline[r["id"]]["prediction"] for r in progress):
                raise ValueError("Existing CAD0 predictions do not match the frozen pilot baseline")
            settings = cad_config(config, alpha)
            remaining = rows[len(progress):]
            if remaining:
                for row in rows[:config["preflight"]["warmup_samples"]]:
                    decode_text(tokenizer, decode(adapter, row["text"], settings).token_ids)
            for row in remaining:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                result = decode(adapter, row["text"], settings)
                prediction = decode_text(tokenizer, result.token_ids)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - started) * 1000
                sample_id = row["id"]
                if method == "CAD0" and prediction != baseline[sample_id]["prediction"]:
                    write_json(output / "cad0_mismatch.json", {
                        "id": sample_id, "custom_prediction": prediction,
                        "frozen_prediction": baseline[sample_id]["prediction"],
                        "custom_token_ids": result.token_ids,
                    })
                    raise RuntimeError(f"CAD0 differs from the frozen Beam 3 title for {sample_id}")
                progress.append({
                    "id": sample_id, "reference": row["summary"], "source": row["source"],
                    "prediction": prediction, "model": "mt5", "method": method, "alpha": alpha,
                    "split": "validation", "token_ids": result.token_ids,
                    "generated_tokens": sum(t not in {model.config.pad_token_id, adapter.eos_token_id}
                                            for t in result.token_ids[1:]),
                    "hit_max_len": result.stop_reason == "max_new_tokens",
                    "stop_reason": result.stop_reason, "sequence_score": result.sequence_score,
                    "inference_time_ms": elapsed, "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
                })
                if len(progress) % 5 == 0 or len(progress) == len(rows):
                    write_jsonl(partial, progress)
                    print(f"{method} {len(progress)}/{len(rows)}")
            if not final.exists():
                partial.replace(final)
            latency = [r["inference_time_ms"] for r in progress]
            manifest["methods"][method] = {
                "alpha": alpha, "rows": len(progress), "predictions_sha256": file_sha256(final),
                "empty_predictions": sum(not r["prediction"].strip() for r in progress),
                "hit_max_len": sum(r["hit_max_len"] for r in progress),
                "mean_inference_time_ms": statistics.mean(latency),
                "median_inference_time_ms": statistics.median(latency),
                "peak_allocated_mb": max(r["peak_allocated_mb"] for r in progress),
            }
            write_json(manifest_path, manifest)
    manifest["status"] = "COMPLETE"
    write_json(manifest_path, manifest)
    return manifest
