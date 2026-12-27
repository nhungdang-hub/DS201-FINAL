"""Validation-only checkpoint diagnostics and guarded pilot."""

from dataclasses import asdict
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import yaml

from methods.contrastive_decoding.validation import file_sha256, load_pilot
from methods.contrastive_decoding_v2 import CADConfig, decode, t5_vocabulary
from methods.contrastive_decoding_v2.decoder import make_scorer
from scripts.mt5 import i39_cad as i39
from scripts.mt5.i42b_evaluate import evaluate


def read_settings(root: Path = i39.ROOT) -> dict:
    return yaml.safe_load((root / "configs/mt5/guarded_cad_pilot.yaml").read_text(encoding="utf-8"))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_inputs(config: dict, pilot_dir: Path, historical: Path):
    rows, baseline, audit = load_pilot(config["dataset"], pilot_dir)
    i42 = read_json(historical / "pilot/pilot_manifest.json")
    prior_pass = read_json(historical / "preflight/preflight.json")
    prior_identity = i42["identity"]
    if (i42["status"] != "COMPLETE" or prior_pass["status"] != "PASS"
            or prior_identity["config"] != config or prior_pass["identity"] != prior_identity
            or i42["preflight_sha256"] != file_sha256(historical / "preflight/preflight.json")
            or prior_identity["dataset_audit"] != audit):
        raise ValueError("I42 controls do not match the frozen checkpoint/configuration and data")
    for rel in ("pilot_ids.json", "baseline_pilot.jsonl", "evaluation/compare.py", "evaluation/metrics.py"):
        if file_sha256(pilot_dir / rel) != file_sha256(historical / rel):
            raise ValueError(f"I42 and I43 pilot inputs differ: {rel}")
    by_method = {}
    ids = [row["id"] for row in rows]
    for method, alpha in config["pilot_alpha"].items():
        path = historical / f"pilot/predictions_val_{method}.jsonl"
        if i42["methods"][method]["predictions_sha256"] != file_sha256(path):
            raise ValueError(f"Prediction hash mismatch for {method}")
        records = read_jsonl(path)
        if ([r["id"] for r in records] != ids
                or any(r["method"] != method or r["alpha"] != alpha or r["split"] != "validation"
                       or r["reference"] != row["summary"] or r["source"] != row["source"]
                       for r, row in zip(records, rows, strict=True))):
            raise ValueError(f"Prediction alignment mismatch for {method}")
        by_method[method] = {r["id"]: r for r in records}
    if any(by_method["CAD0"][i]["prediction"] != baseline[i]["prediction"] for i in ids):
        raise ValueError("Historical CAD0 differs from frozen baseline")
    return rows, baseline, audit, i42, prior_pass, by_method


def identity(config, settings, audit, historical_manifest, pilot_dir):
    paths = sorted((i39.ROOT / "methods/contrastive_decoding_v2").glob("*.py"))
    paths += [Path(__file__), Path(__file__).with_name("i42b_evaluate.py")]
    digest = hashlib.sha256("\n".join(f"{p.name}:{file_sha256(p)}" for p in paths).encode()).hexdigest()
    return {
        "vanilla": i39.run_identity(config, audit), "guarded_code_sha256": digest,
        "settings": settings, "historical_runtime": historical_manifest["identity"]["runtime"],
        "historical_prediction_sha256": {
            m: s["predictions_sha256"] for m, s in historical_manifest["methods"].items()
        },
        "official_evaluator_sha256": {
            n: file_sha256(pilot_dir / "evaluation" / n) for n in ("compare.py", "metrics.py")
        },
    }


def guarded_config(config, settings, condition: dict, *, trace=None) -> CADConfig:
    base = i39.cad_config(config, condition["alpha"], trace=trace)
    return CADConfig(**asdict(base), legal_mask=condition["legal_mask"],
                     plausibility_beta=condition["plausibility_beta"], suppress_unk=settings["suppress_unk"])


def assert_legal(result, vocabulary, config):
    forbidden = set(vocabulary.sentinel_ids) | set(vocabulary.unsupported_ids)
    forbidden.add(vocabulary.pad_id)
    if config.suppress_unk:
        forbidden.add(vocabulary.unk_id)
    forbidden.discard(vocabulary.eos_id)
    if forbidden.intersection(result.token_ids[1:]):
        raise RuntimeError("Guarded result contains a suppressed token ID")
    ids = result.token_ids[1:]
    if (result.stop_reason == "eos" and (ids[-1] != vocabulary.eos_id or ids.count(vocabulary.eos_id) != 1)
            or result.stop_reason == "max_new_tokens"
            and (len(ids) != config.max_new_tokens or vocabulary.eos_id in ids)):
        raise RuntimeError("Unexpected EOS or max_new_tokens finalization")


def replay(adapter, vocabulary, row, case, historical_row, config, settings):
    step, token = case["step"], case["token"]
    tokens = historical_row["token_ids"]
    if tokens[step] != token:
        raise ValueError(f"Diagnostic token no longer matches I42 for {row['id']}")
    prefix = torch.tensor([tokens[:step]], device=adapter.device)
    base = i39.cad_config(config, historical_row["alpha"], trace=5)
    observations = {}
    for name, on, beta in (("vanilla", False, None), ("legal_only", True, None),
                           ("plausibility_only", False, .1), ("both", True, .1)):
        cfg = CADConfig(**asdict(base), legal_mask=on, plausibility_beta=beta,
                        suppress_unk=settings["suppress_unk"], trace_watch_ids=(token,))
        scores = make_scorer(adapter, row["text"], cfg, vocabulary)(prefix)
        choice = scores.logits.argmax(dim=-1)
        trace = scores.selected(step, torch.zeros_like(choice), choice, scores.cad[0, choice], 5)[0]
        watched = next(x for x in trace.candidates if x.token_id == token)
        if token in vocabulary.sentinel_ids and on and watched.kept:
            raise RuntimeError("Known sentinel survives the legal mask")
        observations[name] = {
            "watched": asdict(watched), "top_guarded": trace.top_cad,
            "top_context_ids": trace.top_context_ids, "top_fused_ids": trace.top_fused_ids,
            "candidate_count": trace.candidate_count, "plausible_before_fallback": trace.plausible_before_fallback,
            "fallback_used": trace.fallback_used, "context_threshold_logit": trace.context_threshold_logit,
            "context_logprob_gap_to_top": scores.context[0, token].item() - scores.context.max().item(),
            "fused_rank_using_strictly_greater": 1 + (scores.fused_logits > scores.fused_logits[0, token]).sum().item(),
            "fused_logit_residual_fp32": watched.fused_logit - (
                (1 + historical_row["alpha"]) * watched.context_logit
                - historical_row["alpha"] * watched.no_context_logit
            ),
            "contrastive_adjustment_relative_to_context_logprob":
                historical_row["alpha"] * (watched.context_logprob - watched.no_context_logprob),
        }
    return {"case": case, "historical_alpha": historical_row["alpha"],
            "fixed_prefix_ids": list(tokens[:step]), "observations": observations}


@torch.inference_mode()
def run_preflight(config, settings, checkpoint: Path, pilot_dir: Path, historical: Path, output: Path):
    i39.prepare_gpu(config)
    rows, baseline, audit, old, prior_pass, history = load_inputs(config, pilot_dir, historical)
    provenance = identity(config, settings, audit, old, pilot_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "guarded_preflight.json"
    report = read_json(path) if path.exists() else {
        "identity": provenance, "baseline_pairs": {}, "diagnostics": {}, "guarded_smoke": {}
    }
    if report["identity"] != provenance:
        raise ValueError("Preflight resume requires the same code, runtime and inputs")
    report["status"] = "RUNNING"
    report.pop("error", None)
    i39.write_json(path, report)
    try:
        with i39.load_checkpoint(config, checkpoint) as (model, tokenizer):
            adapter = i39.build_adapter(config, model, tokenizer)
            vocabulary = t5_vocabulary(adapter)
            if len(vocabulary.sentinel_ids) != 100 or len(vocabulary.unsupported_ids) != 12:
                raise RuntimeError("Unexpected I29 sentinel or padded model vocabulary")
            report["legal_vocabulary"] = asdict(vocabulary)
            by_id = {r["id"]: r for r in rows}
            first = by_id[prior_pass["comparisons"][0]["id"]]
            i39.verify_alpha_zero_logits(model, adapter, first["text"])
            report["no_guard_alpha_zero_logits_exact"] = True
            for pair in prior_pass["comparisons"]:
                sample_id, width = pair["id"], pair["beam_size"]
                key = f"{sample_id}/{width}"
                if key in report["baseline_pairs"]:
                    continue
                article = by_id[sample_id]["text"]
                vanilla = CADConfig(**asdict(i39.cad_config(config, 0., width=width)))
                actual = decode(adapter, article, vanilla)
                native = model.generate(**adapter.encode_input(article),
                                        generation_config=i39.baseline_config(config, width))[0].tolist()
                if (list(actual.token_ids) != native or native != pair["hf_token_ids"]
                        or width == config["generation"]["beam_size"]
                        and i39.decode_text(tokenizer, actual.token_ids) != baseline[sample_id]["prediction"]):
                    raise RuntimeError(f"Guards-off alpha-zero mismatch for {key}")
                report["baseline_pairs"][key] = {"token_ids": native, "match": True}
                i39.write_json(path, report)
                print(f"vanilla {key} token IDs match")
            for case in settings["diagnostic_cases"]:
                sample_id, method = case["id"], case["method"]
                key = f"{method}/{sample_id}/{case['step']}"
                if key not in report["diagnostics"]:
                    report["diagnostics"][key] = replay(
                        adapter, vocabulary, by_id[sample_id], case, history[method][sample_id], config, settings,
                    )
                    i39.write_json(path, report)
                    print(f"diagnostic {key}")
            smoke_ids = {}
            for pair in prior_pass["comparisons"]:
                smoke_ids.setdefault(pair["truncated"], pair["id"])
            for method, condition in settings["pilot"].items():
                cfg = guarded_config(config, settings, condition, trace=2)
                for sample_id in smoke_ids.values():
                    key = f"{method}/{sample_id}"
                    if key in report["guarded_smoke"]:
                        continue
                    article = by_id[sample_id]["text"]
                    got = decode(adapter, article, cfg, vocabulary=vocabulary)
                    assert_legal(got, vocabulary, cfg)
                    prediction = i39.decode_text(tokenizer, got.token_ids)
                    if not prediction.strip() or list(got.token_ids[1:]) != [t.token_id for t in got.trace]:
                        raise RuntimeError(f"Invalid guarded output or trace for {key}")
                    if method == "G04" and got != decode(adapter, article, cfg, vocabulary=vocabulary):
                        raise RuntimeError(f"Guarded repeat was not deterministic for {key}")
                    report["guarded_smoke"][key] = {"prediction": prediction, "result": asdict(got)}
                    i39.write_json(path, report)
                    print(f"guarded {key} passed")
        report["status"] = "PASS"
    except Exception as error:
        report.update(status="FAIL", error=str(error))
        raise
    finally:
        i39.write_json(path, report)
    return path


def validate_progress(records, rows, method, condition, limit):
    if len(records) > len(rows):
        raise ValueError(f"Too many saved rows for {method}")
    for actual, expected in zip(records, rows[:len(records)], strict=True):
        target = (expected["id"], expected["summary"], expected["source"], method, "validation")
        observed = tuple(actual[k] for k in ("id", "reference", "source", "method", "split"))
        if (observed != target or any(actual[k] != v for k, v in condition.items())
                or not 1 <= len(actual["token_ids"]) - 1 <= limit):
            raise ValueError(f"Invalid saved progress for {method} at {expected['id']}")


def export_results(output: Path, preflight: Path, members: list[Path]) -> Path:
    archive = output / "TV2_I42C_GUARDED_CAD_PILOT_RESULTS.zip"
    temporary = archive.with_suffix(".zip.tmp")
    entries = {p.name: p for p in [*members, preflight]}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as result:
        for name, source in entries.items():
            result.write(source, name)
        result.writestr("SHA256SUMS.txt", "".join(f"{file_sha256(p)}  {n}\n" for n, p in sorted(entries.items())))
    with ZipFile(temporary) as result:
        if result.testzip() is not None:
            raise RuntimeError("Exported result ZIP failed CRC validation")
    temporary.replace(archive)
    return archive


@torch.inference_mode()
def run_pilot(config, settings, checkpoint: Path, pilot_dir: Path, historical: Path,
              output: Path, preflight: Path):
    i39.prepare_gpu(config)
    rows, baseline, audit, old, _, history = load_inputs(config, pilot_dir, historical)
    provenance = identity(config, settings, audit, old, pilot_dir)
    passed = read_json(preflight)
    if (passed["status"] != "PASS" or passed["identity"] != provenance
            or len(passed["baseline_pairs"]) != 24 or not passed.get("no_guard_alpha_zero_logits_exact")
            or len(passed["diagnostics"]) != len(settings["diagnostic_cases"])
            or len(passed["guarded_smoke"]) != 2 * len(settings["pilot"])):
        raise ValueError("I42C requires a complete preflight PASS for this runtime and input set")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "pilot_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {
        "identity": provenance, "preflight_sha256": file_sha256(preflight), "methods": {},
    }
    if manifest["identity"] != provenance or manifest["preflight_sha256"] != file_sha256(preflight):
        raise ValueError("Pilot resume requires the same inputs, GPU runtime and passing preflight file")
    manifest["status"] = "RUNNING"
    i39.write_json(manifest_path, manifest)
    ids = [r["id"] for r in rows]
    predictions = {"baseline": [baseline[i] for i in ids],
                   **{m: [history[m][i] for i in ids] for m in ("CAD1", "CAD2")}}
    files = []
    with i39.load_checkpoint(config, checkpoint) as (model, tokenizer):
        adapter = i39.build_adapter(config, model, tokenizer)
        vocabulary = t5_vocabulary(adapter)
        lengths = i39.input_lengths(tokenizer, rows)
        truncated = {i for i in ids if lengths[i] > adapter.max_input_tokens}
        with (historical / "pilot/truncation.csv").open(encoding="utf-8") as stream:
            saved_lengths = [(r["id"], int(r["input_tokens"]), r["truncated"].lower() == "true")
                             for r in csv.DictReader(stream)]
        if saved_lengths != [(i, lengths[i], i in truncated) for i in ids]:
            raise ValueError("Token lengths or truncation differ from I42")
        flags = output / "truncation.csv"
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(("id", "input_tokens", "truncated"))
        writer.writerows((i, lengths[i], str(i in truncated).lower()) for i in ids)
        i39.write_text(flags, buffer.getvalue())
        files.append(flags)
        for method, condition in settings["pilot"].items():
            cfg = guarded_config(config, settings, condition)
            final = output / f"predictions_val_{method}.jsonl"
            partial = output / f".{method}.partial.jsonl"
            records = read_jsonl(final if final.exists() else partial) if final.exists() or partial.exists() else []
            validate_progress(records, rows, method, condition, cfg.max_new_tokens)
            registered = manifest["methods"].get(method)
            if final.exists() and (len(records) != len(rows) or registered is not None
                                   and registered["predictions_sha256"] != file_sha256(final)):
                raise ValueError(f"Invalid published predictions for {method}")
            remaining = rows[len(records):]
            if remaining:
                for row in rows[:config["preflight"]["warmup_samples"]]:
                    warm = decode(adapter, row["text"], cfg, vocabulary=vocabulary)
                    i39.decode_text(tokenizer, warm.token_ids)
            for row in remaining:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = decode(adapter, row["text"], cfg, vocabulary=vocabulary)
                prediction = i39.decode_text(tokenizer, result.token_ids)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000
                assert_legal(result, vocabulary, cfg)
                records.append({
                    "id": row["id"], "source": row["source"], "reference": row["summary"],
                    "prediction": prediction, "model": "mt5", "split": "validation", "method": method, **condition,
                    "token_ids": result.token_ids, "stop_reason": result.stop_reason,
                    "hit_max_len": result.stop_reason == "max_new_tokens", "sequence_score": result.sequence_score,
                    "generated_tokens": sum(t not in {model.config.pad_token_id, adapter.eos_token_id}
                                            for t in result.token_ids[1:]),
                    "inference_time_ms": elapsed_ms, "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
                })
                if len(records) % settings["save_every"] == 0 or len(records) == len(rows):
                    i39.write_jsonl(partial, records)
                    print(f"{method} {len(records)}/{len(rows)}")
            if not final.exists():
                partial.replace(final)
            predictions[method] = records
            files.append(final)
            manifest["methods"][method] = {
                "rows": len(records), "condition": condition, "predictions_sha256": file_sha256(final),
            }
            i39.write_json(manifest_path, manifest)
    report = evaluate(predictions, ids, truncated, pilot_dir / "evaluation", set(vocabulary.sentinel_ids),
                      settings["bootstrap"], settings["primary_rouge_l_threshold"])
    metrics_path = output / "pilot_metrics.json"
    i39.write_json(metrics_path, report)
    manifest.update(status="COMPLETE", metrics_sha256=file_sha256(metrics_path))
    i39.write_json(manifest_path, manifest)
    return export_results(output, preflight, [*files, metrics_path, manifest_path, pilot_dir / "pilot_ids.json"])
