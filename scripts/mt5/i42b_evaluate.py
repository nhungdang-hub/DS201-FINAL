"""Score aligned pilot predictions using the unmodified group scorer."""

from collections import Counter
from importlib.util import spec_from_file_location, module_from_spec
import math
from pathlib import Path
import re
import statistics

import numpy as np


PAIRS = (
    ("baseline", "G01"), ("baseline", "G02"), ("baseline", "G03"),
    ("baseline", "G04"), ("baseline", "G05"),
    ("CAD1", "G03"), ("CAD1", "G04"), ("CAD2", "G05"),
    ("G01", "G02"), ("G01", "G03"), ("G03", "G04"), ("G02", "G04"), ("G02", "G05"),
)
SENTINEL_TEXT = re.compile(r"<extra_id_\d+>", re.I)


def load_group_metrics(directory: Path):
    spec = spec_from_file_location("ds201_group_metrics", directory / "metrics.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quality_counts(rows, tokens, sentinel_ids):
    counts = Counter()
    generated = 0
    raw_rows = 0
    for row in rows:
        words = tokens(row["prediction"])
        trigrams = list(zip(words, words[1:], words[2:]))
        counts["repeated_trigram_rows"] += len(trigrams) != len(set(trigrams))
        counts["rendered_sentinel_rows"] += bool(SENTINEL_TEXT.search(row["prediction"]))
        counts["hit_max_rows"] += row["hit_max_len"]
        counts["empty_rows"] += not row["prediction"].strip()
        if "token_ids" in row:
            raw_rows += 1
            ids = row["token_ids"][1:]
            occurrences = sum(i in sentinel_ids for i in ids)
            counts["raw_sentinel_rows"] += bool(occurrences)
            counts["raw_sentinel_tokens"] += occurrences
            generated += len(ids)
    report = {key: {"count": counts[key], "rate": counts[key] / len(rows)}
              for key in ("repeated_trigram_rows", "rendered_sentinel_rows", "hit_max_rows", "empty_rows")}
    report["raw_sentinels"] = (None if not raw_rows else {
        "rows_with_sentinel": counts["raw_sentinel_rows"],
        "row_rate": counts["raw_sentinel_rows"] / raw_rows,
        "rows_with_raw_ids": raw_rows, "token_count": counts["raw_sentinel_tokens"],
        "token_rate": counts["raw_sentinel_tokens"] / generated if generated else None,
        "generated_tokens_including_eos": generated,
    })
    return report


def evaluate(predictions: dict, ordered_ids: list[str], truncated: set[str], evaluator_dir: Path,
             sentinel_ids: set[int], bootstrap: dict, primary_threshold: float):
    metrics = load_group_metrics(evaluator_dir)
    frozen = predictions["baseline"]
    blocks = {
        "all": ordered_ids, "truncated": [i for i in ordered_ids if i in truncated],
        "not_truncated": [i for i in ordered_ids if i not in truncated],
    }
    scores, summary = {}, {}
    for name, rows in predictions.items():
        if [r["id"] for r in rows] != ordered_ids:
            raise ValueError(f"ID/order mismatch for {name}")
        if any((a["reference"], a["source"]) != (b["reference"], b["source"])
               for a, b in zip(rows, frozen, strict=True)):
            raise ValueError(f"Reference/source mismatch for {name}")
        scores[name] = metrics.score_rows(rows)
        summary[name] = quality_counts(rows, metrics.tokens, sentinel_ids)
        summary[name]["rouge"] = {
            label: {key: 100 * statistics.mean(scores[name][i][key] for i in ids)
                    for key in ("rouge1", "rouge2", "rougeL")}
            for label, ids in blocks.items() if ids
        }
        times = [r["inference_time_ms"] for r in rows]
        vram = [r["peak_allocated_mb"] for r in rows if "peak_allocated_mb" in r]
        if any(not math.isfinite(v) or v < 0 for v in (*times, *vram)):
            raise ValueError(f"Invalid timing or allocation for {name}")
        summary[name]["performance"] = {
            "mean_ms": statistics.mean(times), "median_ms": statistics.median(times),
            "peak_allocated_mb": max(vram) if vram else None,
            "provenance": "I42C runtime" if name.startswith("G") else "historical I42 inputs",
        }

    comparisons = {}
    for base, new in PAIRS:
        groups = {}
        for label, ids in blocks.items():
            if not ids:
                continue
            deltas = np.array([100 * (scores[new][i]["rougeL"] - scores[base][i]["rougeL"]) for i in ids])
            mean, low, high = metrics.bootstrap(deltas, n_iter=bootstrap["iterations"], seed=bootstrap["seed"])
            groups[label] = {"n": len(ids), "delta_rougeL": mean, "ci95": [low, high]}
        comparisons[f"{new}_vs_{base}"] = groups
    needs_confirmation = [
        method for method in ("G01", "G02", "G03", "G04", "G05")
        if comparisons[f"{method}_vs_baseline"]["all"]["delta_rougeL"] >= primary_threshold
        and comparisons[f"{method}_vs_baseline"]["all"]["ci95"][0] > 0
    ]
    return {"bootstrap": bootstrap, "primary_rougeL_threshold": primary_threshold,
            "methods": summary, "paired_comparisons": comparisons, "factuality": "pending common rubric",
            "bertscore": "pending common evaluator",
            "candidates_for_validation_excluding_pilot_ids": needs_confirmation}
