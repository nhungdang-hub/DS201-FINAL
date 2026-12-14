"""Recheck I31 validation and I30 benchmark evidence from the private unified ZIP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from models.mt5.group_evaluate import EXPECTED_N, score_file

REPORTS = Path(__file__).resolve().parents[2] / "reports/mt5/experiments"
ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")
SEEDS = (42, 43, 44)
LENGTHS = (512, 768, 1024)
SELECTED = "length_768_seed_42"
BENCHMARK = f"benchmark/{SELECTED}"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def csv_rows(raw):
    return list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))


def json_lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def verify_manifest(archive):
    lines = archive.read("SHA256SUMS.txt").decode().splitlines()
    entries = dict((name, sha) for sha, name in (line.split("  ", 1) for line in lines))
    names = archive.namelist()
    check(len(names) == len(set(names)), "Duplicate ZIP members")
    check(len(entries) == len(lines) and entries.keys() == set(names) - {"SHA256SUMS.txt"},
          "ZIP manifest coverage differs")
    for name, sha in entries.items():
        check(checksum(archive.read(name)) == sha, f"ZIP member SHA256 differs: {name}")
    return len(entries)


def verify_scores(archive, directory):
    table = {row["run"]: row for row in csv_rows(archive.read("beam4_scores.csv"))}
    scores_by_run = {}
    common = None
    for length in LENGTHS:
        for seed in SEEDS:
            run = f"length_{length}_seed_{seed}"
            raw = archive.read(f"validation/{run}/predictions.jsonl")
            report = json.loads(archive.read(f"benchmark/{run}/generation_report.json"))
            check(report["prediction_sha256"] == checksum(raw), f"Prediction hash differs: {run}")
            check(report["checkpoint_sha256"] == table[run]["checkpoint_sha256"],
                  f"Checkpoint hash metadata differs: {run}")
            check(report["split"] == "validation" and report["test_evaluated"] is False
                  and report["records"] == EXPECTED_N and report["num_beams"] == 4,
                  f"Validation protocol differs: {run}")
            rows = json_lines(raw)
            identity = {r["id"]: (r["reference"], r["source"]) for r in rows}
            check(len(rows) == len(identity) == EXPECTED_N and (common is None or common == identity),
                  f"Validation IDs, references or sources differ: {run}")
            common = identity
            path = directory / "predictions.jsonl"
            path.write_bytes(raw)
            scores = score_file(path)
            metrics = [100 * np.mean([row[key] for row in scores.values()]) for key in ROUGE_KEYS]
            check(np.allclose(metrics, [float(table[run][key]) for key in ROUGE_KEYS],
                              rtol=0, atol=1e-9), f"ROUGE differs: {run}")
            scores_by_run[length, seed] = scores
    check(sum(row["predictions_included"] == "False" for row in table.values()) == 3,
          "Expected three rows backed by historical summaries")
    return scores_by_run, common


def verify_bootstrap(archive, scores, identity):
    ids = sorted(identity, key=str)
    data = {pair: np.array([rows[key]["rougeL"] for key in ids])
            for pair, rows in scores.items()}

    def compare(row, delta, iterations, seed):
        rng = np.random.default_rng(seed)
        samples = [rng.choice(delta, size=len(delta), replace=True).mean()
                   for _ in range(iterations)]
        percentiles = [2.5, 97.5, 5, 95] if "ci90_low" in row else [2.5, 97.5]
        fields = ["delta", "ci95_low", "ci95_high", "ci90_low", "ci90_high"]
        measured = [delta.mean(), *np.percentile(samples, percentiles)]
        check(np.allclose(measured, [float(row[key]) for key in fields[:len(measured)]],
                          rtol=0, atol=1e-9), f"Bootstrap differs: {row}")

    def deltas(row):
        a, b = int(row["A"]), int(row["B"])
        return 100 * np.stack([data[b, seed] - data[a, seed] for seed in SEEDS])

    paired = csv_rows(archive.read("analysis/paired_bootstrap.csv"))
    for row in paired:
        delta = deltas(row)
        values = delta.mean(axis=0) if row["seed"] == "mean_fixed_seeds" else delta[SEEDS.index(int(row["seed"]))]
        compare(row, values, int(row["replicates"]), int(row["bootstrap_seed"]))

    lengths = {row["id"]: row["length_group"] for row in csv_rows(
        (REPORTS / "length_analysis/article_lengths.csv").read_bytes()
    )}
    group_columns = {"length_group": lengths, "source": {i: identity[i][1] for i in ids}}
    strata = csv_rows(archive.read("analysis/stratified_bootstrap.csv"))
    for row in strata:
        group = group_columns[row["group_type"]]
        mask = np.array([group[i] == row["group"] for i in ids])
        check(mask.sum() == int(row["n"]), f"Stratum size differs: {row}")
        compare(row, deltas(row).mean(axis=0)[mask], 10_000, 42)
    return len(paired), len(strata)


def verify_benchmark(archive):
    manifest = json.loads(archive.read("benchmark_input_manifest.json"))
    raw = archive.read("benchmark_input.jsonl")
    check(checksum(raw) == manifest["sha256"], "Benchmark input SHA256 differs")
    inputs = json_lines(raw)
    output = json_lines(archive.read(f"{BENCHMARK}/predictions.jsonl"))
    validation = {r["id"]: r for r in json_lines(
        archive.read(f"validation/{SELECTED}/predictions.jsonl")
    )}
    summary, = json.loads(archive.read("benchmark_summary.json"))
    warmup, measured = manifest["warmup"], manifest["measured"]
    check((warmup, measured) == (20, 500) and len(set(manifest["ordered_ids"])) == 520,
          "Benchmark sample protocol differs")
    check([r["id"] for r in inputs] == manifest["ordered_ids"] and len(output) == 520,
          "Benchmark input ID order or output size differs")
    for i, (source, prediction) in enumerate(zip(inputs, output, strict=True)):
        prior = validation[source["id"]]
        check(prediction["id"] == source["id"] and prediction["source"] == source["source"] == prior["source"]
              and prediction["reference"] == source["summary"] == prior["reference"]
              and prediction["prediction"] == prior["prediction"]
              and prediction["matches_i29_prediction"] is True
              and prediction["warmup"] is (i < warmup), f"Benchmark alignment differs at row {i}")
    check(summary["stored_predictions_matches"] == 520 and summary["test_evaluated"] is False
          and summary["benchmark_input_sha256"] == manifest["sha256"],
          "Benchmark summary provenance differs")
    peak = json.loads(archive.read(f"{BENCHMARK}/peak.json"))
    check(all(summary[key] == value for key, value in peak.items()), "Benchmark peak metadata differs")
    timing = {}
    for column, names in (
        ("inference_time_ms", ("latency_mean_ms", "latency_median_ms", "latency_p95_ms")),
        ("end_to_end_ms", ("end_to_end_mean_ms", "end_to_end_median_ms", "end_to_end_p95_ms")),
    ):
        values = [row[column] for row in output[warmup:]]
        observed = [np.mean(values), np.median(values), np.percentile(values, 95)]
        check(np.allclose(observed, [summary[key] for key in names], rtol=0, atol=1e-9),
              f"Benchmark timing differs: {column}")
        timing.update({key: float(value) for key, value in zip(names, observed, strict=True)})
    return {"matches": len(output), "warmup": warmup, "measured": measured, **timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Private tv2_unified_results_light_FINAL.zip")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive, TemporaryDirectory(prefix="mt5-i31-") as tmp:
        members = verify_manifest(archive)
        scores, identity = verify_scores(archive, Path(tmp))
        paired, strata = verify_bootstrap(archive, scores, identity)
        print(json.dumps(dict(manifest_members=members, validation_runs=len(scores),
                              validation_predictions=len(scores) * len(identity), validation_ids=len(identity),
                              paired_bootstrap_rows=paired, stratified_bootstrap_rows=strata,
                              benchmark=verify_benchmark(archive)), indent=2))


if __name__ == "__main__":
    main()
