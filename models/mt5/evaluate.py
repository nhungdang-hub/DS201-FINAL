"""Validation by default; test requires explicit final evaluation acknowledgement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile

from .inference import HeadlineGenerator
from .metrics import rouge_scores
from .offline import deployment, digest, json_text, local_dataset
from .utils import BEAM_COUNTS, environment, subset, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", type=Path, help="Checkpoint-bound inference profile")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-beams", type=int, choices=BEAM_COUNTS,
                        help="Override decoding (default: profile, or 1 without a profile)")
    parser.add_argument("--metric", choices=["legacy", "group"],
                        help="ROUGE protocol (default: group with a profile, otherwise legacy)")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--offline-input", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    args = parser.parse_args()
    if args.split == "test" and (not args.final_test or args.max_samples is not None):
        parser.error("Test only after freezing settings, using all test records")
    if args.batch_size < 1:
        parser.error("positive batch size required")
    if args.offline_input:
        if args.split != "validation":
            parser.error("I06 offline evaluation is limited to validation")
        bundle, identity = deployment(args.offline_input)
        dataset = local_dataset(bundle / "dataset", identity["dataset"]["splits"])
    else:
        from datasets import load_dataset

        from .data import DATASET_ID, REVISION

        dataset = {args.split: load_dataset(DATASET_ID, revision=REVISION, split=args.split)}
        identity = None

    checkpoint_hash = digest(args.checkpoint)
    gen = HeadlineGenerator(args.checkpoint, args.device, args.precision,
                            offline_input=args.offline_input, config_path=args.config)
    if args.config is not None:
        generation = gen.decoding(args.num_beams)
    else:
        generation = dict(gen.config["generation"],
                          num_beams=1 if args.num_beams is None else args.num_beams)
    beams = generation["num_beams"]
    metric = args.metric or ("group" if args.config is not None else "legacy")
    rows = subset(dataset[args.split], args.max_samples, gen.config["seed"])
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    predictions, references, times = [], [], []
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary as file:
            for start in range(0, len(rows), args.batch_size):
                batch = [rows[j] for j in range(start, min(start + args.batch_size, len(rows)))]
                generated, ms = gen.generate([row["text"] for row in batch], beams)
                for row, prediction in zip(batch, generated, strict=True):
                    predictions.append(prediction)
                    references.append(row["summary"])
                    times.append(ms)
                    record = dict(id=row["id"], reference=row["summary"], prediction=prediction,
                                  source=row["source"], inference_time_ms=ms)
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

        if digest(args.checkpoint) != checkpoint_hash:
            raise ValueError("Checkpoint changed during evaluation")
        if metric == "group":
            import numpy as np

            from .group_evaluate import score_file

            scores = score_file(temp_path)
            metrics = {key: float(100 * np.mean([row[key] for row in scores.values()]))
                       for key in ("rouge1", "rouge2", "rougeL")}
        else:
            metrics = rouge_scores(predictions, references)
        report = dict(
            **metrics, split=args.split, records=len(predictions),
            metric=metric, rouge_scale="0-100" if metric == "group" else "0-1",
            num_beams=beams, batch_size=args.batch_size, device=str(gen.device),
            precision=gen.mode, environment=environment(),
            inference_time_ms_mean=statistics.mean(times),
            timing="one untimed warmup; synchronized model.generate only; batch latency divided by batch size; excludes tokenization, transfer and decoding",
            provenance={
                "format": 1,
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint": gen.checkpoint_metadata,
                "config_sha256": sha256(json_text(gen.config).encode("utf-8")).hexdigest(),
                "predictions_sha256": digest(temp_path),
                "identity": identity,
                "max_samples": args.max_samples,
                "generation": dict(generation, do_sample=False),
                "max_source_length": gen.config["data"]["max_source_length"],
                "max_target_length": gen.config["data"]["max_target_length"],
                "test_evaluated": args.split == "test",
            },
        )
        if args.config is not None:
            report["provenance"]["inference_profile_sha256"] = sha256(
                json_text(gen.inference_profile).encode("utf-8")
            ).hexdigest()
        temp_path.replace(root / "predictions.jsonl")
        write_json(report, root / "metrics.json")
        print(report)
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
