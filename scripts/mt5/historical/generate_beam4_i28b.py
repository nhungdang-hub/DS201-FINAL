
import sys
import json
import gc
import time
import math
import re
import statistics
from pathlib import Path

import torch

from models.mt5.offline import (
    deployment, local_dataset, digest
)
from models.mt5.inference import HeadlineGenerator
from models.mt5.train import generation_kwargs
from models.mt5.utils import autocast
from models.mt5.kaggle import deny_network

bundle, output, candidates_json = sys.argv[1:]
root = Path(output)
candidates = json.loads(candidates_json)

with deny_network():

    bundle, identity = deployment(bundle)

    ds = local_dataset(
        bundle / "dataset",
        identity["dataset"]["splits"]
    )

    rows = ds["validation"]
    assert len(rows) == 3000
    assert len(set(rows["id"])) == 3000

    for name, candidate in candidates.items():

        folder = root / name
        folder.mkdir(exist_ok=True)

        checkpoint = Path(candidate["path"])

        assert digest(checkpoint) == candidate["sha256"]

        report_path = folder / "generation_report.json"
        prediction_path = folder / "predictions.jsonl"

        if report_path.exists() and prediction_path.exists():

            old = json.loads(report_path.read_text())

            records = [
                json.loads(line)
                for line in prediction_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            assert old["checkpoint_sha256"] == candidate["sha256"]
            assert old["num_beams"] == 4
            assert old["batch_size"] == 1
            assert old["max_new_tokens"] == 64
            assert old["precision"] == "bf16"
            assert old["prediction_sha256"] == digest(prediction_path)
            assert len(records) == 3000
            assert len({r["id"] for r in records}) == 3000
            assert {r["id"]: r["reference"] for r in records} == {
                r["id"]: r["summary"] for r in rows
            }

            print("ALREADY COMPLETE:", name, flush=True)
            continue

        print("\n===== START:", name, "=====", flush=True)

        gen = HeadlineGenerator(
            checkpoint,
            device="cuda",
            precision="bf16",
            offline_input=bundle
        )

        assert gen.mode == "bf16"
        gen.model.eval()

        g = dict(gen.config["generation"])
        g["num_beams"] = 4

        assert g["max_new_tokens"] == 64
        assert g["length_penalty"] == 1.0

        kwargs = generation_kwargs(g)

        print("Generation:", kwargs, flush=True)
        print("Input length:",
              gen.config["data"]["max_source_length"],
              flush=True)

        @torch.inference_mode()
        def predict_one(text):

            torch.cuda.synchronize(gen.device)
            start_e2e = time.perf_counter()

            inputs = {
                k: v.to(gen.device)
                for k, v in gen.collator.sources([text]).items()
            }

            torch.cuda.synchronize(gen.device)
            start = time.perf_counter()

            with autocast(gen.mode, gen.device):
                ids = gen.model.generate(
                    **inputs,
                    **kwargs
                )

            torch.cuda.synchronize(gen.device)

            generation_ms = (
                time.perf_counter() - start
            ) * 1000

            prediction = gen.tok.batch_decode(
                ids.cpu(),
                skip_special_tokens=True
            )[0]

            e2e_ms = (
                time.perf_counter() - start_e2e
            ) * 1000

            return prediction, generation_ms, e2e_ms

        # Warm-up, không đưa vào thống kê latency.
        predict_one(rows[0]["text"])

        generation_times = []
        end_to_end_times = []
        empty_outputs = 0
        format_violations = []

        started = time.perf_counter()

        partial_path = folder / "predictions.partial.jsonl"

        with partial_path.open(
            "w", encoding="utf-8"
        ) as f:

            for i, row in enumerate(rows, 1):

                pred, ms, e2e = predict_one(row["text"])

                assert math.isfinite(ms)
                assert math.isfinite(e2e)

                generation_times.append(ms)
                end_to_end_times.append(e2e)

                empty_outputs += int(not pred.strip())

                if re.search(
                    r"<(?:pad|unk|/?s|extra_id_\d+)>|_",
                    pred
                ):
                    format_violations.append(row["id"])

                record = {
                    "id": row["id"],
                    "reference": row["summary"],
                    "prediction": pred,
                    "source": row["source"],
                    "inference_time_ms": ms
                }

                f.write(
                    json.dumps(
                        record, ensure_ascii=False
                    ) + "\n"
                )

                if i % 300 == 0:
                    f.flush()

                    elapsed = time.perf_counter() - started
                    remaining = elapsed / i * (3000 - i)

                    print(
                        f"{name}: {i}/3000 | "
                        f"mean={statistics.mean(generation_times):.2f} ms | "
                        f"ETA={remaining/60:.1f} min",
                        flush=True
                    )

        assert len(generation_times) == 3000

        partial_path.replace(prediction_path)

        report = {
            "run": name,
            "checkpoint_sha256": candidate["sha256"],
            "prediction_sha256": digest(prediction_path),
            "split": "validation",
            "records": 3000,
            "num_beams": 4,
            "batch_size": 1,
            "max_new_tokens": 64,
            "length_penalty": 1.0,
            "precision": "bf16",
            "gpu": torch.cuda.get_device_name(0),
            "parameters": sum(
                p.numel() for p in gen.model.parameters()
            ),
            "input_length":
                gen.config["data"]["max_source_length"],
            "learning_rate":
                gen.config["training"]["learning_rate"],
            "seed": gen.config["seed"],
            "inference_time_ms_mean":
                statistics.mean(generation_times),
            "inference_time_ms_median":
                statistics.median(generation_times),
            "end_to_end_ms_mean":
                statistics.mean(end_to_end_times),
            "empty_outputs": empty_outputs,
            "format_violation_ids": format_violations,
            "elapsed_seconds":
                time.perf_counter() - started,
            "test_evaluated": False
        }

        (folder / "training_config.json").write_text(
            json.dumps(gen.config, indent=2)
        )

        report_path.write_text(
            json.dumps(report, indent=2)
        )

        print(json.dumps(report, indent=2), flush=True)
        print("GENERATION COMPLETE:", name, flush=True)

        del gen
        gc.collect()
        torch.cuda.empty_cache()

print("I23 BEAM4 GENERATION COMPLETE")
