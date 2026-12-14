"""Reproduce I08-I10. Fresh models, explicit opt-in, no test evaluation."""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from scripts.mt5.provenance import (check_study_identity, require_checkpoint_hash,
                                    verify_completed_run)


def main():
    import pandas as pd
    from models.mt5.checkpoints import atomic_verified
    from models.mt5.offline import deployment, digest
    from models.mt5.utils import load_config, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--scratch-dir', type=Path, required=True)
    parser.add_argument('--allow-full', action='store_true')
    args = parser.parse_args()
    if not args.allow_full:
        parser.error('Full training requires explicit --allow-full')
    INPUT, BASELINE, STUDY, SCRATCH = (p.resolve() for p in (args.bundle, args.baseline, args.output_dir, args.scratch_dir))
    SOURCE = Path(__file__).resolve().parents[2]
    PY = Path(sys.executable)
    ENV = dict(os.environ, MPLBACKEND='Agg')
    for output in (STUDY, SCRATCH):
        for other in (INPUT, BASELINE, SCRATCH if output == STUDY else STUDY):
            if output.is_relative_to(other) or other.is_relative_to(output):
                raise ValueError("Bundle, baseline, study and scratch must use separate directories.")
    _, identity = deployment(INPUT)
    BASE_CFG = load_config(SOURCE / "configs/mt5/experiments/baseline.yaml")
    check_study_identity(identity, BASE_CFG)
    baseline = verify_completed_run(BASELINE, BASE_CFG, identity, baseline=True)
    STUDY.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(STUDY).free < 8*2**30 or shutil.disk_usage(SCRATCH).free < 32*2**30:
        raise OSError('Insufficient output or scratch storage; use separate volumes.')
    RESULTS = []

    def run(*args, log=None, env=ENV):
        cmd = [str(PY), *map(str, args)]

        if log is None:
            subprocess.run(
                cmd, cwd=SOURCE, env=env, check=True
            )
            return

        with Path(log).open("w", encoding="utf-8") as evidence:
            with subprocess.Popen(
                cmd,
                cwd=SOURCE,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            ) as job:

                for line in job.stdout:
                    print(line, end="")
                    evidence.write(line)
                    evidence.flush()

                if job.wait():
                    raise subprocess.CalledProcessError(
                        job.returncode, cmd
                    )

    def summarize_run(name, root, cfg, verified):
        state, best, sha256 = verified
        return {
            "run": name,
            "input_length": cfg["data"]["max_source_length"],
            "learning_rate": cfg["training"]["learning_rate"],
            "epochs": state["epoch"],
            "best_epoch": state["best_epoch"],
            "updates": state["global_step"],
            "validation_loss": best["validation_loss"],
            "rouge1": best["rouge1"],
            "rouge2": best["rouge2"],
            "rougeL": best["rougeL"],
            "training_seconds": sum(
                h["train_seconds"] for h in state["history"]
            ),
            "total_epoch_seconds": sum(
                h["seconds"] for h in state["history"]
            ),
            "peak_vram_gib": max(
                h["peak_gpu_memory_bytes"]
                for h in state["history"]
            ) / 2**30,
            "checkpoint": str(root / "best.pt"),
            "sha256": sha256
        }

    def publish_results():

        winner = max(RESULTS, key=lambda r: r["rougeL"])

        selected = dict(winner)
        source = Path(winner["checkpoint"])

        if winner["run"] != "baseline":

            dest = STUDY / "best_candidate.pt"

            expected_hash = selected["sha256"]
            require_checkpoint_hash(source, expected_hash)

            if not dest.is_file() or digest(dest) != expected_hash:
                def copy_checkpoint(destination):
                    with source.open("rb") as original:
                        shutil.copyfileobj(original, destination, length=8 << 20)

                atomic_verified(dest, copy_checkpoint, lambda path: require_checkpoint_hash(path, expected_hash))

            selected["checkpoint"] = str(dest)

        require_checkpoint_hash(Path(selected["checkpoint"]), selected["sha256"])

        pd.DataFrame(RESULTS).to_csv(STUDY / "experiment_summary.csv", index=False)
        write_json(selected, STUDY / "current_best.json")

        print("\nCURRENT BEST MODEL")
        print(json.dumps(selected, indent=2))

    def run_experiment(name, input_length, lr):

        root = SCRATCH / name
        evidence = STUDY / name

        evidence.mkdir(exist_ok=True)

        cfg = copy.deepcopy(BASE_CFG)

        cfg["data"]["max_source_length"] = input_length
        cfg["training"]["learning_rate"] = lr

        config_path = evidence / "config.json"
        write_json(cfg, config_path)

        print("\n" + "=" * 70)
        print("EXPERIMENT:", name)
        print("INPUT LENGTH:", input_length)
        print("LEARNING RATE:", lr)

        load_config(config_path)

        if (root / "persistence.json").is_file():

            print("Existing completed run found")

        else:

            if root.exists():
                raise RuntimeError(
                    f"Incomplete run exists: {root}. "
                    "Inspect before resuming."
                )

            run(
                "-m", "models.mt5.train",
                "--config", config_path,
                "--output-dir", root,
                "--offline-input", INPUT,
                "--reserve-gib", 2.0,
                "--allow-full",
                log=evidence / "training.log"
            )

            run(
                "-m", "models.mt5.kaggle",
                "persist", root
            )

        verified = verify_completed_run(root, cfg, identity)
        result = summarize_run(name, root, cfg, verified)

        for filename in (
            "run.json",
            "model.json",
            "history.json",
            "loss_curve.png",
            "rouge_curve.png",
            "checkpoint_storage.json"
        ):
            shutil.copy2(root / filename, evidence / filename)

        shutil.copy2(
            root / "persistence.json",
            evidence / "source_persistence.json"
        )

        write_json(result, evidence / "result.json")

        RESULTS.append(result)

        publish_results()

        print("EXPERIMENT PASS:", name)

        return result

    started = time.perf_counter()
    RESULTS.append(summarize_run('baseline', BASELINE, BASE_CFG, baseline))
    publish_results()
    for length in (128, 256, 1024):
        run_experiment(f'length_{length}', length, 3e-4)
    best_length = max(RESULTS, key=lambda r: r['rougeL'])['input_length']
    run_experiment(f'length_{best_length}_lr1e4', best_length, 1e-4)
    publish_results()
    write_json({'status': 'COMPLETE', 'experiments': len(RESULTS),
                'elapsed_seconds': time.perf_counter() - started, 'test_evaluated': False},
               STUDY / 'completion.json')
    print(pd.DataFrame(RESULTS).sort_values('rougeL', ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
