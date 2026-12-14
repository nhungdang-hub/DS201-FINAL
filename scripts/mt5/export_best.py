"""Export the historical I14 length_1024 winner using its original sealed Input."""

def main():
    import argparse
    import shutil
    import runpy
    import json
    import gc
    import torch

    from pathlib import Path
    from importlib.metadata import version

    from models.mt5.offline import deployment, local_dataset, digest
    from models.mt5.kaggle import deny_network, load_assets
    from models.mt5.checkpoints import read_checkpoint
    from models.mt5.tokenizer import Collator
    from models.mt5.train import generation_kwargs
    from models.mt5.utils import autocast
    from scripts.mt5.provenance import (EXPORT_SAMPLES, METRICS, check_checkpoint,
        historical_config, historical_selection, require_checkpoint_hash)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint
    output = args.output.resolve()
    if output.is_relative_to(args.bundle.resolve()):
        raise ValueError("Export directory must be outside the sealed Input")
    selected = historical_selection()
    checkpoint_sha256 = selected["sha256"]
    cfg = historical_config()
    require_checkpoint_hash(checkpoint, checkpoint_sha256)

    with deny_network():
        bundle, identity = deployment(args.bundle)
        ck = read_checkpoint(checkpoint)
        check_checkpoint(ck, "best", cfg, identity)
        expected_state = {
            "epoch": selected["best_epoch"], "best": selected["rougeL"],
            "metrics": {key: selected[key] for key in METRICS},
        }
        if ck["state"] != expected_state:
            raise ValueError("Historical checkpoint metrics differ from the selected run")
        require_checkpoint_hash(checkpoint, checkpoint_sha256)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Historical export verification requires CUDA BF16")
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Use an empty export directory: {output}")
        shutil.copy2(Path(__file__).with_name("inference_handoff.py"), output / "inference.py")

        model, tokenizer, _ = load_assets(bundle)

        model.load_state_dict(ck["model"], strict=True)
        model.eval()

        # Export trọng số FP32, không lượng tử hóa.
        model.save_pretrained(
            output,
            safe_serialization=True
        )

        tokenizer.save_pretrained(output)

        (output / "training_config.json").write_text(
            json.dumps(cfg, indent=2)
        )

        dataset = local_dataset(
            bundle / "dataset",
            identity["dataset"]["splits"]
        )

        rows = [dataset["validation"][i] for i in range(EXPORT_SAMPLES)]
        texts = [row["text"] for row in rows]

        device = torch.device("cuda")
        model.to(device)

        collator = Collator(tokenizer, cfg["data"]["max_source_length"], cfg["data"]["max_target_length"])

        inputs = {
            k: v.to(device)
            for k, v in collator.sources(texts).items()
        }

        with torch.inference_mode(), autocast("bf16", device):

            original_ids = model.generate(
                **inputs,
                **generation_kwargs(cfg["generation"])
            ).cpu()

        original_predictions = tokenizer.batch_decode(
            original_ids,
            skip_special_tokens=True
        )

        del model, tokenizer, inputs, collator, ck

        gc.collect()
        torch.cuda.empty_cache()

        # Tải lại bằng đúng inference code giao cho TV3.
        inference = runpy.run_path(str(output / "inference.py"))
        restored, restored_tok = inference["load"](output)
        restored_ids = inference["generate_ids"](restored, restored_tok, texts, num_beams=1)

        restored_predictions = restored_tok.batch_decode(
            restored_ids,
            skip_special_tokens=True
        )

        if not torch.equal(original_ids, restored_ids) or original_predictions != restored_predictions:
            raise ValueError("Generated IDs or predictions differ after export")

        packages = (
            "torch", "transformers", "sentencepiece", "protobuf", "tokenizers",
            "huggingface-hub", "safetensors", "numpy",
        )
        versions = {name: version(name) for name in packages}
        (output / "runtime_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")

        report = {
            "status": "PASS",
            "format": 1,
            "run": selected["run"],
            "checkpoint_state": expected_state,
            "identity": identity,
            "checkpoint_sha256": checkpoint_sha256,
            "exported_assets_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()},
            "validation_samples": EXPORT_SAMPLES,
            "split": "validation",
            "generated_ids_identical": True,
            "predictions_identical": True,
            "num_beams": 1,
            "precision": "bf16",
            "test_evaluated": False,
            "samples": [
                {
                    "id": row["id"],
                    "reference": row["summary"],
                    "prediction": prediction
                }
                for row, prediction in zip(
                    rows, restored_predictions
                )
            ]
        }

        (output / "export_verification.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False)
        )

        print("EXPORT VERIFICATION PASS")
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
