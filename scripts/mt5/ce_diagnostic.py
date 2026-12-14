"""Recovered Kaggle experiment; run as module from repository root. See SOURCE_HANDOFF.md."""

def main():
    import sys
    import json
    import torch
    import torch.nn.functional as F

    from models.mt5.offline import deployment, local_dataset
    from models.mt5.kaggle import deny_network, load_assets
    from models.mt5.tokenizer import Collator
    from models.mt5.utils import (
        seed_everything, subset, load_config, autocast
    )

    seed_everything(42)
    device = torch.device("cuda")
    cfg = load_config(sys.argv[2])

    with deny_network():

        bundle, identity = deployment(sys.argv[1])

        ds = local_dataset(
            bundle / "dataset",
            identity["dataset"]["splits"]
        )

        rows = subset(ds["train"], 32, cfg["seed"])

        model, tok, _ = load_assets(bundle)
        model.to(device)

        collate = Collator(
            tok,
            cfg["data"]["max_source_length"],
            cfg["data"]["max_target_length"]
        )

        def probe(name, mode, batch_rows):

            batch = collate(batch_rows)

            inputs = {
                k: batch[k].to(device)
                for k in (
                    "input_ids",
                    "attention_mask",
                    "labels"
                )
            }

            labels = inputs["labels"]

            with autocast(mode, device):
                out = model(**inputs, use_cache=False)

                ce_autocast = F.cross_entropy(
                    out.logits.flatten(0, 1),
                    labels.flatten(),
                    ignore_index=-100
                )

            logits = out.logits.detach()

            with torch.no_grad():
                ce_fp32 = F.cross_entropy(
                    logits.float().flatten(0, 1),
                    labels.flatten(),
                    ignore_index=-100
                )

                ce_native = F.cross_entropy(
                    logits.flatten(0, 1),
                    labels.flatten(),
                    ignore_index=-100
                )

            a = float(out.loss.detach())
            b = float(ce_fp32)

            result = {
                "test": name,
                "precision": mode,
                "batch_size": len(batch_rows),
                "logits_dtype": str(logits.dtype),
                "model_loss_dtype": str(out.loss.dtype),
                "model_loss": a,
                "manual_ce_fp32": b,
                "manual_ce_autocast": float(
                    ce_autocast.detach()
                ),
                "manual_ce_native": float(ce_native),
                "absolute_error": abs(a - b),
                "relative_error": abs(a - b) / max(abs(b), 1e-12),
                "valid_tokens": int(labels.ne(-100).sum()),
                "allclose": bool(torch.allclose(
                    out.loss.float().detach(),
                    ce_fp32,
                    rtol=1e-4,
                    atol=1e-5
                ))
            }

            print(json.dumps(result), flush=True)
            return result

        batch8 = [rows[i] for i in range(8)]
        batch4 = batch8[:4]
        batch1 = batch8[:1]

        results = []

        model.eval()

        with torch.inference_mode():
            results.append(
                probe("inference_batch1", "bf16", batch1)
            )
            results.append(
                probe("inference_batch8", "bf16", batch8)
            )
            results.append(
                probe("inference_batch8_fp32", "fp32", batch8)
            )

        with torch.no_grad():
            results.append(
                probe("no_grad_batch8", "bf16", batch8)
            )

        model.train()

        with torch.enable_grad():
            results.append(
                probe("training_batch4", "bf16", batch4)
            )

        from pathlib import Path

        Path(sys.argv[3]).write_text(
            json.dumps(results, indent=2)
        )

        print("CE DIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()
