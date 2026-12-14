"""Recovered Kaggle experiment; run as module from repository root. See SOURCE_HANDOFF.md."""

def main():
    import sys, json
    from pathlib import Path

    import torch
    import torch.nn.functional as F

    from models.mt5.offline import deployment, local_dataset
    from models.mt5.kaggle import deny_network, load_assets
    from models.mt5.tokenizer import Collator
    from models.mt5.train import fit, generation_kwargs
    from models.mt5.metrics import rouge_scores
    from models.mt5.utils import (
        seed_everything, load_config, subset, autocast
    )

    bundle, config, output, lr, epochs = sys.argv[1:]
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)

    cfg = load_config(config)
    cfg["training"]["learning_rate"] = float(lr)
    cfg["training"]["max_epochs"] = int(epochs)
    cfg["training"]["early_stopping_patience"] = int(epochs)

    seed_everything(cfg["seed"])
    device = torch.device("cuda")

    def save(name, data):
        (root / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False)
        )

    with deny_network():

        bundle, identity = deployment(bundle)
        ds = local_dataset(
            bundle / "dataset",
            identity["dataset"]["splits"]
        )

        rows = subset(ds["train"], 32, cfg["seed"])
        model, tok, info = load_assets(bundle)
        model.to(device)

        collate = Collator(
            tok,
            cfg["data"]["max_source_length"],
            cfg["data"]["max_target_length"]
        )

        @torch.inference_mode()
        def audit(name):
            model.eval()

            records = []
            total_ce = 0.
            correct = tokens = 0

            for i in range(0, len(rows), 8):
                batch_rows = [
                    rows[j]
                    for j in range(i, min(i + 8, len(rows)))
                ]

                batch = collate(batch_rows)

                inputs = {
                    k: batch[k].to(device)
                    for k in ("input_ids", "attention_mask", "labels")
                }

                labels = inputs["labels"]
                mask = labels.ne(-100)

                for row in labels:
                    valid = row[row.ne(-100)]
                    assert valid[-1].item() == tok.eos_token_id
                    assert not valid.eq(tok.pad_token_id).any()

                with autocast("bf16", device):
                    out = model(**inputs, use_cache=False)

                with autocast("bf16", device):
                    ce = F.cross_entropy(
                        out.logits.flatten(0, 1),
                        labels.flatten(),
                        ignore_index=-100
                    )

                assert torch.isfinite(ce)
                assert torch.allclose(
                    ce, out.loss.float(),
                    rtol=1e-4, atol=1e-5
                ), "Cross-Entropy mismatch"

                n = int(mask.sum())
                total_ce += float(ce) * n
                tokens += n

                correct += int(
                    (out.logits.argmax(-1).eq(labels) & mask).sum()
                )

                del out

                with autocast("bf16", device):
                    ids = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        **generation_kwargs(cfg["generation"])
                    )

                preds = tok.batch_decode(
                    ids.cpu(), skip_special_tokens=True
                )

                raw = tok.batch_decode(
                    ids.cpu(), skip_special_tokens=False
                )

                targets = tok.batch_decode(
                    labels.masked_fill(~mask, tok.pad_token_id).cpu(),
                    skip_special_tokens=True
                )

                for j, row in enumerate(batch_rows):
                    records.append({
                        "id": row["id"],
                        "reference": row["summary"],
                        "decoded_target": targets[j],
                        "prediction": preds[j],
                        "raw_prediction": raw[j]
                    })

            preds = [r["prediction"] for r in records]
            refs = [r["reference"] for r in records]

            metrics = {
                "teacher_forcing_ce": total_ce / tokens,
                "token_accuracy": correct / tokens,
                "empty_predictions": sum(not p.strip() for p in preds),
                "unique_predictions": len(set(preds)),
                **rouge_scores(preds, refs)
            }

            save(name + "_metrics.json", metrics)
            save(name + "_predictions.json", records)

            print(name, metrics, flush=True)

        class LightweightDiagnostics:

            def space(self, best=True):
                pass

            def save(self, model, optimizer, scheduler,
                     scaler, state, improved):

                if improved:
                    audit("best")

                return {
                    "epoch": state["epoch"],
                    "weights_saved": False
                }

        save("config.json", cfg)

        audit("pretrained")

        state = fit(
            model, tok, rows, rows, cfg, root,
            checkpoints=LightweightDiagnostics()
        )

        audit("final")

        print("F01 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
