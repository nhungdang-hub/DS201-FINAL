# TV2 · mT5-small run guide

The dataset audit and training pipeline are in the repository. See the [project overview and installation options](../../README.md), [implementation report](IMPLEMENTATION_REPORT.md) and [study notes](STUDY_NOTES.md). Run commands from the repository root.

## I01 · Check the pinned dataset

[The loader](../../models/mt5/data.py) pins `hnhung/DS201` to `f893f4ada30aae3c915e07a8330ed96ab06e0848`. [The recorded audit](validation.json) passed for 24,000 train, 3,000 validation and 3,000 test rows. [The notebook snapshot](dataset_stats.json) also includes train-only tokenization statistics.

```bash
python -m pip install -r requirements/mt5.txt
python -m pip check
python -m pytest tests/mt5 -q -rs
python -m models.mt5.data --output outputs/mt5/validation.json
```

Compare the local audit with the recorded split sizes, source counts, invalid values, overlaps and length statistics. The module rounds percentiles to two decimals and does not retokenize articles. Investigate any `REVIEW` result before proceeding. Preserve all split assignments.

## I02–I05 · Verify the model and resume training

1. Set the repository and persistent output paths in the [notebook](../../notebooks/train_mt5.ipynb). Record package versions and GPU details. Allow roughly 10–15 GB per experiment for checkpoints and temporary writes.
2. Use a train example to inspect the pinned model, slow tokenizer (`legacy=True`), special IDs, vocabulary length (250,100), parameter counts, tensor shapes, loss, gradients and generation. The starting limits are 512 input and 64 target tokens.
3. Run the smoke test, check the prediction fields, and inspect loss on the 32-example memorization run. Use the pilot to verify checkpoint restore and memory usage on the target hardware.

```bash
python -m models.mt5.train --config configs/mt5/smoke.yaml --output-dir outputs/mt5/smoke
python -m models.mt5.train --config configs/mt5/overfit32.yaml --output-dir outputs/mt5/overfit32
python -m models.mt5.train --config configs/mt5/pilot.yaml --output-dir outputs/mt5/pilot --stop-after-epoch 1
python -m models.mt5.train --config configs/mt5/pilot.yaml --output-dir outputs/mt5/pilot --resume
python -m models.mt5.evaluate --checkpoint outputs/mt5/pilot/best.pt --output-dir outputs/mt5/pilot/eval_val_beam1 --split validation --max-samples 200 --num-beams 1
```

Resume from the last completed epoch with the same configuration and trusted checkpoint. Compare beams 1, 3 and 5 on the same validation subset, using a separate output directory for each run. For the input length study, compare 256, 512 and 1,024 tokens if feasible. Use 128 as an optional short-context reference. Check metric parity with TV1 before comparing models.

## Full run and final evaluation

After the team approves the full run, use the baseline configuration. Keep `--allow-full` when resuming.

```bash
python -m models.mt5.train --config configs/mt5/baseline.yaml --output-dir outputs/mt5/baseline --allow-full
```

Use validation to choose the checkpoint and decoding settings. Once the team has frozen those choices, evaluate the complete test set once with `--split test --final-test` and no sample limit. Use the same timing and metric protocol for every model.
