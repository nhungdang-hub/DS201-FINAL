# Handoff — RCC / TV2, I02–I05

**Recommendation: conditional source review; DO NOT mark fully accepted yet.**

| Stage | Status | Evidence / next gate |
|---|---|---|
| Repository audit | Partial TESTED | Pinned I01 and selected TV1 source read; full directory audit and clean-clone regression pending |
| I02 | IMPLEMENTED | requirements and notebook; actual compatible CUDA installation pending |
| I03 | IMPLEMENTED, partially TESTED | fake tokenizer collator tests pass; real tokenizer, existing I01 regression pending |
| I04 | IMPLEMENTED | official tiny mT5 test skipped; pinned real config/counts/shapes/backward/generation pending |
| I05 | IMPLEMENTED, partially TESTED | synthetic train, accumulation, checkpoints/resume, curves, timing, NaN tests pass; actual mT5 runs pending |
| Evaluation | IMPLEMENTED, partially TESTED | hand-calculated ROUGE tests pass; package parity skipped; group sign-off, actual predictions pending |
| TRAINED | PENDING | no real training; no reported model scores |

## Apply overlay

1. Authorized checkout at commit `3e9e4cef73969a38625b611556fb7c6c168e6b93`. ZIP contains paths relative to repository root, no wrapper directory. Inspect for collisions with later changes before extracting. Preserve `models/mt5/data.py`, `tests/mt5/test_data.py`, I01 reports and all TV1/TV3 source. `__init__.py` was absent at pinned commit. No Git operation performed by worker.
2. Separate Colab/Kaggle GPU runtime, install requirements; check `pip check`. Use notebook at `notebooks/train_mt5.ipynb` with appropriate ROOT and persistent output directory. No credentials in source. Ensure plenty of persistent storage; best + last full checkpoint and temporary write may require ~10–15 GB per experiment. Use Google Drive or verified Kaggle output version; Kaggle working dir alone is not persistent.
3. Run from root:

```bash
python -m pip install -r requirements-mt5.txt
python -m pip check
python -m pytest tests/mt5 -q -rs
python -m models.mt5.train --config configs/mt5/smoke.yaml --output-dir outputs/mt5/smoke
python -m models.mt5.train --config configs/mt5/overfit32.yaml --output-dir outputs/mt5/overfit32
python -m models.mt5.train --config configs/mt5/pilot.yaml --output-dir outputs/mt5/pilot --stop-after-epoch 1
python -m models.mt5.train --config configs/mt5/pilot.yaml --output-dir outputs/mt5/pilot --resume
python -m models.mt5.evaluate --checkpoint outputs/mt5/pilot/best.pt --output-dir outputs/mt5/pilot/eval_val_beam1 --split validation --max-samples 200 --num-beams 1
```

Run notebook actual pretrained inspection before smoke, using only a train row. For Colab use Drive paths instead of local `outputs/mt5/…`. For pilot compare 3 and 5 beams on identical validation subset, never test. Inspect training history, not merely successful exit. Overfit32 should show meaningful loss reduction/fit on same subset; no exact required score assumed. If OOM, tune micro-batch (already 1), consider BF16-capable hardware or future gradient checkpointing; do not silently lower source length or change model. FP16 only after stability verification. Full train requires explicit authorization and `--allow-full`:

```bash
# MANUAL ONLY after RCC approval
python -m models.mt5.train --config configs/mt5/baseline.yaml --output-dir outputs/mt5/baseline --allow-full
```

Resume uses same config and `--resume` (and `--allow-full` for full), from last completed epoch only. Never load an untrusted checkpoint. No automatic full training or test evaluation. Evaluation CLI test guard requires `--split test --final-test`, no sample limit; use only after RCC freezes final checkpoint and decoding; use same metric/timing protocol across models.

## Acceptance checklist

- [ ] Confirm pinned checkout and no changes to I01 or TV1/TV3; test 8 original + 10 new (all pass, no skips). Current actual new tests: 8 pass, 2 skip; see report.
- [ ] Record actual package versions and GPU, pip check; verify slow tokenizer special IDs and length 250100.
- [ ] Record loaded pinned model config/counts and actual trainable count; inspect shapes, CE and finite nonzero gradients, generation.
- [ ] Verify checkpoint save/resume on real model with optimizer and RNG, including persistent storage.
- [ ] Smoke real data, overfit32, pilot; inspect loss/ROUGE/peak GPU memory and actual artifacts. No invented values.
- [ ] Confirm metric parity with TV1 and group official metric; compare decoding only on validation.
- [ ] Approve full training explicitly, then final frozen test protocol.
- [ ] Confirm outputs/checkpoints ignored and ZIP contains only source/config/notebook/reports.

Blockers: container DNS/network unavailable for direct checkout/download, no GPU, missing HF dependencies and rouge-score; pinned config unavailable via public web (main config inspected); not all requested TV1 files read in full. Source overlay has not been integration-tested in real repo or pinned environment. Test doubles are not evidence of official mT5 behavior. No real performance claims. Check report for decisions and limitations.
