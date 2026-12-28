# mT5-small — Final evaluation and reproducibility

## Selected model and comparison

Checkpoint I29, length_768_seed_42, epoch 5, learning rate 3e-4; 300,176,768 parameters. Native Hugging Face beam search (beam 3), FP32, batch 1, 768 source tokens, 64 new tokens, no CAD or guard. IS0 is the primary system; IS1b (head–tail 70/30) is the fixed comparison. The exact generation configuration and dataset identity are in `configs/mt5/final_test_protocol.json`. This is a separate final record; the historical I45A proposal is retained unchanged. The IS1b comparison was proposed before the baseline test results were viewed; the timing of formal group-wide approval was not independently verified. Do not use test results to revise the primary configuration.

## Validation experiments

| Experiment | N | Baseline ROUGE-L | Comparison ROUGE-L | Interpretation |
|---|---:|---:|---:|---|
| I44C: IS1b | 300 | 27.2766 | 27.0362 | no clear improvement |
| I44C: CAD 0.25 | 300 | 27.2766 | 26.3407 | negative point estimate |
| I44C: IS1b + CAD 0.25 | 300 | 27.2766 | 26.1969 | no demonstrated synergy |
| I42D: CAD 0.10 | 300 | 27.6215 | 28.6622 | positive pilot result |
| I44E: CAD 0.10 | 3000 | 28.0204 | 28.1312 | below +0.2 practical threshold, CI includes zero |

I44E: on 2,398 validation articles not used for CAD development, delta ROUGE-L +0.0848, CI [-0.2666, +0.4461]. These articles were not held out from the original model selection. CAD was not advanced to test; the demo is recorded-trace mechanistic analysis, not proof of improved test accuracy or factuality. I44D contains historical diagnostics and recommendations, not a current experiment queue.

## Final test — 3,000 matched articles per arm

| Metric | IS0 | IS1b | Delta | Paired 95% CI |
|---|---:|---:|---:|---|
| ROUGE-1 | 30.6771 | 30.7122 | +0.0351 | [-0.4056, +0.4704] |
| ROUGE-2 | 17.7560 | 17.9319 | +0.1760 | [-0.1884, +0.5326] |
| ROUGE-L | 27.7567 | 27.8627 | +0.1060 | [-0.3045, +0.5165] |
| BERTScore F1 × 100 | 75.3106 | 75.3247 | +0.0141 | [-0.1160, +0.1439] |

All four intervals contain zero. On 2,635 truncated articles, delta ROUGE-L +0.1207, CI [-0.3515, +0.5870]. All 365 non-truncated headlines are identical across arms. ROUGE-L per-article improved/equal/decreased counts: 846/1,276/878. Mean recorded latency 640.291 vs 648.197 ms; peak allocated memory 1,230.6 MiB in both. Separate sessions, not a controlled speed benchmark. BERTScore uses multilingual BERT layer 9, no IDF or rescaling. Small numerical drift can occur in repeated BERTScore evaluation even for identical text. Factuality was not measured on test. The validation factuality report is pending independent review of underlying sheets, including the AI-assisted sheet and human-only sensitivity analysis; it is not included here as an independently validated result.

## Repository usage

Run the final test verification from the repository root (CPU, NumPy required):

```bash
python scripts/mt5/verify_i48b_results.py
```

The verifier checks both 3,000-row JSONL files in `outputs/mt5/` against saved manifests, reproduces ROUGE and latency aggregates, checks selection budgets and the non-truncated negative control, and recalculates all twelve paired bootstrap comparisons with the existing group evaluator (10,000 resamples, seed 42). BERTScore is reaggregated from saved per-ID scores; its encoder is not rerun. The original I45B and I45C ZIP hashes are in `experiments/i45d/I45D_AUDIT.json`; the original archives are retained in the separate I45D group handoff. The public CSV files are LF-normalized for Git; original archive byte hashes remain valid only for the original archives.

I42D, I44B and I44E notebooks are archived experiment drivers requiring their original verified private input bundles. The source additions and corresponding historical configs are retained under `scripts/mt5/` and `configs/mt5/i42d`, `i44b`, `i44e`; do not substitute those configs for the original I39 pilot config in place. Their notebooks extract the original bundles and validate their SHA-256 before running. I44D and I45A verification scripts similarly take the original artifact directory as input. No raw validation prediction bundles are published in this overlay.

I45B/I45C notebooks require the original I29 checkpoint ZIP; I45C additionally requires the original I45B result ZIP. Public notebook copies compare SHA-256 of validation preflight headline/reference strings rather than storing the literal strings. The I45C copy comes from the executed notebook, includes the explicit checkpoint path workaround, and retains its genuine stream outputs; transient widget displays and notebook UI metadata were removed. The original executed file is preserved separately. No inference settings or measured result values were changed. The public copies have not been re-executed on GPU.

This package excludes model weights, validation prediction rows, raw articles, annotation sheets, answer keys, and individual factuality ratings. The earlier I31 training implementation and I46 demo are unchanged.
