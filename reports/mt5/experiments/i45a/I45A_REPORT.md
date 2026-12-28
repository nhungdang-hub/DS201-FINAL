# I45A — Freeze & Test Inventory

## Decision proposed for group confirmation

Select the existing I29 mT5-small checkpoint, native truncation (IS0), and standard Hugging Face beam search with beam width 3. Disable both CAD and Guarded CAD. No retraining or further alpha tuning. This is a validation-based proposal; group approval and any pre-agreed factuality trade-off remain pending. The official protocol also asks for prespecified ablation/test results; reducing that scope to the selected baseline requires a documented group decision.

## Validation evidence

| Method | N | ROUGE-L | BERTScore |
|---|---:|---:|---:|
| Native greedy | 3000 | 26.4059 | not compared here |
| Native beam 3 | 3000 | 28.0204 | 75.4350 |
| Native beam 5 | 3000 | 28.2004 | not compared here |
| CAD alpha 0.10, beam 3 | 3000 | 28.1312 | 75.4516 |

Beam 3 improves on greedy by 1.6145; beam 5 improves on beam 3 by only 0.1800, below the group threshold of 0.2. For full validation CAD alpha 0.10, delta ROUGE-L +0.1108, 95% CI [-0.2075, 0.4357]. For the 2,398 validation examples not used for CAD development (not independent of original model selection), delta +0.0848, CI [-0.2666, 0.4461]; delta BERTScore +0.0137. Neither ROUGE-L gate passes. Latencies from separate sessions: 683.194 vs 1326.917 ms, not a controlled benchmark. I42D's positive result is retained and reported, not treated as representative of the full set. Factuality for alpha 0.10 remains unknown; no factuality labels or answer key were opened.

## Frozen candidate

See `I45A_FREEZE_CONFIG.json` for exact generation config, I29 archive SHA-256, model/tokenizer configuration and dataset identity. Preserve 768 input tokens, 64 new tokens, FP32, batch size 1, beam 3, length penalty 1, early stopping, use_cache=True, no sampling. Original model revision f893f4ada30aae3c915e07a8330ed96ab06e0848; group revision 42856650cd0293317bae6345b7574950a92ba929. Existing validation equality does not prove test equality. Before new inference, verify both test revisions match on all four fields (id/text/summary/source) for 3,000 unique IDs. If they differ, stop and reconcile the common split with the group.

## Existing test inventory

- I36 notebook present, 0 saved outputs. It uses the correct checkpoint, beam 3 and test split. Its partial-restart behavior archives interrupted records and starts again rather than resuming. It does not explicitly compare the test revision with the group's revision.
- No test-result ZIP or predictions_test file identified by name in mounted archives. Remote tree at cd7d1ac973f8d5daedff445e09a1c1bc7671c7ac contains the I36 notebook but no corresponding test results by path. This is NOT proof that I36 was never run; Drive is not directly accessible here.
- Use the separate CPU notebook to inventory the existing Drive paths. If an existing ZIP is found, return it for independent validation against the frozen candidate. If only a partial run exists, preserve it and return the inventory log. If neither exists, prepare I45B with dataset alignment, preflight and resume, then run only after group approval.
- No test metrics, predictions, or labels were inspected for selection in I45A. No checkpoint loaded, no GPU work, no new push. Do not use test results to adjust any method or hyperparameter.

## Audit

I32: 3 x 3,000 predictions, hashes and aligned ID/reference/source verified; group evaluator rerun. I44E: 26 manifest hashes verified, exact I32 baseline match, 3,000 paired records, development-exclusion cohort checked; ROUGE-L and saved BERTScore per-example bootstrap recomputed for 5 cohorts. BERT encoder was not rerun. See `I45A_AUDIT.json`. No claim of statistical equivalence or factuality improvement. I44F full expansion is not recommended unless the group explicitly requests a prespecified ablation.
