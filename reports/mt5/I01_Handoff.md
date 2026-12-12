# I01 — Dataset Validation

**Status:** Notebook audit completed; reusable module passes offline unit tests. Pending actual Colab run of the refactored module and comparison to notebook results before Git integration.

## Evidence

- User-run `01_dataset.ipynb`: 30,000 rows, train/validation/test 24,000/3,000/3,000. Dataset revision `f893f4ada30aae3c915e07a8330ed96ab06e0848`.
- All recorded integrity checks returned zero errors, within their stated scope. No independent full dataset execution in this chat.
- `dataset_stats.json` transcribes notebook outputs, including train-only tokenization. It is an evidence snapshot, not the output of the refactored module.
- Eight synthetic/offline pytest tests passed for `data.py` in this environment. No claim of a successful online run here.

## Run on Colab or local

Place the supplied directories in the repository root. Install `datasets` and `pytest` if missing, using the existing compatible environment. From the repository root:

```bash
python -m pytest tests/mt5/test_data.py -q
python -m models.mt5.data --output reports/validation.json
```

Compare split sizes, counts, overlap, invalid values, and length statistics to `reports/dataset_stats.json`. `validation.json` intentionally does not retokenize articles: that responsibility belongs to the next tokenizer module. Neither command alters the dataset. Review any `REVIEW` status rather than deleting examples. Percentiles in the reusable module are rounded to two decimals.

## Decisions and boundaries

- Keep original splits and exact pinned dataset revision. No additional cleaning, filtering, resplitting, or access to test for model selection.
- Proposed baseline 512 input / 64 target tokens, as in group pipeline. Compare 256/512/1024 if feasible in E3; 128 is an optional low-context reference, not removed from agreed plan.
- The train-only length audit supports studying input length, not concluding that longer input is better.
- Tokenizer uses the verified `T5Tokenizer` (slow), `legacy=True`, pinned model revision. Training environment/GPU compatibility still needs I02 testing.
- Current repo `.gitignore` has `models/`; agree with TV1 on tracking source before committing this directory. No repository changes made. No new branch created.
