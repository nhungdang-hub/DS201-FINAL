# I02–I05 — TV2 mT5-small implementation report

**Disposition: IMPLEMENTED / partially TESTED / PENDING acceptance.** 2026-12-13. No real pretrained training was performed. The ZIP is a source overlay, not a clone or a dataset release.

## Repository audit

Read via authorized GitHub read-only connector at commit `3e9e4cef73969a38625b611556fb7c6c168e6b93` (`nhungdang-hub/DS201-FINAL`). Direct git network access in the runtime failed (DNS). The following root and I01 files were inspected: README.md, PLAN_TV1.md, requirements.txt, .gitignore, release_report.json, dataset_30k_manifest.json, models/mt5/data.py, tests/mt5/test_data.py, reports/mt5/{dataset_stats.json,validation.json,I01_Handoff.md}. TV1 implementation report, metrics.py, train.py, evaluate.py, model.py, baseline.yaml and test_seq2seq.py were inspected (some long files were reviewed in excerpts; directory-wide exhaustive audit not completed). `models/mt5/__init__.py` returned 404 at that commit, so the overlay adds it. Verify no collision with later commits before extraction. No repository mutation, commit, push or branch. No changes to shared requirements, I01 or TV1/TV3. The I01 handoff still mentions pending integration and old gitignore, but the pinned validation.json records PASS and current .gitignore excludes outputs/checkpoints (not models). No independent dataset rerun in this runtime.

## I02 — Environment

Separate requirements preserve the user-verified Transformers 4.51.3 / SentencePiece 0.2.3 / Protobuf 6.33.6 / Hub 0.36.2 / tokenizers 0.21.4 combination. Other requirements are proposed ranges, not a solved lockfile. PyTorch >=2.6,<3 is proposed to cover current loading/security requirements; use an appropriate preinstalled CUDA build; verify `pip check` and record actual versions. Do not upgrade the core pinned stack to fix unrelated package conflicts. Colab/Kaggle installation and GPU compatibility are PENDING.

Actual test environment: Linux x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, no CUDA/GPU, NumPy 2.3.5, PyYAML 6.0.3, Matplotlib 3.10.8, SentencePiece 0.2.1, Protobuf 6.33.6, Hub 1.16.1. Transformers, datasets, accelerate, tokenizers, rouge-score absent. This is not the pinned runtime. No downloads or installation were claimed successful. GPU memory and timing in real training remain unknown.

## I03 — Data and tokenizer

`models/mt5/data.py::load_data()` is imported at runtime unchanged. I01 pinned release `hnhung/DS201` revision `f893f4ada30aae3c915e07a8330ed96ab06e0848`, train/validation/test 24k/3k/3k. `Collator.sources()` encodes only text, `Collator.__call__()` independently encodes summary, pads dynamically per batch, right truncation, no prefix, no manual EOS. Labels masked by target attention mask to -100; HF shifts internally, `shift_labels()` supplies an independent comparison in diagnostics. Metadata is carried separately for predictions, not passed to forward/generate. I01 first-line title audit PASS (limited scope; does not prove absence of all copied title phrases). Train-only recorded mean/median 1550.73/1388, source truncation 96.92%, tokens removed 67.16% at 512, target truncation 3/24,000 at 64. No length study or dataset mutation.

## I04 — Model

Official `MT5ForConditionalGeneration.from_pretrained` with revision `73fb5dbe4756edadc8fbe8c769b0a109493acf7a`. Public main config confirms 8 encoder/8 decoder layers, d_model=512, d_kv=64, 6 heads (inner width 384), d_ff=1024, gated-gelu, model vocab 250112, pad/start=0, EOS=1, untied LM head. Pinned config URL was inaccessible here, so `verify()` explicitly checks these expected values against the loaded pinned checkpoint, and fails on mismatch. Tokenizer length 250100 is the I01 evidence, not the output dimension. Expected analytic parameter count 300,176,768 (see Study Notes); actual count and full trainable count emitted by `describe()` at runtime, not measured here. `inspect_batch()` checks HF shift, CE equivalence, finite backward, nonzero encoder gradients, shape logs and generation. Public references: https://huggingface.co/google/mt5-small/blob/main/config.json ; https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/mt5 ; https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/mt5/modeling_mt5.py (implementation reference; pinned weights not fetched).

## I05 — Training, evaluation, inference

Single-device PyTorch loop. Starting config (not optimized): 512/64, seed 42, AdamW 5e-5, weight decay .01 excluding bias and one-dimensional norm weights, max epochs 5, patience 2, clipping 1, warmup 5%, linear decay, greedy validation, micro batch 1 and accumulation 16. Runtime auto selects BF16 on supported CUDA otherwise FP32; explicit FP16 is opt-in with GradScaler and fail-fast on nonfinite gradients (no silent skip). FP16 stability is not established. `train_epoch` accumulates token-weighted mean CE over each accumulation window, including final incomplete windows, scales/unscales before clipping, scheduler advances once per optimizer update. Teacher forcing through HF labels; no manually computed softmax in training. Validation loss uses valid-token weighting; generation does not see labels; all configured validation rows used each epoch. Best by macro ROUGE-L F1, strictly greater is improvement, ties keep earlier checkpoint. Overfit32 intentionally evaluates train subset only; never use as generalization or final checkpoint selection evidence. Subsets chosen deterministically within split using Python Random(seed); no new split or mutation.

Checkpoint best/last include weights, optimizer, scheduler, scaler, epoch, global step, patience, history, config, RNG (Python/NumPy/Torch/CUDA). Writes use temporary file + replace; resume from completed epochs only, identical config and same hardware recommended. A failure mid-epoch repeats that epoch. Best/last individually atomic, not a transactional pair across both files. Do not use untrusted .pt files (pickle). Inference currently reconstructs the pinned base model/tokenizer via Hub/cache then loads trained weights; keep network/cache available. Full checkpoints include Adam state; allow sufficient disk and RAM. No multi-GPU/distributed or mid-epoch resume. Reproducible selections and RNG restore do not guarantee bitwise GPU determinism. Curves generated only from actual training history, never from placeholder values.

`metrics.py` implements same Unicode regex, casefold, punctuation, no stemmer and macro F1 as TV1's inspected rouge-score wrapper. Formula tests pass; exact package parity test is pending (library missing). Team official metric still needs RCC sign-off. Greedy/beam 3/5 selection on validation only. Evaluation prediction schema id, reference, prediction, source, inference_time_ms; synchronized generation-only elapsed batch time / batch size, one warmup per beam, excludes tokenization/transfers/decoding. Test explicitly requires --final-test and full test, but caller is responsible for freezing settings and not tuning on test. No test evaluation performed.

## Executed checks

Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests/mt5/test_mt5.py -q -rs`

```
..s....s.. [100%]
SKIPPED: missing rouge_score.rouge_scorer
SKIPPED: missing transformers
8 passed, 2 skipped in 3.15s
```

Passed: separate input/target & padding & EOS using fake tokenizer; Unicode ROUGE examples; unequal-token accumulation equivalence with incomplete window; optimizer/scheduler/model/RNG checkpoint roundtrip and next update; interrupted fit resume with matching uninterrupted loss and ROUGE history on tiny double, best/last/history/curves existence; seed/subset/config/CPU precision; NaN rejection; batched timing API with fake generator. These are synthetic PyTorch tests using test doubles, **not** actual mT5 or SentencePiece tests. Official randomly initialized tiny mT5 and rouge-score parity tests are defined but skipped. Existing I01 8 tests were reviewed, not reexecuted here because existing files were deliberately not packaged and direct checkout unavailable. Compileall and notebook schema validation ran successfully. Pretrained config/parameter verification, true tokenizer/gradient/generation, smoke, overfit32, pilot, GPU precision, full training: PENDING. No real ROUGE, loss curve, memory or latency claim. Temporary synthetic artifacts are not included.

## File inventory

- models/mt5/{__init__,tokenizer,model,train,metrics,evaluate,inference,utils}.py — new modules; no data.py overwrite.
- configs/mt5/{baseline,smoke,overfit32,pilot}.yaml — start configs.
- tests/mt5/test_mt5.py — offline plus dependency-gated tests; no existing test_data.py overwrite.
- notebooks/train_mt5.ipynb — orchestration, no copied training logic.
- PLAN_TV2.md, requirements-mt5.txt; reports/mt5/{IMPLEMENTATION_REPORT,STUDY_NOTES,Handoff}.md.

## Remaining acceptance gates

Extract on clean pinned checkout; run `git status --short` and verify protected files unchanged. Install pinned stack, run all 18 expected tests (8 I01 + 10 new, no skips expected with dependencies), run real model inspection and smoke/overfit/pilot, confirm group metric and checkpoint restore on actual GPU. Full run manual only. See Handoff for commands. No final acceptance implied by source completion.
