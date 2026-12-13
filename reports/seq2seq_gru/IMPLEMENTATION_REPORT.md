# TV1 Seq2Seq GRU implementation report

## Status legend

- **IMPLEMENTED**: source code exists.
- **TESTED**: executed successfully in this workspace.
- **TRAINED**: a real training run was executed (scope stated explicitly).
- **PENDING**: not executed or incomplete.

## Repository and environment audit

- Development workspace root was not a Git checkout; publication is performed from a separate
  clean clone after tests, without full-text data or model binaries.
- Existing crawler and preprocessing code were not modified or removed.
- Shared release: `data/versions/v1_2_30k/release/splits`.
- Schema: `id`, `text`, `summary`, `source`.
- Final modeling counts: train 24,000; validation 3,000; test 3,000.
- Hardware: 32 GB RAM, 22 logical CPUs, Intel Arc graphics; PyTorch 2.14 CPU-only,
  CUDA unavailable. Full training was therefore not started.

Before this work, the repository contained the released splits plus crawler/preprocessing code,
but no `models/seq2seq_gru`, TV1 model configs, TV1 tests or TV1 notebook. The implementation adds
those isolated directories and leaves the shared release and existing pipelines unchanged.

## Dataset validation — TESTED

- Validation report: [Dataset audit and release metadata](../dataset/v1.2-30k.json).
- Missing/empty fields: 0; duplicate IDs: 0; exact duplicate content across splits: 0.
- Source counts:
  - train: dantri 7,756; tuoitre 8,313; vnexpress 7,931.
  - validation/test: dantri 970; tuoitre 1,039; vnexpress 991 each.
- Split checksums match release `v1.2-30k`. The cleaned v1.1 parent was not overwritten.

## Tokenizer — IMPLEMENTED, TESTED, TRAINED

- SentencePiece BPE trained from train `text` and `summary` only.
- Requested/actual vocabulary: 16,000/16,000; character coverage: 1.0.
- IDs: PAD 0, UNK 1, BOS 2, EOS 3.
- Model SHA-256: `454f671d79bcb0572494a3d629e95e25b0c54f6458ae2879fbd7fdd19ada1587`.
- Train source tokens: min 72, max 7,155, mean 809.36, median 726, P90 1,333,
  P95 1,558, P99 2,200.
- Train target tokens: min 2, max 36, mean 15.22, median 15, P90 20, P95 22, P99 25.
- Train source truncation rates: 128=99.93%, 256=97.60%, 512=76.22%, 1024=23.86%.
- UNK rates: train `1.01e-7`, validation `4.88e-6`, test `2.81e-6`.
- Statistics: `outputs/seq2seq_gru/tokenizer_v1_2_30k/tokenizer_statistics.json`.

The high 512-token truncation rate is a documented limitation of the starting configuration.

## Architecture — IMPLEMENTED, TESTED

- Shared unidirectional, batch-first GRU encoder with packing and dynamic padding.
- Baseline decoder uses the final encoder hidden state and no attention.
- Proposed decoder uses Bahdanau additive attention over all encoder states, masked before
  softmax, with precomputed encoder key projections.
- Default shapes: encoder outputs `[B,S,256]`, hidden `[2,B,256]`, logits `[B,T,16000]`,
  attention `[B,T,S]`.
- Default parameter counts: baseline 13,883,008; attention 22,402,944.
- Greedy and beam sizes 1/3/5 are implemented; beam size 1 shares greedy behavior.

## Training pipeline — IMPLEMENTED, TESTED

- Token-weighted CrossEntropyLoss (`ignore_index=PAD`), no logits softmax.
- Teacher forcing, Adam, gradient clipping/accumulation, NaN/Inf checks, optional CUDA AMP,
  ReduceLROnPlateau, validation autoregressive ROUGE-L selection and early stopping.
- `last.pt`/`best.pt` include model, optimizer, scheduler, scaler, epoch, early-stopping state,
  history, configuration, RNG states, tokenizer checksum and dataset checksums.
- Resume was executed from epoch 0 and continued at epoch 1 without resetting optimizer.
- Actual runs write validation summaries plus loss/ROUGE curves. Greedy evaluation of an attention
  model writes an attention heatmap. Evaluation uses one untimed warm-up pass before timing.
- The load-once inference service accepts a single text or JSONL input and preserves input IDs.

## Test runs

### Unit tests — TESTED

- 7 TV1 tests pass: tokenizer, lazy dataset, padding/shift, attention masking/sum, baseline and
  attention forward/backward, gradients, greedy/beam, checkpoint round trip and file inference.
- Full repository regression before publication sync: 59 tests pass.
- Clean public clone regression: 39 tests pass (31 preprocessing + 8 TV1).

### CPU smoke — TRAINED (4 real train samples, 2 resumed epochs)

- This run used the former full-parent tokenizer and is retained only as a legacy plumbing check;
  it is not a result for final release `v1.2-30k`.
- Forward/backward/optimizer/checkpoint/resume/inference/evaluation all completed.
- Small attention model: 2,593,824 parameters.
- Smoke ROUGE-L on the same four samples: 0.05149. This verifies plumbing only and is not a
  reportable final model result.

### Overfit — TRAINED (32 real train samples)

- 12 epochs, small attention model, CPU.
- Training loss decreased 9.6114 → 2.4837.
- Loss on the same 32-sample memorization subset decreased 8.6133 → 2.4407.
- Best subset ROUGE-L: 0.22454. No validation or test record was used.

### Pilot and full training — PENDING

- 1,000-sample pilot was not run because the environment is CPU-only.
- Full baseline and attention training were intentionally not started.
- No full test metrics or completed ablation/decoding table exists yet. The heatmap currently
  present is from a one-sample smoke evaluation only.

## Files created

- [TV1 plan and commands](../../README.md), `requirements.txt`.
- `models/seq2seq_gru/`: tokenizer, dataset, encoder, decoder, attention, model, training,
  inference, evaluation, metrics, audit, aggregation and utilities.
- `configs/seq2seq_gru/`: baseline, attention, smoke, overfit, pilot and A1–A5 experiment configs.
- `tests/seq2seq_gru/test_seq2seq.py`.
- `notebooks/train_seq2seq_gru.ipynb`.
- [Dataset audit and release metadata](../dataset/v1.2-30k.json) and this report.
- Real local outputs under `outputs/seq2seq_gru/` for tokenizer, smoke and overfit runs.

## Files modified

- `README.md`, `.gitignore`.

## Errors found and fixed

1. A tiny test tokenizer could not round-trip unseen characters; the test was corrected to use
   corpus text rather than hiding the expected UNK behavior.
2. Initial full-tokenizer UNK rate was ~1.7% because paragraph-trained SentencePiece saw literal
   LF at inference. Tokenizer-boundary whitespace normalization reduced UNK to nearly zero without
   modifying the dataset or removing Vietnamese marks/punctuation.

## Technical decisions and remaining limits

- The model always uses the vocabulary size read from `spm.model`; the YAML value is descriptive,
  preventing a tokenizer/model mismatch after loading.
- ROUGE uses Unicode-aware word/punctuation tokens, lowercasing only inside metric comparison,
  with no English stemming and a 0–1 F1 scale. It does not use SentencePiece pieces.
- Dataset access is lazy via byte offsets, and only the training DataLoader shuffles.
- Starting `max_source_length=512` truncates 76.62% of train articles, so this value should be
  treated as a memory/quality trade-off and validated during the planned experiments.
- Beam search is implemented per sample for clarity and correctness; it is slower than a fully
  vectorized production decoder.
- BERTScore and the optional learning-curve experiment were not run. No Gradio UI was added;
  `HeadlineGenerator` is the integration API requested for that future UI.

## Commands

Exact full training, resume, evaluation, inference and beam-search commands are documented in
the root `README.md`. Full training should be run on a CUDA environment with the immutable shared
splits and the existing tokenizer model; test must remain evaluation-only.
