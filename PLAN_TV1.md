# TV1 implementation plan — Seq2Seq GRU

## Repository audit and final dataset (updated 2026-12-12)

- Development workspace root was not itself a Git checkout; publication uses a separate clean clone.
- Shared, immutable dataset: `data/versions/v1_2_30k/release/splits/`.
- Schema: `id`, `text`, `summary`, `source`.
- Final modeling release: `v1.2-30k`, derived deterministically from cleaned parent v1.1.
- Counts: train 24,000; validation 3,000; test 3,000.
- Release audit is PASS; parent split boundaries and final split membership must not be changed.
- Existing reusable modules: JSONL loading, checksums, reports, preprocessing audit.
- Runtime: Python 3.12, PyTorch 2.14 CPU-only, 32 GB RAM, 22 logical CPUs.
- Available: SentencePiece, PyYAML, tqdm, rouge-score, NumPy, Matplotlib.
- No CUDA/NVIDIA GPU. Full multi-epoch training will not be started automatically.

## Implementation order

1. Validate the three shared splits and write a versioned validation report.
2. Train a 16k SentencePiece BPE tokenizer using train text/summary only; record checksum,
   special IDs, token lengths, truncation rates, and UNK rate.
3. Implement JSONL Dataset, dynamic-padding collator, truncation, masks and target shifting.
4. Implement shared GRU encoder/decoder, optional Bahdanau attention, greedy and beam search.
5. Implement configuration-driven training, token-weighted loss, ROUGE validation,
   checkpoint/resume, AMP when CUDA is available, early stopping and history.
6. Implement evaluation, Lead-1, inference API/CLI, timing and result aggregation.
7. Add baseline, attention, ablation, tuning and decoding configurations.
8. Run unit tests and CPU smoke test; run a small real-data overfit check if practical.
9. Add a lightweight orchestration notebook, README commands and implementation report.

## Safety and experiment policy

- Never modify raw data or shared split files.
- Never use validation/test to train SentencePiece.
- Never select checkpoints or hyperparameters on test data.
- Never download pretrained models or embeddings.
- Never fabricate metrics, predictions, checkpoints or figures.
- Do not commit full-text data, tokenizer binaries, checkpoints or model outputs.
