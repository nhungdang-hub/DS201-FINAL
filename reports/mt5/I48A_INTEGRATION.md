# mT5 decoding and visualization integration

Base repository: `nhungdang-hub/DS201-FINAL`, main `9327177ad90febee962ea7850ea3ebb7ed45922e`.

This source-only integration preserves the I31 training pipeline and I46H.3 offline presentation. No existing tracked path is replaced. The original CAD v1, Guarded CAD v2, shared IS and group evaluation algorithms are unchanged. IS is byte-identical in `methods/input_selection/input_selector.py` and the historical `visualization/input_selector.py` copy so I46H can be reproduced as originally exported. `evaluation/eval_bert_fact.py` is the exact I42E runner used for saved BERTScore, with explicit scorer settings and `--bert_only`/`--fact_only`.

## Entry points

| Task | Source |
|---|---|
| CAD v1 | `methods/contrastive_decoding/`, `scripts/mt5/i39_cad.py`, `configs/mt5/cad_pilot.yaml` |
| Guarded CAD | `methods/contrastive_decoding_v2/`, `scripts/mt5/i42b_guarded_cad.py`, `configs/mt5/guarded_cad_pilot.yaml` |
| Input selection | `methods/input_selection/input_selector.py` |
| Shared evaluation | `evaluation/metrics.py`, `evaluation/compare.py`, `evaluation/eval_bert_fact.py` |
| Trace export | `visualization/` (see its README) |
| Inventory verification | `scripts/mt5/verify_i44a_inventory.py --artifacts <private-archive-dir> --output <audit-dir>` |
| Offline demo | Existing `demo/mt5/I46_AI_Defending_Itself_Integrated.html` |

## Reproducing recorded experiments

Use the Colab notebooks in `notebooks/DS201_TV2_*.ipynb`, the original private input/source ZIPs named in those notebooks, and the frozen I29 checkpoint (SHA-256 `467c349cfe30f38194978642d08487f25da54f22a1f0e3652eb304cbf404f8f1`). They are archival runners, not one unified CLI. Do not rerun a completed experiment solely because the source is now in Git. In I32/I36/I43 public notebook copies, provide a locally available checkpoint ZIP at `MODEL_ZIP` or set the environment variable `DS201_CHECKPOINT_DRIVE_ID` before the configuration cell. The original Drive identifier and notebook outputs are not published; originals remain in the private archive. Source package ZIPs retain their original names and hashes and must not be rebuilt from a modified tree when a runner checks their exact ZIP hash.

For full local regression testing, use the repository's existing environment plus `transformers==4.57.6`, `sentencepiece==0.2.2`, `pytest`, `PyYAML`, `scikit-learn`, `datasets`, `numpy` and `bert-score==0.3.13` as required by each task. No GPU is needed for synthetic unit tests. Run from repository root:

```sh
python -m pytest -q tests/contrastive_decoding tests/contrastive_decoding_v2 visualization/test_observed.py tests/integration/test_decoding_integration.py
```

I48A syntax-checked source and notebook cells (excluding IPython shell/magic lines), reran validation tests and exercised synthetic algorithms. The Hugging Face adapter, full repository regression, BERTScore inference and GPU runs were not rerun because the current CPU environment lacks Transformers/datasets/BERTScore and cannot clone the remote. Historical I39/I42B reports are not new test evidence. See `I48A_TEST_RESULTS.json`.

## Results and publication policy

Aggregate results only are included in `reports/mt5/experiments/i32`, `i42e` and `i44a`. The 17-condition pilot is not a final test result. I36 test results were not located; no final method selection is made here. Factuality evaluation is still blind; retain original full predictions, per-example metrics, pilot IDs, annotation sheets, answer keys, detailed pilot diagnostic report/trace, and checkpoint archives outside the public repository. The exact Guarded CAD config retains five preselected CAD3/4 diagnostic ID/step/token tuples for reproducibility; it contains no headline or answer key. Do not publish pilot predictions before independent grading finishes. The already-published presentation uses separate nonpilot examples. Full reproducibility from Git alone is therefore intentionally deferred until grading and data-publication review are complete.

No new training/inference, changes to TV1/TV3 files, modifications to the I31 checkpoint, or automatic model selection. CAD v2 remains available for research and visualization even if the group uses CAD v1 for shared evaluation. I44B/I45 and final report remain pending.
