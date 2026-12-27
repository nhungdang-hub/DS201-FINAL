# I46H — Visualization trace export

## Run in Colab
1. Create `MyDrive/DS201_I46H/`, upload `TV2_I46H_TRACE_EXPORTER.zip` (no extraction).
2. Keep existing `MyDrive/DS201_I42B/TV2_I43_PILOT_INPUTS.zip` and `tv2_best_model.zip`. If either file is absent, the notebook checks `DS201_I39/` and `DS201_I46H/` as alternatives. It does not download or duplicate the checkpoint.
3. Open `DS201_TV2_I46H_Visualization_Trace_COLAB.ipynb`; choose a GPU runtime and Internet access. Run all.
4. The final cell verifies the output ZIP and prints `COMPLETE`. Return `MyDrive/DS201_I46H/TV2_I46H_VISUALIZATION_TRACES.zip`. If a run fails, return its error and `trace/manifest.json`. There is no automatic resume: this small export starts over.

## Scope
- Frozen I29 mT5 checkpoint verified by SHA-256 and metadata; pinned validation revisions verified by existing I39 checks.
- Two articles outside the 300 shared pilot IDs, selected deterministically by seed 42 and input token length before generation; no selection based on results or references. No test access, no tuning, no factuality evaluation.
- Baseline, vanilla CAD 0.25, vanilla CAD 2.0 (stress), guarded CAD 2.0 (stress comparison), guarded CAD 0.25, and illustrative IS4a + guarded CAD 0.25. These are demonstration settings, NOT selected final model settings or evidence of aggregate improvement.
- Frozen I39 and I42B search used as oracles. Separate observed copies capture actual active, expanded, pruned and finished hypotheses. Each case must match production decoder raw token IDs and cumulative scores; baseline must also match Hugging Face generate IDs.
- Stored top 8 of each probability distribution per active beam, plus actual considered expansions, exact logits, normalized log-probabilities, legality/plausibility/kept flags, and finite top-2*beam expansions. This is not an exhaustive vocabulary lattice. All probability values come from actual model computations, no synthetic model values in output.
- Encoder embeddings and hidden-state slices: first up to 40 token positions and first 32 dimensions. Encoder attention: first/last layers, first two heads, first up to 40 positions. Decoder attention: teacher-forced recorded winning path, first up to 40 queries, full encoder key positions for cross attention, first/last layers and first two heads. These are measured slices, not all weights, not Q/K/V projections, not causal attribution. Context and empty branches use the same winning prefix for each method's decoder attention view.
- Input selection: actual selected text and exact tokenized encoder input, source sentences and selector metadata; selected sentence indices can include clipped sentences.
- Replay data contains actual articles, outputs and method labels. Keep the original pilot answer key private. Nonpilot examples minimize interference with current blind pilot factuality annotation; any future blind sample overlapping these demo articles should not be exposed before annotation.

## Output schema
`manifest.json`: runtime, data/checkpoint/source provenance, method settings, per-case hashes, status. `case_01.json`, `case_02.json`: article, source, reference, selection metadata, encoder artifacts, six measured runs, raw IDs/labels, per-step frames and attention arrays. Values masked to negative infinity are JSON null. No GPU performance benchmarking is intended; instrumentation adds overhead.

## Verification
CPU: three tests passed with synthetic score tensors (8 search-oracle comparisons across both search policies, beam widths 1/3, early stopping on/off; deterministic case selection; strict JSON serialization). Transformers is absent in the verification environment; a minimal import stub was used only to import existing modules for CPU tests. GPU checkpoint, attention capture, and actual end-to-end export remain untested. Notebook is syntactically checked. No changes to production decoder files and no Git push.
