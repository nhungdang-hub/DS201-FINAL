# I44A — TV2 Experimental Inventory

Status: COMPLETE WITH BLOCKERS · 27/12/2026

## Scope and evidence

CPU-only audit. No inference, training, test selection, factuality grading, or GitHub writes. Reused original group ROUGE evaluator from tv2_common_decoding_v4.zip. Compared exact ID/reference/source and bytes of all 17 pilot prediction files against I42E inputs. Recomputed BERTScore aggregate from saved per-ID scores, not BERTScore model inference. No answer key read. ZIP CRC checked for eight source packages. SHA-256 source files in audit JSON. Checkpoint identity recorded in manifests; checkpoint weights not loaded.

## Full validation baseline

| Beam | N | ROUGE-1 | ROUGE-2 | ROUGE-L | ms/sample |
|---|---:|---:|---:|---:|---:|
| 1 | 3000 | 29.3887 | 16.5370 | 26.4059 | 650.09 |
| 3 | 3000 | 31.1273 | 18.0289 | 28.0204 | 683.19 |
| 5 | 3000 | 31.2725 | 18.2670 | 28.2004 | 728.18 |

Selected beam 3 per group delta=0.2: beam 5 gain 0.1800. Baseline 28.0204 on 3000, not 27.2766 on pilot. Original full validation input cap 768, 2584/3000 truncated.

## Pilot, 300 common validation IDs

| Method | RL | Δ RL | 95% CI | BERTScore | ms/sample | Same headline as baseline |
|---|---:|---:|---|---:|---:|---:|
| Baseline | 27.2766 | +0.0000 | [+0.0000, +0.0000] | 75.3372 | 682.91 | 300 |
| IS1a | 25.9928 | -1.2837 | [-2.6897, +0.0524] | 74.8564 | 706.26 | 81 |
| IS1b | 27.0362 | -0.2404 | [-1.6874, +1.0828] | 75.1198 | 697.07 | 100 |
| IS2 | 26.8615 | -0.4151 | [-2.0472, +1.1801] | 75.1485 | 751.26 | 71 |
| IS3 | 26.4899 | -0.7866 | [-2.4068, +0.8029] | 74.9334 | 850.48 | 71 |
| IS4a | 26.3889 | -0.8877 | [-2.2900, +0.4912] | 75.0840 | 684.28 | 76 |
| IS4b | 26.5510 | -0.7256 | [-2.0489, +0.5340] | 74.9877 | 678.43 | 88 |
| CAD0 | 27.2766 | +0.0000 | [+0.0000, +0.0000] | 75.3372 | 1337.13 | 300 |
| CAD1 | 26.3407 | -0.9359 | [-2.2608, +0.3676] | 74.8118 | 1344.75 | 59 |
| CAD2 | 25.7234 | -1.5532 | [-3.1031, -0.0092] | 74.5678 | 1379.58 | 18 |
| CAD3 | 24.2667 | -3.0098 | [-4.6070, -1.3916] | 73.9118 | 1423.27 | 3 |
| CAD4 | 20.8889 | -6.3877 | [-8.2217, -4.5681] | 71.7457 | 1645.06 | 1 |
| G01 | 27.2766 | +0.0000 | [+0.0000, +0.0000] | 75.3372 | 1401.95 | 300 |
| G02 | 27.0373 | -0.2392 | [-1.1446, +0.6650] | 75.2297 | 1423.69 | 178 |
| G03 | 26.3407 | -0.9359 | [-2.2608, +0.3676] | 74.8118 | 1408.23 | 59 |
| G04 | 26.2900 | -0.9866 | [-2.3515, +0.3275] | 74.8696 | 1425.04 | 67 |
| G05 | 25.8416 | -1.4349 | [-2.9287, +0.0808] | 74.6380 | 1437.59 | 25 |

CI recomputed with 10,000 paired bootstrap draws, seed 42, original pilot ID order (compare.py). Archived Guarded CAD CI may differ slightly because of different input ordering. Do not mix CI conventions. Point estimates unchanged. No multiplicity adjustment; exploratory only. BERTScore: bert-base-multilingual-cased layer 9, F1×100, idf=False, rescale=False. Latency historical, not new measurements.

## Evidence and missing experiments

| Stage | Evidence | Status |
|---|---|---|
| I29/I31 training/selection | Selected mT5 checkpoint 768, seed 42, epoch 5, LR 3e-4 | Reuse |
| I32 full val baseline | 3 beams × 3000; 9000 predictions | Verified, no rerun |
| I39/I40 preflight | preflight in I42 verified package | Prior GPU QA; no rerun |
| I42 CAD v1 | 5×300 = 1500 | Verified, no rerun |
| I43 IS | 6×300 = 1800 | Verified, no rerun |
| I42C Guarded CAD | 5×300 = 1500 | Verified, no rerun |
| I42E BERTScore | 17×300 including reused baseline | Verified saved aggregates and exact input bytes |
| I42E factuality | 216-row blank TV2 sheet (0 scored) | On hold; no human result |
| I44 full validation improved methods | No 3000-ID result files for IS/CAD/Guarded | Not verified / missing |
| I44 SG-CAD factorial ablation | No common pilot or full-val combination result | Missing |
| I36 baseline test | Notebook exists, no saved outputs or results ZIP found | Unverified; recover artifact before rerun |
| I45 final test | No verified result for frozen config | Pending group decision |
| I46H trace | 2 nonpilot cases, 12 runs, verified case hashes | Demo only, not comparative evidence |
| I46H3 demo | GitHub main 9327177ad90febee962ea7850ea3ebb7ed45922e | Published offline replay |
| I48 source | CAD v1/v2 packages and selector available locally; remote lacks methods/evaluation/experiments/outputs directories | Pending integration |

## Decisions requested from group (not frozen)

- No positive-alpha configuration or input selection exceeds baseline on both automatic metrics; actually none exceeds baseline on either. G01/CAD0 duplicate baseline predictions, and G03 duplicates CAD1 predictions on 300/300 IDs. G02 uses alpha=0 and plausibility filtering: not equivalent to native baseline (178/300 match). G04 vs CAD1: 192/300 identical, G05 vs CAD2: 152/300 identical. Do not claim all alpha=0 configurations equal baseline.
- Guard can mask implausible candidates at measured prefixes (I46H); this is not a factuality score or evidence of general factual improvement.
- Provisional recommendation if human evaluation is cancelled: retain IS0 + native beam 3 for mT5; obtain group approval, record protocol deviation and avoid claiming factual improvement. No need to expand rejected candidates solely to search for a winner.
- If group requires non-degenerate ablation, preregister one fixed IS candidate and one fixed positive-alpha CAD variant (e.g. IS1b for mT5 strongest IS by RL, or IS4a if a shared candidate is required; CAD1 or G04 for a specifically guarded research question). Do not treat G02 as positive CAD or reuse alpha=0 columns as measured improved runs. Four arms on same validation IDs: IS0/native; IS candidate/native; IS0/positive CAD; IS candidate/positive CAD. Use pilot data only when identical config, hashes, IDs, provenance; otherwise rerun affected arm. If full validation required, 3 new arms ×3000 =9000 predictions before reuse, 8400 if exactly 300 eligible predictions for each single-method arm can be reused. Combined arm missing even at 300 pilot. If limiting to pilot ablation, combined arm alone is 300 new predictions, with the two singles and baseline reused. All outcomes exploratory on selection set; report full validation vs pilot-excluded 2700 separately if promoted.
- Test is run only after final configuration and test-arm list frozen. If baseline test artifact exists, validate and reuse. Otherwise run native beam 3 on 3000 test. Do not use test for tuning. Confirm exact test revision/data before inference.
- Keep current demo; Live Mode optional, not blocking scientific evaluation. No retraining.

## I44B gate

1. Check if existing TV2_I36_TEST_RESULTS.zip exists on Drive/local. Do not rerun until checked.
2. Ask group whether they require positive-alpha ablation or accept documented negative pilot findings and baseline.
3. Prepare inference notebook for chosen scope, with manifest, exact ID checks, resume, and no test execution before freeze.
4. Confirm shared protocol for factuality, or document cancellation; rubric v2 alone supplies no scores.
5. Integrate method source and evidence after QA; no automatic push in I44A.

## Reproduction

Copy verify_inventory.py beside original ZIPs in /mnt/data (or set p in script to local artifact directory); Python + numpy. Outputs are aggregate data only. Source checksums in I44A_AUDIT.json. The script does not fetch GitHub; remote HEAD was independently checked during I44A.
