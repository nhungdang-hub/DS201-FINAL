# I44D — Ablation Analysis & Failure Diagnostics

DS201 · TV2 · mT5-small · exploratory validation pilot (300 paired IDs)

## 1. Scope and verification

CPU-only analysis of I44B inputs, I44C results, I42 CAD and I42C guarded CAD artifacts. All four ZIPs pass CRC; 25 input manifest hashes and 7 I44C output hashes match; I44C records the exact input ZIP SHA-256. All prediction arms have the same 300 unique IDs, exact references and sources. CAD1 matches the historical rows. The recorded preflight passes 24 checks; 36 untruncated rows have exact CAD1 versus joint token IDs and IS1b versus baseline headlines. ROUGE-1/2/L independently recalculated using the bundled group evaluator; all four arm means match I44C within 1e-9 points. BERTScore means reaggregated from saved per-example values, not model re-inference. Same joint/CAD1 predictions differ by at most 1.526e-5 BERTScore points. No factuality forms, answer keys or test data were read.

## 2. Paired effects (points on 0–100 scale)

| Contrast | Mean | Paired 95% bootstrap CI |
|---|---:|---|
| IS1b − baseline, ROUGE-L | −0.2404 | [−1.6874, 1.0828] |
| CAD1 − baseline, ROUGE-L | −0.9359 | [−2.2608, 0.3676] |
| Joint − baseline, ROUGE-L | −1.0797 | [−2.5847, 0.3455] |
| Joint − IS1b, ROUGE-L | −0.8393 | [−2.1316, 0.4617] |
| Joint − CAD1, ROUGE-L | −0.1438 | [−1.6111, 1.3231] |
| IS × CAD interaction, ROUGE-L | +0.0966 | [−1.6096, 1.8440] |
| Joint − baseline, BERTScore | −0.6247 | [−1.1163, −0.1428] |
| IS × CAD interaction, BERTScore | +0.1181 | [−0.4154, 0.6507] |
| G04 − CAD1, ROUGE-L | −0.0507 | [−0.8810, 0.7760] |

Paired percentile bootstrap, 10,000 resamples, seed 42, pilot ID order; exploratory, unadjusted intervals, not proof of equivalence. Joint wins/ties/losses = 110/68/122, CAD1 = 105/81/114. Identical headline to baseline: CAD0 and G01 300/300, CAD1 59/300, joint 48/300. Joint has no demonstrated advantage on pilot. The numerical decline in BERTScore has an unadjusted CI below zero; factuality is not established by BERTScore.

## 3. Failure diagnostics

| Alpha | ROUGE-L | Mean regex word tokens | Repeated bigram titles | Hit generation limit |
|---:|---:|---:|---:|---:|
| 0 | 27.2766 | 13.023 | 20 | 0 |
| .25 | 26.3407 | 13.367 | 35 | 0 |
| .5 | 25.7234 | 14.137 | 56 | 2 |
| 1 | 24.2667 | 15.110 | 79 | 4 |
| 2 | 20.8889 | 17.683 | 117 | 13 |

Repeated bigram = at least one repeated adjacent pair of regex tokens in a prediction using group normalization; this is a surface proxy, not an error annotation. Reference mean length 14.343 regex tokens. Joint 45/300 repeated-bigram titles vs CAD1 35/300 and IS1b 23/300; this does not establish causation. Recorded mean latency baseline 682.91 ms, CAD1 1344.75 ms, joint 1315.37 ms; separate historical runs, no new controlled efficiency comparison. CAD0 custom decoder is also slower than native baseline because implementations differ.

Guard preflight records five selected high-alpha failure prefixes (alpha 1/2). The watched tokens have contextual probability approximately 0.00000110%–0.10484%, fused 63.58%–82.31%, and are all masked with both guards. This proves a mechanism can amplify implausible tokens at selected prefixes; it does not estimate frequency at alpha .25 or prove factuality improvement. G04 at alpha .25 fails to demonstrate ROUGE-L improvement over CAD1.

## 4. Heterogeneity and limitations

| Source token group | n | IS1b ΔRL | CAD1 ΔRL | Joint ΔRL |
|---|---:|---:|---:|---:|
| <=768 | 36 | 0 | −1.484 | −1.484 |
| 769–1024 | 53 | +0.054 | −1.111 | −2.447 |
| >1024 | 211 | −0.355 | −0.798 | −0.667 |
| truncated overall | 264 | −0.273 | −0.861 | −1.025 |

CAD1 delta by source: DanTri −0.459 (n=92), TuoiTre −1.607 (n=102), VnExpress −0.704 (n=106); intervals contain zero. Full subgroup bootstrap in stratified_effects.csv. Descriptive Pearson r with CAD1 ΔRL: source token length +.0209, baseline headline regex length −.1053. No convincing evidence to gate CAD by those features. Reference-dependent oracle choosing better of baseline/CAD1 adds +2.9506 RL on this same pilot; NOT a deployable policy or generalization estimate. No reference-based gating permitted. Missing full source articles for all 300 cases in these input bundles; cannot adjudicate whether IS removed factual evidence, whether a changed headline is factually correct, or prove distribution shift. No full per-step distributions for every example; confidence/entropy gating not validated. Model-specific training/input mismatch and empty-context prior are hypotheses, not established causal explanations.

## 5. Decision recommendation (not group approval)

- No identified implementation defect requiring a patch; maintain checkpoint and source. Keep CAD v1/v2 as measured research and demo mechanisms. Do not expand the joint arm to full validation now; no pilot improvement.
- Adaptive CAD: NO-GO for immediate deployment or training a gate. Existing evidence does not validate a decision signal. Avoid further architecture complexity under deadline.
- Optional bounded I42D: fixed low-alpha CAD v1 at alpha=.10, no IS, same checkpoint, beam 3, 768 input tokens, 64 new tokens, FP32, same evaluator. Choose exactly 300 independent validation IDs outside pilot with seed 42 (predeclare deterministic sampling, compare frozen baseline by same ID, match dataset revision; use existing baseline predictions if compatible). Freeze alpha before seeing these results. No test tuning, no further alpha sweeps. If compute/time is scarce, skip this entirely. This is an exploratory confirmation of a predeclared new configuration, not proof of a universal optimum.
- Proposed stricter acceptance for proceeding: ΔRL >= +0.2, paired 95% CI lower bound >0, BERTScore not lower as a point estimate, and factuality evidence according to group protocol before claims of factual improvement or final adoption. Group must approve any protocol change. If not met, stop and retain native baseline pending group decision. Pilot factuality remains independent and unexamined; the new arm is not automatically covered by existing human ratings.
- Check I36 baseline test artifact before any final inference; reuse compatible results, no retraining. Final test only after method freeze. Report negative results transparently.

## 6. Reproduce

`python analyze_i44d.py --inputs <directory_with_four_original_zips> --output <output_directory>` (numpy required). Outputs aggregate-only CSV and JSON, no row-level headlines or answer key. The report includes additional interpretation of the recorded guard preflight. No GitHub write, no GPU execution, no new model implementation. Full GPU equivalence and BERTScore re-inference not performed in I44D.
