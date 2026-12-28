# mT5 final test — TV2

Primary: IS0, beam 3, I29, 768 input tokens, FP32, max new tokens 64. Comparison: IS1b head-tail 70/30, no CAD. 3,000 matched test IDs per branch.

| Metric | IS0 | IS1b | Delta | 95% CI |
|---|---:|---:|---:|---|
| rouge1 | 30.6771 | 30.7122 | +0.0351 | [-0.4056, +0.4704] |
| rouge2 | 17.7560 | 17.9319 | +0.1760 | [-0.1884, +0.5326] |
| rougeL | 27.7567 | 27.8627 | +0.1060 | [-0.3045, +0.5165] |
| bertscore | 75.3106 | 75.3247 | +0.0141 | [-0.1160, +0.1439] |

All confidence intervals include zero. IS0 remains primary; IS1b is the fixed comparison branch. No test-driven model selection. Test factuality not evaluated.

Original I45B/I45C ZIPs included unchanged. ROUGE and paired bootstrap recomputed on CPU; BERTScore reaggregated from saved per-ID scores. 365 nontruncated headlines match exactly. Latency 640.291 vs 648.197 ms from separate T4 sessions; peak allocated 1230.6 MiB in both. See audit and subgroup table.

The IS1b comparison was proposed before baseline test scores were viewed; group-wide formal approval timing not independently verified.
