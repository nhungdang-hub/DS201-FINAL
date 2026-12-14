# I14-QA · Git diff summary

**Repository** `nhungdang-hub/DS201-FINAL`

**Base** `484fa2ff1ebf79353e1e4adef37f1bc60581e2ef`

Overlay revised chứa **160 file**. So với cây Git thực ở base có **155 file thêm**, **5 file sửa**, 0 file xóa và 0 file đổi tên. So với ZIP I14 ban đầu có **8 file sửa**, **6 file thêm**.

Git diff được tạo bằng index tạm từ base, có tính cả file chưa track. `git diff --cached --check` chạy thành công. HEAD và index làm việc vẫn giữ nguyên. Mọi path thay đổi thuộc phạm vi TV2. Hai CSV I12 giữ byte CRLF trong ZIP. Git chuẩn hóa về LF theo thuộc tính của repository khi đưa vào index.

| Đường dẫn hoặc nhóm | Số file so với base |
|---|---:|
| `configs/mt5` | 17 |
| `constraints-mt5-kaggle.txt` | 1 |
| `models/mt5` | 8 |
| `notebooks` | 2 |
| `reports/mt5` | 120 |
| `requirements-mt5-kaggle.txt` | 1 |
| `scripts/mt5` | 9 |
| `tests/mt5` | 2 |

## Delta I14-QA so với overlay I14 đầu vào

| Trạng thái | File |
|---|---|
| Sửa | `models/mt5/evaluate.py` |
| Sửa | `models/mt5/inference.py` |
| Sửa | `notebooks/prepare_mt5_kaggle.ipynb` |
| Sửa | `reports/mt5/SOURCE_HANDOFF.md` |
| Sửa | `scripts/mt5/export_best.py` |
| Sửa | `scripts/mt5/length_analysis.py` |
| Sửa | `scripts/mt5/model_selection.py` |
| Sửa | `scripts/mt5/pack_best.py` |
| Thêm | `reports/mt5/I14_QA_CHANGELOG.md` |
| Thêm | `reports/mt5/I14_QA_Code_Review.md` |
| Thêm | `reports/mt5/I14_QA_GIT_DIFF_SUMMARY.md` |
| Thêm | `reports/mt5/I14_QA_TEST_RESULTS.json` |
| Thêm | `scripts/mt5/provenance.py` |
| Thêm | `tests/mt5/qa/test_i14_qa.py` |

## Danh sách Git paths so với base

`A` là file thêm, `M` là file sửa. Ba file core `model.py`, `tokenizer.py`, `train.py` đã khác base trong I14 đầu vào. Bản QA giữ nguyên các thay đổi đó.

```text
A  configs/mt5/best.yaml
A  configs/mt5/experiments/baseline.yaml
A  configs/mt5/experiments/length_1024.yaml
A  configs/mt5/experiments/length_1024_lr1e4.yaml
A  configs/mt5/experiments/length_128.yaml
A  configs/mt5/experiments/length_256.yaml
A  configs/mt5/experiments/overfit32.yaml
A  configs/mt5/experiments/pilot.yaml
A  configs/mt5/experiments/smoke.yaml
A  configs/mt5/experiments/v1_control_cefix.yaml
A  configs/mt5/experiments/v2_lr1e4.yaml
A  configs/mt5/experiments/v3_lr3e4.yaml
A  configs/mt5/experiments/v4_lr3e4_long.yaml
A  configs/mt5/kaggle_baseline.yaml
A  configs/mt5/kaggle_overfit32.yaml
A  configs/mt5/kaggle_pilot.yaml
A  configs/mt5/kaggle_smoke.yaml
A  constraints-mt5-kaggle.txt
A  models/mt5/checkpoints.py
M  models/mt5/evaluate.py
M  models/mt5/inference.py
A  models/mt5/kaggle.py
M  models/mt5/model.py
A  models/mt5/offline.py
M  models/mt5/tokenizer.py
M  models/mt5/train.py
A  notebooks/prepare_mt5_kaggle.ipynb
A  notebooks/train_mt5_kaggle.ipynb
A  reports/mt5/I06_HANDOFF.md
A  reports/mt5/I06_IMPLEMENTATION_REPORT.md
A  reports/mt5/I06_STUDY_NOTES.md
A  reports/mt5/I06_TEST_RESULTS.json
A  reports/mt5/I14_QA_CHANGELOG.md
A  reports/mt5/I14_QA_Code_Review.md
A  reports/mt5/I14_QA_GIT_DIFF_SUMMARY.md
A  reports/mt5/I14_QA_TEST_RESULTS.json
A  reports/mt5/I14_VERIFICATION.json
A  reports/mt5/SOURCE_HANDOFF.md
A  reports/mt5/experiments/baseline/checkpoint_storage.json
A  reports/mt5/experiments/baseline/history.json
A  reports/mt5/experiments/baseline/loss_curve.png
A  reports/mt5/experiments/baseline/model.json
A  reports/mt5/experiments/baseline/persistence.json
A  reports/mt5/experiments/baseline/rouge_curve.png
A  reports/mt5/experiments/baseline/run.json
A  reports/mt5/experiments/environment.json
A  reports/mt5/experiments/length_analysis/article_lengths.csv
A  reports/mt5/experiments/length_analysis/comparison_by_length.png
A  reports/mt5/experiments/length_analysis/comparison_by_source.png
A  reports/mt5/experiments/length_analysis/length_1024/metrics.json
A  reports/mt5/experiments/length_analysis/length_512/metrics.json
A  reports/mt5/experiments/length_analysis/stratified_metrics.csv
A  reports/mt5/experiments/model_selection/completion.json
A  reports/mt5/experiments/model_selection/current_best.json
A  reports/mt5/experiments/model_selection/experiment_summary.csv
A  reports/mt5/experiments/model_selection/input_length_comparison.png
A  reports/mt5/experiments/model_selection/length_1024/checkpoint_storage.json
A  reports/mt5/experiments/model_selection/length_1024/config.json
A  reports/mt5/experiments/model_selection/length_1024/history.json
A  reports/mt5/experiments/model_selection/length_1024/loss_curve.png
A  reports/mt5/experiments/model_selection/length_1024/model.json
A  reports/mt5/experiments/model_selection/length_1024/result.json
A  reports/mt5/experiments/model_selection/length_1024/rouge_curve.png
A  reports/mt5/experiments/model_selection/length_1024/run.json
A  reports/mt5/experiments/model_selection/length_1024/source_persistence.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/checkpoint_storage.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/config.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/history.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/loss_curve.png
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/model.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/result.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/rouge_curve.png
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/run.json
A  reports/mt5/experiments/model_selection/length_1024_lr1e4/source_persistence.json
A  reports/mt5/experiments/model_selection/length_128/checkpoint_storage.json
A  reports/mt5/experiments/model_selection/length_128/config.json
A  reports/mt5/experiments/model_selection/length_128/history.json
A  reports/mt5/experiments/model_selection/length_128/loss_curve.png
A  reports/mt5/experiments/model_selection/length_128/model.json
A  reports/mt5/experiments/model_selection/length_128/result.json
A  reports/mt5/experiments/model_selection/length_128/rouge_curve.png
A  reports/mt5/experiments/model_selection/length_128/run.json
A  reports/mt5/experiments/model_selection/length_128/source_persistence.json
A  reports/mt5/experiments/model_selection/length_256/checkpoint_storage.json
A  reports/mt5/experiments/model_selection/length_256/config.json
A  reports/mt5/experiments/model_selection/length_256/history.json
A  reports/mt5/experiments/model_selection/length_256/loss_curve.png
A  reports/mt5/experiments/model_selection/length_256/model.json
A  reports/mt5/experiments/model_selection/length_256/result.json
A  reports/mt5/experiments/model_selection/length_256/rouge_curve.png
A  reports/mt5/experiments/model_selection/length_256/run.json
A  reports/mt5/experiments/model_selection/length_256/source_persistence.json
A  reports/mt5/experiments/overfit_analysis/acceptance.json
A  reports/mt5/experiments/overfit_analysis/ce_diagnostic.json
A  reports/mt5/experiments/overfit_analysis/f01_comparison.csv
A  reports/mt5/experiments/overfit_analysis/learning_rate_experiment_summary.csv
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/best_metrics.json
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/config.json
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/final_metrics.json
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/history.json
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/loss_curve.png
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/pretrained_metrics.json
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/rouge_curve.png
A  reports/mt5/experiments/overfit_analysis/v1_control_cefix/run.json
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/best_metrics.json
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/config.json
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/final_metrics.json
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/history.json
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/loss_curve.png
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/pretrained_metrics.json
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/rouge_curve.png
A  reports/mt5/experiments/overfit_analysis/v2_lr1e4/run.json
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/best_metrics.json
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/config.json
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/final_metrics.json
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/history.json
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/loss_curve.png
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/pretrained_metrics.json
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/rouge_curve.png
A  reports/mt5/experiments/overfit_analysis/v3_lr3e4/run.json
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/best_metrics.json
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/config.json
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/final_metrics.json
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/history.json
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/loss_curve.png
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/pretrained_metrics.json
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/rouge_curve.png
A  reports/mt5/experiments/overfit_analysis/v4_lr3e4_long/run.json
A  reports/mt5/experiments/pilot/acceptance.json
A  reports/mt5/experiments/pilot/checkpoint_storage.json
A  reports/mt5/experiments/pilot/history.json
A  reports/mt5/experiments/pilot/loss_curve.png
A  reports/mt5/experiments/pilot/model.json
A  reports/mt5/experiments/pilot/persistence.json
A  reports/mt5/experiments/pilot/rouge_curve.png
A  reports/mt5/experiments/pilot/run.json
A  reports/mt5/experiments/pilot_decoding/beam1/metrics.json
A  reports/mt5/experiments/pilot_decoding/beam3/metrics.json
A  reports/mt5/experiments/pilot_decoding/beam5/metrics.json
A  reports/mt5/experiments/pilot_decoding/decoding_comparison.csv
A  reports/mt5/model_handoff/README.md
A  reports/mt5/model_handoff/config.json
A  reports/mt5/model_handoff/export_verification.json
A  reports/mt5/model_handoff/generation_config.json
A  reports/mt5/model_handoff/manifest.json
A  reports/mt5/model_handoff/runtime_versions.json
A  reports/mt5/model_handoff/training_config.json
A  reports/mt5/model_handoff/validation_metrics.json
A  requirements-mt5-kaggle.txt
A  scripts/mt5/ce_diagnostic.py
A  scripts/mt5/export_best.py
A  scripts/mt5/inference_handoff.py
A  scripts/mt5/kaggle_environment.py
A  scripts/mt5/length_analysis.py
A  scripts/mt5/model_selection.py
A  scripts/mt5/overfit_diagnostic.py
A  scripts/mt5/pack_best.py
A  scripts/mt5/provenance.py
A  tests/mt5/qa/test_i14_qa.py
A  tests/mt5/test_offline.py
```
