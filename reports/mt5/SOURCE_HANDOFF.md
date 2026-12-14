# TV2 source handoff — I14

## Trạng thái bàn giao

I14-QA đã sửa QA-01 đến QA-05 trên overlay TV2. Base để review Git diff là `484fa2ff1ebf79353e1e4adef37f1bc60581e2ef` của `nhungdang-hub/DS201-FINAL`. Checkout chỉ chênh bốn file ViT5 so với base I06 `b91ee0846f06ed6fb2efbd3577e42760f9baa0b0`. RCC duyệt bản revised trước khi commit hoặc push. `I14_VERIFICATION.json` và các báo cáo I06 ghi lần kiểm định trước. Kết quả kiểm định bản này nằm trong `I14_QA_TEST_RESULTS.json`.

Nguồn lịch sử được khôi phục từ `TV2_SOURCE_HANDOFF.zip` (150 file) và notebook `ki-m-k-m-i-tr-ng.ipynb` (91 cell). ZIP bàn giao là overlay với đường dẫn tương đối từ repo root. Giải nén vào checkout riêng đúng HEAD trước khi xem diff. ZIP chỉ kèm source và bằng chứng thực nghiệm đã chọn lọc. Trọng số, wheelhouse, dataset, và output đầy đủ của notebook lưu riêng.

## Experimental results
- F01 V4: 32 training samples, LR 3e-4, 960 updates; best ROUGE-L 0.927719, final 0.903992, zero sentinel/empty outputs; memorization, not independent validation. Original V1 audit failed because CE compared different autocast contexts; corrected script passed. V2/V3/V4 diagnostic results are preserved in `experiments/overfit_analysis/`.
- Pilot: 1000 train/200 validation; local resume verified; external resume and independent checkpoint persistence NOT VERIFIED.
- All five full-scale trials used 24k train, 3k validation, seed 42, five epochs, 7500 updates, batch 16, BF16, greedy selection. Best configuration: 1024 tokens, LR 3e-4, epoch 5, R1/R2/RL 0.3034717893 / 0.1685813833 / 0.2696799437. 512 baseline RL 0.2603177472. Single seed, limited search, not global optimum or significance test.
- I12: same 3000 validation records, 512 vs 1024; largest gain +2.2267 pp for 513–1024 tokens; short group 104 samples, -0.3408 pp. Validation truncation 96.5333% vs 71.1%. Source-level ROUGE-L 1024: dantri 0.2645505, tuoitre 0.2932163, vnexpress 0.2500243. Same validation used for selection; no causal or held-out test claim.
- Export verification on 8 validation examples: exact generated IDs and predictions (greedy, BF16). Kaggle ZIP SHA256 `8426fa4b300088d83d6d9f8d686b7bb123b9653a92d7dd2181c04ab2b693f287`. Winning source checkpoint SHA256 `cb975e776b3771fc219acee37c5fd20b89571da22dbe5263e3eaf5baab8a2784`. The actual weights and ZIP are not present in the source handoff; hashes are reported by Kaggle, not reverified here. The external model package must be sent to TV3 separately.
- Test not evaluated. TV3 owns official decoding comparison. Beam 1/3/5 on Pilot is diagnostic only.

## Reproduce I06 without breaking pinned bundle identity
Giữ `BASE` của manifest format 1 tại `b91ee08`. Dùng thư mục checkout riêng tại commit đó làm `REPO`, và `I06_overlay.zip` làm `OVERLAY` trong `notebooks/prepare_mt5_kaggle.ipynb`. Cấu hình CPU preparation với Internet ON và phiên GPU với Internet OFF.

**Trước khi commit**, chạy từ repo root sau khi đã giải nén ZIP revised và kiểm tra HEAD `484fa2f`. Dùng Git index tạm để đóng gói đúng các file I06 từ working tree. Quy trình này giữ nguyên index làm việc và HEAD.

```bash
i06_paths=(
  models/mt5/checkpoints.py models/mt5/evaluate.py models/mt5/inference.py
  models/mt5/kaggle.py models/mt5/model.py models/mt5/offline.py
  models/mt5/tokenizer.py models/mt5/train.py
  configs/mt5/kaggle_baseline.yaml configs/mt5/kaggle_overfit32.yaml
  configs/mt5/kaggle_pilot.yaml configs/mt5/kaggle_smoke.yaml
  scripts/mt5/kaggle_environment.py tests/mt5/test_offline.py
  requirements-mt5-kaggle.txt constraints-mt5-kaggle.txt
)
i06_index_dir=$(mktemp -d)
(
  set -e
  export GIT_INDEX_FILE="$i06_index_dir/index"
  git read-tree HEAD
  git add -- "${i06_paths[@]}"
  i06_tree=$(git write-tree)
  git archive --format=zip -o ../I06_overlay.zip "$i06_tree" "${i06_paths[@]}"
)
git worktree add --detach ../DS201-I06-base b91ee0846f06ed6fb2efbd3577e42760f9baa0b0
```

Sau khi source đã có commit được RCC duyệt, có thể dùng trực tiếp `git archive --format=zip -o ../I06_overlay.zip HEAD "${i06_paths[@]}"` từ checkout tích hợp. Dùng preparation notebook revised cùng worktree ở legacy base. Source staging từ Git archive thật đã chạy qua trên CPU với HEAD thật của worktree. Các bước wheelhouse, asset download và seal Input đầy đủ nằm ngoài lần chạy này.

Dùng Input đã seal ban đầu cho các checkpoint cũ. Dựng lại bundle có thể đổi manifest hash và dẫn đến việc checkpoint bị từ chối. Chạy các entry point I14 từ repo tích hợp với venv I06 và Input cũ. Danh sách source đóng vào bundle I06 chỉ phục vụ I06. Các test I14 nằm dưới `tests/mt5/qa/` và chạy trên checkout tích hợp.

## Commands (repository root, I06 venv active)
Set offline environment via `models.mt5.offline.offline_env` as in I06 GPU notebook, including runtime and cache locations; no internet. Replace placeholder paths with real locations. Use `--allow-full` only for authorized full-scale training. Never rerun a completed run just for integration.

```bash
python -m models.mt5.train --config configs/mt5/experiments/baseline.yaml --output-dir /path/to/baseline --offline-input /path/to/bundle --allow-full
python -m models.mt5.kaggle persist /path/to/baseline
python -m scripts.mt5.ce_diagnostic /path/to/bundle configs/mt5/experiments/overfit32.yaml /path/to/ce_diagnostic.json
python -m scripts.mt5.overfit_diagnostic /path/to/bundle configs/mt5/experiments/overfit32.yaml /path/to/new_v4 3e-4 120
python -m scripts.mt5.model_selection --bundle /path/to/bundle --baseline /path/to/baseline --output-dir /path/to/study --scratch-dir /separate/scratch --allow-full
python -m scripts.mt5.export_best /path/to/historical/best_candidate.pt /path/to/original_bundle /path/to/new_export
python -m scripts.mt5.pack_best /path/to/new_export reports/mt5/experiments/model_selection /path/to/mt5_best_tv2.zip
```

`model_selection` đòi baseline đầy đủ và cùng identity với Input hiện tại. Sau khi kiểm tra checksum, nó đối chiếu config, protocol CUDA BF16, 24.000 train/3.000 validation, checkpoint best/last, run ID và history. Tiếp tục dùng hai thư mục study/scratch riêng với ngưỡng free space có sẵn là 8/32 GiB. Chạy một controller trên mỗi cặp thư mục. Với run dở dang, kiểm tra và khôi phục theo quy trình checkpoint I06 trước khi chạy lại.

`export_best` và `pack_best` dành riêng cho checkpoint lịch sử `length_1024`, epoch 5, hash `cb975e776b3771fc219acee37c5fd20b89571da22dbe5263e3eaf5baab8a2784`. Dùng checkpoint do nhóm tạo và Input gốc tương ứng. Export xác minh trên 8 mẫu validation bằng CUDA BF16 và ghi hash cho asset xuất. Packer dùng thư mục export mới và bằng chứng model selection kèm repo. Packer đối chiếu config, history, checkpoint hash và báo cáo xác minh. Gói mới dùng manifest và SHA256 riêng. Asset/model ZIP lịch sử lưu riêng để TV2 chuyển cho TV3. Kết quả chạy GPU end-to-end của entry point revised vẫn là `NOT_RUN`.

## Input Length Analysis

Dùng hai checkpoint lịch sử ghi trong evidence I12. Chạy evaluator revised vào thư mục mới, theo thứ tự dưới đây. Các lệnh chỉ đánh giá validation.

```bash
python -m models.mt5.evaluate --checkpoint /path/to/baseline/best.pt --offline-input /path/to/original_bundle --output-dir /path/to/new_analysis/length_512 --split validation --batch-size 8 --num-beams 1
python -m models.mt5.evaluate --checkpoint /path/to/historical/best_candidate.pt --offline-input /path/to/original_bundle --output-dir /path/to/new_analysis/length_1024 --split validation --batch-size 8 --num-beams 1
python -m scripts.mt5.length_analysis /path/to/original_bundle /path/to/new_analysis --checkpoint-512 /path/to/baseline/best.pt --checkpoint-1024 /path/to/historical/best_candidate.pt
```

Analysis yêu cầu mỗi `metrics.json` revised đi cùng `predictions.jsonl`, giải mã greedy CUDA BF16, đủ 3.000 dòng validation, và các hash tương ứng của checkpoint, config, Input và prediction. Các file metrics lịch sử thiếu provenance kiểu mới và bản khôi phục thiếu prediction JSONL đầy đủ. Kết quả I12 đã công bố được giữ nguyên. Lần QA này kiểm thử luồng metadata trên fixture tổng hợp.

## Giới hạn kiểm định

- `I14_QA_TEST_RESULTS.json` ghi số test CPU trên checkout đúng base và phạm vi fixture tổng hợp.
- Model Selection, I12 và export chưa chạy end-to-end trên GPU với checkpoint và Input thật. External resume và khả năng tải lại trọng số từ nơi lưu độc lập ở trạng thái `NOT_VERIFIED`.
- Official test set, full training, Git commit và push nằm ngoài lần kiểm định. TV3 phụ trách đánh giá giải mã chính thức.
