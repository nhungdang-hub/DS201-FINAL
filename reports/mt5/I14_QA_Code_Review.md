# I14-QA · Code review trước khi push


**Đề tài** Vietnamese News Headline Generation Using Deep Learning

**Phạm vi** TV2, mT5-small, `nhungdang-hub/DS201-FINAL`

**Base đã kiểm tra** `484fa2ff1ebf79353e1e4adef37f1bc60581e2ef`

**Trạng thái** Đã sửa và kiểm thử CPU. Chờ RCC nghiệm thu.

Tôi đọc source trong overlay I14 và checkout repository tại đúng base, đối chiếu với source khôi phục và notebook Kaggle 91 cell. SHA256 của ZIP đầu vào khớp bản QA gửi kèm (`c3d0282cf66f14a445eb3faf6fa2b63d01e1d7e148ba9b73696990354cff9886`). Ba finding có thể tái hiện bằng Git hoặc fixture CPU được kiểm tra lại trên source cũ. Các ghi nhận về GPU và trọng số lịch sử được đối chiếu từ bằng chứng bàn giao.

## Findings

| Finding | Mức độ và vị trí bản cũ | Bằng chứng kiểm tra độc lập | Bản sửa và test |
|---|---|---|---|
| **QA-01 · Git archive overlay** | **High** · `notebooks/prepare_mt5_kaggle.ipynb`, cell `i06-04` | Dùng đúng danh sách path I06 trong handoff để chạy `git archive`. Cell cũ từ chối entry `configs/` trên worktree thực ở `b91ee08` trước khi extract. | Cell revised chỉ chấp nhận directory entry là thư mục cha của file đã qua allowlist. Kiểm tra toàn bộ ZIP trước khi extract, gồm path traversal, symlink trong archive và cây đích, kiểu entry, file ngoài phạm vi và HEAD. Regression `test_preparation_accepts_real_git_archive` cùng 8 ca từ chối. Chạy lại cell trên worktree thực, bao gồm lệnh `models.mt5.kaggle source`, thành công. |
| **QA-02 · Experiment provenance** | **High** · `scripts/mt5/model_selection.py:36–43,211–253` | Controller cũ qua bước kiểm tra baseline có persistence hợp lệ mà chưa đọc Input hiện tại. Tái hiện với checkpoint tổng hợp và Input khác manifest. Dùng storage guard để dừng trước bất kỳ training nào. Nhánh cache cũ so config và hash đã ghi, rồi dùng history. | `model_selection.py:39–42,185` dùng cùng bộ kiểm tra provenance cho baseline và run đã hoàn tất. `provenance.py:82` kiểm tra persistence, dataset/model/Input manifest, config, CUDA BF16, đủ số dòng, số update và quan hệ run ID / best / last / history. Candidate được kiểm hash và publish qua atomic replace. Tests xác nhận cặp hợp lệ, từ chối checkpoint khác identity kể cả khi cập nhật lại persistence, từ chối sai protocol, và xác nhận CLI dừng trước khi tạo study/scratch. |
| **QA-03 · Package consistency** | **High** · `scripts/mt5/pack_best.py:19–48` | Packer cũ thành công khi đổi `current_best.json` thành ROUGE-L `0.99`; ZIP đồng thời chứa `unexpected.txt`. Fixture dùng bằng chứng study lịch sử và asset giả. | `pack_best.py:38,130` đối chiếu selected metadata, config train và run, history, bảng study, checkpoint SHA có trong persistence và báo cáo export. Kiểm tra allowlist chính xác và hash mọi asset export, gồm runtime metadata. Kiểm lại hash của member đã ghi trước khi publish ZIP và checksum. Test thành công với full manifest và các ca từ chối metric/epoch mâu thuẫn, file/thư mục lạ, symlink, export config khác, history/asset hỏng, hash lệch và xác minh thiếu. |
| **QA-04 · Prediction provenance** | **Medium** · `scripts/mt5/length_analysis.py:35–54` và `models/mt5/evaluate.py`, báo cáo sau vòng infer | Phân tích cũ so ID và reference. `metrics.json` lịch sử thiếu liên kết SHA với prediction, config và checkpoint. Notebook gốc cell 84 ghi và kiểm hai SHA256 checkpoint I12 riêng. | `evaluate.py:70` ghi provenance từ checkpoint thực sự được generator nạp, SHA256 của checkpoint/config/predictions và protocol thực thi. `length_analysis.py:13` đối chiếu hai checkpoint có SHA lịch sử, config, Input, split, số dòng, batch 8, greedy CUDA BF16, ID/reference/source trước khi tổng hợp. Regression producer–consumer và ca từ chối split/beam/precision/count sai, hash hoặc identity lệch, reference bị đổi kể cả khi cập nhật hash. |
| **QA-05 · Export portability** | **Medium** · `scripts/mt5/export_best.py:40–48`, `scripts/mt5/pack_best.py:22,30,39` | Export dùng input length 1024, LR 3e-4 và checkpoint epoch 5. Packer lấy cứng thư mục `length_1024`. Handoff cũ gọi hai entry point như bước kế tiếp của một study mới. | Giới hạn CLI vào checkpoint thắng cuộc lịch sử, gắn với config `best.yaml`, SHA256 và metrics đã ghi. Kiểm tra SHA trước khi load, yêu cầu đủ điều kiện CUDA BF16 và đặt output ngoài Input. Packer dùng bằng chứng study đã công bố. `test_historical_export_rejects_another_checkpoint` xác nhận từ chối checkpoint khác trước khi tạo output. Export thật ghi nhận `NOT_RUN`. |

## Kiểm tra bổ sung

| Hạng mục | Kết quả |
|---|---|
| Cấu trúc và import | Phần orchestration I14 ở `scripts/mt5/`. Evaluator chỉ bổ sung metadata của generator. Các kiểm tra dùng loader và checkpoint API hiện có. I06 stage xử lý test trực tiếp dưới `tests/mt5/`, còn test I14 nằm trong `tests/mt5/qa/` và chạy từ checkout tích hợp. |
| Config và phương pháp | Cả năm cấu hình và history full-scale khớp bảng study. Best lịch sử là mT5-small, input 1024, LR 3e-4, epoch 5, validation ROUGE-L **0.26967994370236054**. I12 giữ nguyên bảng stratified, đối chiếu lại weighted aggregates theo nguồn và nhóm độ dài. |
| Checkpoint và storage | Core `train.py`, `checkpoints.py`, `kaggle.py`, `offline.py`, `model.py`, `tokenizer.py` khớp từng byte với source Kaggle khôi phục. Kiểm tra 36 checksum của run evidence và 8 checksum file model handoff có mặt. 12 member checkpoint trong các persistence manifest không có trong source handoff. Controller giữ ngưỡng free space 8 GiB cho study và 32 GiB cho scratch. |
| Scope và Git | So diff với Git tree thực tại `484fa2f`. TV1, TV3, dataset/preprocessing chung và config thực nghiệm giữ nguyên. Xem danh sách đầy đủ trong `I14_QA_GIT_DIFF_SUMMARY.md`. |
| Secrets và trọng số | Rà ZIP theo path, loại file, kiểu entry và các mẫu credential phổ biến. Không phát hiện secrets, symlink, weight, wheelhouse, archive lồng hay payload dataset trong ZIP nguồn. Bảng đo và ID đã có trong evidence lịch sử được giữ nguyên. |

## Giới hạn nghiệm thu

- Kết quả cuối trên CPU là **111 passed, 0 failed, 0 skipped**. 43 ca là regression I14-QA, dùng Git archive thật hoặc fixture tổng hợp. Cấu hình CPU và phân loại test có trong `I14_QA_TEST_RESULTS.json`.
- Các lần chạy thật trên Kaggle GPU cho Model Selection, re-evaluation I12 và export revised là `NOT_RUN`. External resume và kiểm tra trọng số được lưu độc lập là `NOT_VERIFIED`. Test resume tổng hợp chạy giữa thư mục local.
- Dữ liệu validation và model weight thật cần được cung cấp qua sealed Input gốc, cùng checkpoint lịch sử để đối chiếu kết quả ngoài CPU. Official test set, full training, commit và push không được thực hiện trong lượt này.
