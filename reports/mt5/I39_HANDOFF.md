# I39 · Context-Aware Decoding

Bản bàn giao gồm module CAD dùng chung, adapter T5/mT5, bộ kiểm thử CPU, cấu hình pilot và hai notebook Colab. Giải nén ZIP từ thư mục gốc của `DS201-FINAL`. Các đường dẫn trong ZIP bám cấu trúc repo tại `385709a79d8f6a46c183f729595c12e8f512dd2c`.

| Người nhận | Phần có thể dùng ngay |
| --- | --- |
| TV3 | Dùng `T5CADAdapter` cho checkpoint ViT5 hiện có và đối chiếu CAD0 với baseline ViT5 trước khi chạy alpha dương. Xem `CAD_INTEGRATION_GUIDE.md`. |
| TV1 | Dùng interface `CADAdapter` và mẫu GRU. Khi ghép với IS, truyền văn bản đã chọn vào nhánh context và giữ task prefix của mô hình ở nhánh no-context. |
| TV2 | Chạy notebook preflight I39 bằng checkpoint I29 đã dùng ở I32. Sau khi có preflight PASS, chạy notebook I42 trên 300 ID validation. |

## Colab

Chuẩn bị thư mục `MyDrive/DS201_I39` với ba file dưới đây. Tên file trong Drive phải khớp với bảng. Các notebook tự mount Drive, giải nén mã và dữ liệu pilot vào ổ tạm. Mở notebook từ ZIP trên Colab và chọn GPU, ưu tiên Tesla T4 theo protocol nhóm.

| File trong Drive | Nguồn |
| --- | --- |
| `TV2_I39_CAD_IMPLEMENTATION.zip` | Bản bàn giao này |
| `TV2_I43_PILOT_INPUTS.zip` | Gói pilot đã bàn giao, có `pilot_ids.json`, `baseline_pilot.jsonl` và evaluator. Đổi tên bản tải có hậu tố `(1)` về tên bên trái nếu cần. |
| `tv2_best_model.zip` | ZIP chứa trọng số I29 768, seed 42, epoch 5 đã dùng trong I32/v4. SHA-256 `467c349cfe30f38194978642d08487f25da54f22a1f0e3652eb304cbf404f8f1`. Dùng lại bản lưu từ I32 hoặc nguồn Drive đã cấu hình trong notebook I32. |

1. Chạy `notebooks/DS201_TV2_I39_CAD_Preflight_COLAB.ipynb` từ đầu đến cuối. Cho phép Colab tải đúng hai file `validation.jsonl` theo revision đã ghim. Nếu vừa thay phiên bản thư viện trong runtime đang hoạt động, khởi động lại runtime trước khi chạy các cell import.
2. Mở `MyDrive/DS201_I39/preflight/preflight.json` và kiểm tra trạng thái `PASS`. Mỗi nhóm độ dài lấy sáu ID đầu tiên theo thứ tự danh sách pilot.
3. Chạy `notebooks/DS201_TV2_I42_CAD_Pilot_COLAB.ipynb` với cùng phiên bản mã, GPU và môi trường phần mềm đã ghi trong preflight. Nếu Colab đổi runtime, chạy lại preflight với runtime mới. Để tiếp tục pilot đang dở, dùng runtime khớp với manifest của lần chạy đó. Khi đổi môi trường đo, lưu lại thư mục kết quả trước rồi khởi tạo lần đo mới.
4. Đợi `pilot/pilot_manifest.json` chuyển sang `COMPLETE`. Mỗi cấu hình xuất 300 dòng theo thứ tự pilot và một SHA-256. Các file `.partial.jsonl` lưu tiến độ mỗi năm mẫu. Chạy từng notebook pilot một phiên trên cùng thư mục Drive để tránh hai phiên ghi cùng file.

`TV2_I29_768_EXPORT_KIT.zip` cung cấp metadata và script export. Trọng số cần lấy từ ZIP mô hình đã dùng trong I32. Các notebook đặt FP32, khóa phiên bản Transformers và SentencePiece, tắt TF32 và ghi lại thông tin môi trường. Đo latency từ lúc tokenize đến khi hoàn tất văn bản dự đoán, đồng bộ GPU trước và sau. VRAM là peak allocated. CAD recompute-prefix và baseline I32 có chi phí decoder khác nhau.

## Đánh giá

Dùng `evaluation/compare.py` và `evaluation/metrics.py` nguyên bản từ gói I43. Truyền CSV truncation do pilot xuất để giữ đúng tokenizer và giới hạn 768 của mT5.

```bash
python evaluation/compare.py baseline_pilot.jsonl pilot/predictions_val_CAD2.jsonl --ids pilot_ids.json --trunc_csv pilot/truncation.csv --trunc_col truncated --id_col id
```

Thay `CAD2` bằng từng phương án cần chấm. `reference` và `source` trong dự đoán lấy từ revision nhóm đã audit. `cad0_mismatch.json` ghi ID, token đã sinh và hai tiêu đề nếu CAD0 khác baseline lịch sử. Dùng báo cáo lỗi để đối chiếu checkpoint, tokenizer và runtime trước khi nghiệm thu beam mT5.

## Kiểm thử CPU

Với một môi trường PyTorch CPU, cài riêng `transformers==4.57.6`, `sentencepiece==0.2.2` và `pytest`. Chạy từ thư mục gốc của repo.

```bash
python -m pytest tests/contrastive_decoding -q
```

Kết quả đã chạy và điều kiện chưa xác minh nằm trong `I39_TEST_RESULTS.json`.
