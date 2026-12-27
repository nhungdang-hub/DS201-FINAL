# I42B · Bàn giao và chạy Colab

Bản bàn giao gồm source Guarded CAD v2, cấu hình G01–G05, regression CPU, hai notebook và báo cáo chẩn đoán. Gói cài như overlay có file mới trên source I39. Giải nén I39 và I42B vào cùng checkout để dùng module từ repo. Bản notebook tự dàn source vào ổ tạm.

## Thư mục Drive

Tạo `MyDrive/DS201_I42B` và đặt đủ năm file sau. Dùng đúng tên cột trái, kể cả khi file tải về có hậu tố `(1)` hoặc `(2)`.

| Tên file | Dùng cho |
| --- | --- |
| `TV2_I42B_GUARDED_CAD_IMPLEMENTATION.zip` | Source v2 và notebook |
| `TV2_I39_CAD_IMPLEMENTATION.zip` | Source v1. Các bản cùng SHA-256 bắt đầu `39221131` đều dùng được. |
| `TV2_I42_CAD_PILOT_VERIFIED.zip` | Raw IDs, trace, preflight I40, và đối chứng CAD1/CAD2. Dùng bản SHA-256 bắt đầu `32b1628f`. |
| `TV2_I43_PILOT_INPUTS.zip` | Danh sách pilot, baseline và evaluator chung |
| `tv2_best_model.zip` | Checkpoint I29 đã dùng ở I32/I42. SHA-256 bắt đầu `467c349c`. |

Mở notebook từ ZIP I42B trong Google Colab. Chọn GPU, ưu tiên Tesla T4 để sát runtime I42. Colab cài Transformers 4.57.6 và SentencePiece 0.2.2, xác minh các file, rồi tải hai validation file đã ghim. Nếu vừa thay phiên bản trong runtime cũ, khởi động lại trước khi chạy cell import.

## Thứ tự chạy

1. Chạy `notebooks/DS201_TV2_I42B_Guarded_CAD_Preflight_COLAB.ipynb`. Notebook lưu từng phép kiểm vào `preflight/guarded_preflight.json`. Nó so 24 cặp raw ID guards-off với native HF và I40, chạy năm prefix chẩn đoán rồi chạy smoke G01–G05 trên một bài không truncation và một bài bị truncation. Chờ trạng thái `PASS`.
2. Chạy `notebooks/DS201_TV2_I42C_Guarded_CAD_Pilot_COLAB.ipynb` với cùng cấu hình và GPU runtime. Mỗi phương án xuất một JSONL 300 ID. Kết quả lưu ở `pilot/`. Mỗi năm mẫu, file partial được thay atomically. Khi mở lại cùng manifest, runner tiếp tục từ dòng đã lưu. Chạy một phiên ghi trên cùng thư mục Drive.
3. Dùng `pilot/TV2_I42C_GUARDED_CAD_PILOT_RESULTS.zip` sau khi run hoàn tất. ZIP gồm năm JSONL, ID pilot, CSV truncation, báo cáo preflight, metric summary, manifest và checksum. Các đối chứng lịch sử tham chiếu bằng SHA trong manifest.

Nếu Colab đổi GPU, torch hoặc phiên bản thư viện, dùng cấu hình runtime cũ để resume. Để chạy lại trên môi trường mới, giữ thư mục preflight/pilot của lần trước ở vị trí riêng rồi tạo preflight mới. Nếu preflight FAIL do sai raw IDs, báo cáo giữ ID đã khớp và khóa của cặp lỗi. Đối chiếu checkpoint và runtime I40 trước khi nghiệm thu beam.

## Đánh giá

Kết quả pilot gồm ROUGE-1/2/L và chênh lệch ROUGE-L bootstrap theo ID ghép cặp, 10.000 lần, seed 42. `pilot_metrics.json` có metric cho toàn bộ tập, nhóm bị cắt và nhóm không bị cắt. Bảng cũng lưu sentinel raw/hiển thị, trigram lặp, độ dài cực đại, latency và peak VRAM. Có thể đối chiếu riêng bằng `evaluation/compare.py` của TV3 với `--ids pilot_ids.json --trunc_csv truncation.csv --trunc_col truncated`.

Khi một cấu hình đạt tiêu chí pilot, kiểm định lại trên các mẫu validation ngoài 300 ID và dùng rubric factuality của nhóm trước khi chốt. BERTScore và factuality đang chờ evaluator/rubric chung. Kết quả từ hai notebook thuộc validation.

## Kiểm thử local

Từ checkout có cả I39 và I42B, dùng Python 3.11+, PyTorch, PyYAML, Transformers 4.57.6, SentencePiece 0.2.2 và pytest.

```bash
python -m pytest tests/contrastive_decoding tests/contrastive_decoding_v2 -q
```

Ca end-to-end CPU kiểm tra resume và xuất ZIP trên dữ liệu synthetic. Xác nhận I42B với trọng số thật bằng notebook GPU.
