# DS201 · Sinh tiêu đề báo tiếng Việt

Dự án dùng nội dung bài báo từ VnExpress, Dân trí và Tuổi Trẻ để sinh tiêu đề. Bộ dữ liệu chung **v1.2-30k** gồm 30.000 bài. Kho lưu mã nguồn, cấu hình và báo cáo kiểm tra dữ liệu. Nhóm chưa công bố bảng điểm cuối cùng trên tập test trong kho này.

| Thành phần | Tình trạng trong kho | Tài liệu và cấu hình |
| --- | --- | --- |
| [Tiền xử lý](preprocessing/) | Chuẩn hóa, loại bài trùng, chia tập và kiểm tra dữ liệu. Bản 30k đã qua kiểm tra toàn vẹn. | [Cấu hình](configs/preprocessing.yaml) · [Báo cáo 30k](reports/dataset/v1.2-30k.json) |
| [TV1 · Seq2Seq GRU](models/seq2seq_gru/) | Có baseline và Bahdanau Attention. Đã thử trên mẫu nhỏ, còn bước so sánh hai mô hình trên toàn bộ tập huấn luyện. | [Notebook](notebooks/train_seq2seq_gru.ipynb) · [Thí nghiệm A1–A5](configs/seq2seq_gru/experiments/) · [Báo cáo](reports/seq2seq_gru/IMPLEMENTATION_REPORT.md) |
| [TV2 · mT5-small](models/mt5/) | Đã chốt 768 tokens, seed 42, Beam 4 trên validation. | [Cấu hình cuối](configs/mt5/best.yaml) · [Bàn giao I31](reports/mt5/I31_HANDOFF.md) · [Kết quả](reports/mt5/experiments/i31/README.md) |
| [TV3 · ViT5-base](models/vit5/) | Có mã huấn luyện và suy luận. Cả hai còn phụ thuộc vào `evaluation.evaluate`, hiện chưa có trong kho. | [Cấu hình](configs/vit5/config.yaml) |

## Cài đặt và kiểm thử

Dùng Python 3.11 trở lên. Chạy các lệnh PowerShell từ thư mục gốc của kho trong môi trường ảo. Chọn **một dòng** theo phần cần chạy.

| Phạm vi | Cài đặt | Kiểm thử ngoại tuyến |
| --- | --- | --- |
| Chỉ tiền xử lý | `python -m pip install -r requirements/preprocessing.txt` | `python -m pytest tests/preprocessing -q` |
| Tiền xử lý và GRU | `python -m pip install -r requirements.txt` | `python -m pytest tests/preprocessing tests/seq2seq_gru -q` |
| Thêm mT5 | `python -m pip install -r requirements/mt5.txt` | `python -m pytest tests -q -rs` |

Mỗi dòng đã bao gồm gói của dòng trước. Nên tạo môi trường riêng cho mT5 vì [tệp cài đặt](requirements/mt5.txt) cố định phiên bản Transformers và một số thư viện liên quan. Nếu dùng GPU, cài bản PyTorch phù hợp với máy trước, sau đó kiểm tra bằng `python -m pip check`.
**Lưu ý môi trường mT5:** Pipeline Kaggle Offline sử dụng một số cơ chế lưu checkpoint và khóa file dành cho Linux (`fcntl`, `os.O_DIRECTORY`). Khi kiểm thử trên Windows, khuyến nghị sử dụng Ubuntu WSL 2 với Python 3.12 và dependencies trong `requirements/mt5.txt`.

I14 Revised có 111/111 test đạt trên Ubuntu WSL 2 CPU. I31 có 122/122 test đạt trên Linux CPU, gồm 11 test mới. Xem [kết quả I31](reports/mt5/I31_TEST_RESULTS.json). I31 chưa chạy lại end-to-end trên Kaggle GPU.

## Dữ liệu dùng cho thí nghiệm

Mỗi dòng JSONL gồm `id`, `text`, `summary` và `source`. Đầu vào của mô hình là nội dung bài báo (`text`). Tiêu đề gốc (`summary`) là đầu ra mục tiêu. Trường `source` dùng để thống kê theo báo.

| Tập | Dân trí | Tuổi Trẻ | VnExpress | Tổng |
| --- | ---: | ---: | ---: | ---: |
| Train | 7.756 | 8.313 | 7.931 | **24.000** |
| Validation | 970 | 1.039 | 991 | **3.000** |
| Test | 970 | 1.039 | 991 | **3.000** |
| **Tổng** | **9.696** | **10.391** | **9.913** | **30.000** |

Nhóm lấy mẫu theo nguồn với seed 42 trong từng tập của [bản v1.1 gồm 90.782 bài](reports/dataset/v1.1.json). [Báo cáo v1.2-30k](reports/dataset/v1.2-30k.json) ghi nhận 30.000 ID duy nhất, không có ID hoặc nội dung trùng hoàn toàn giữa các tập. Giữ nguyên cách chia này khi so sánh các mô hình. Chọn checkpoint và cách giải mã trên validation, chỉ dùng test sau khi chốt cấu hình.

- **GRU** dùng `train.jsonl`, `validation.jsonl` và `test.jsonl` trong `data/versions/v1_2_30k/release/splits/`. Lấy ba tệp từ nguồn dữ liệu của nhóm và đối chiếu [SHA-256](reports/dataset/SHA256SUMS.txt). Dòng cuối là mã băm của tokenizer GRU đã phát hành.
- **mT5** tải `hnhung/DS201` từ Hugging Face theo [phiên bản cố định trong mã](models/mt5/data.py). Xem [kết quả kiểm tra](reports/mt5/validation.json) và [thống kê tokenizer](reports/mt5/dataset_stats.json).
- Kho Git không chứa bài báo toàn văn, tokenizer đã huấn luyện hoặc checkpoint. Lưu kết quả chạy tại `outputs/` để tránh ghi đè báo cáo đã công bố.

## Chạy Seq2Seq GRU

Kiểm tra ba tệp và tạo tokenizer SentencePiece BPE 16.000 mục. Tokenizer chỉ học từ train. Nếu `spm.model` đã có, lệnh thứ hai dùng lại tệp đó để tính thống kê.

```powershell
$splits = "data/versions/v1_2_30k/release/splits"
$out = "outputs/seq2seq_gru"
$tok = "$out/tokenizer_v1_2_30k"

python -m models.seq2seq_gru.data_audit --split-dir $splits --output "$out/audit.json"
python -m models.seq2seq_gru.tokenizer `
  --train "$splits/train.jsonl" --validation "$splits/validation.jsonl" --test "$splits/test.jsonl" `
  --output-dir $tok --vocab-size 16000
```

Chạy thử trên 4 mẫu train để kiểm tra luồng huấn luyện. Kết quả trên các mẫu này chỉ dùng để kiểm tra chương trình.

```powershell
python -m models.seq2seq_gru.train --config configs/seq2seq_gru/smoke.yaml `
  --train "$splits/train.jsonl" --validation "$splits/train.jsonl" `
  --tokenizer "$tok/spm.model" --output-dir "$out/smoke_v1_2_30k" `
  --max-train-samples 4 --max-val-samples 4
```

<details>
<summary>Thử nghiệm, huấn luyện đầy đủ, tiếp tục từ checkpoint và sinh tiêu đề</summary>

Dùng lại các biến PowerShell ở trên. Mỗi lần chạy dùng một thư mục kết quả riêng.

| [Cấu hình](configs/seq2seq_gru/) | Dữ liệu và tham số |
| --- | --- |
| `overfit32.yaml` | Dùng lệnh chạy thử với cùng 32 mẫu train cho cả hai đầu vào, đổi cả hai giới hạn thành 32 và đổi thư mục kết quả. |
| `pilot.yaml` | Dùng train và validation riêng, thêm `--max-train-samples 1000 --max-val-samples 200`. |
| `baseline.yaml` và `attention.yaml` | Huấn luyện đầy đủ lần lượt với GRU cơ sở và GRU có Bahdanau Attention. |

```powershell
$run = "attention"
$config = "configs/seq2seq_gru/$run.yaml"
$dir = "$out/${run}_v1_2_30k"
python -m models.seq2seq_gru.train --config $config `
  --train "$splits/train.jsonl" --validation "$splits/validation.jsonl" `
  --tokenizer "$tok/spm.model" --output-dir $dir
```

Đổi `$run` thành `"baseline"` để chạy mô hình cơ sở. Để tiếp tục một lần chạy, giữ nguyên cấu hình và thêm `--resume "$dir/last.pt"`. Sau khi có `best.pt`, có thể sinh tiêu đề và đánh giá trên validation.

```powershell
python -m models.seq2seq_gru.inference --config $config --checkpoint "$dir/best.pt" `
  --tokenizer "$tok/spm.model" --text "Nội dung bài báo cần sinh tiêu đề" --num-beams 3
python -m models.seq2seq_gru.evaluate --config $config --checkpoint "$dir/best.pt" `
  --tokenizer "$tok/spm.model" --data "$splits/validation.jsonl" `
  --output-dir "$out/validation/$run/beam3" --num-beams 3
```

- Để xử lý nhiều bài, thay `--text ...` bằng `--input-jsonl articles.jsonl --output-jsonl "$dir/predictions.jsonl"`. Mỗi dòng đầu vào cần `id` và `text`.
- So sánh greedy (`--num-beams 1`) và beam search (3 hoặc 5) trên validation. Đánh giá greedy với mô hình attention còn tạo bản đồ trọng số.
- Lệnh `evaluate` luôn ghi `test_metrics.json`. Khi đánh giá cuối, dùng `--data "$splits/test.jsonl"` và thư mục riêng như `"$out/final/$run/beam3"`. Chỉ tổng hợp kết quả cuối bằng `python -m models.seq2seq_gru.aggregate_results --outputs "$out/final" --output-dir "$out/tables"`.

</details>

## Chạy mT5-small

Dùng môi trường mT5 và bảo đảm có quyền truy cập dữ liệu cùng mô hình `google/mt5-small` trên Hugging Face hoặc đã có bản lưu cục bộ. Các lệnh sau kiểm tra dữ liệu rồi chạy thử trên 4 mẫu train và 2 mẫu validation.

```powershell
python -m models.mt5.data --output outputs/mt5/validation.json
python -m models.mt5.train --config configs/mt5/smoke.yaml --output-dir outputs/mt5/smoke
```

Tiếp theo, kiểm tra khả năng ghi nhớ 32 mẫu train, chạy thử trên 1.000 mẫu train và 200 mẫu validation, rồi kiểm tra khả năng tiếp tục từ checkpoint. [Hướng dẫn mT5](reports/mt5/Handoff.md) có lệnh cụ thể và điều kiện chạy toàn bộ dữ liệu. Xem thêm [báo cáo triển khai](reports/mt5/IMPLEMENTATION_REPORT.md).

### Kết quả mT5-small trên validation

| Giai đoạn | Input | Learning rate | Seed | Decoding và metric | ROUGE-1 / ROUGE-2 / ROUGE-L |
| --- | ---: | ---: | ---: | --- | --- |
| Winner lịch sử I14 | 1024 | 3e-4 | 42 | Greedy, metric TV2 lịch sử | 30,35 / 16,86 / 26,97 |
| Winner theo quy tắc của nhóm ở I23–I24 | 512 | 3e-4 | 42 | Beam 4, metric chung | 30,95 / 18,01 / 27,79 |
| **Cấu hình cuối I31** | **768** | **3e-4** | **42** | **Beam 4, metric chung** | **31,15 / 18,16 / 27,98** |

Cấu hình cuối dùng checkpoint epoch 5, tối đa 64 token sinh mới, length penalty 1,0, tắt sampling. Trong lúc huấn luyện, epoch tốt nhất được chọn bằng Greedy và metric lịch sử (thang 0–1). Bảng trên biểu diễn các điểm trên thang 0–100. Xem [bảng I14](reports/mt5/experiments/model_selection/experiment_summary.csv), [12 kết quả Beam 4](reports/mt5/experiments/i31/beam4_scores.csv) và [lịch sử huấn luyện 768/42](reports/mt5/experiments/i31/training/length_768_seed_42/history.json).

Ở seed 42, ROUGE-L của 1024 cao hơn 768 khoảng 0,053 điểm, CI 95% [−0,404, 0,488]. Nhóm chọn 768 theo chi phí quan sát thấp hơn. Phân tích ba training seed 42–44 mang tính bổ sung và kiểm tra equivalence chỉ mang tính thăm dò. Factual review do AI thực hiện trên 40 bài validation. Benchmark TV2 chạy trên RTX PRO 6000 Blackwell, còn TV1 chạy trên Tesla T4. Phạm vi đo thời gian giữa hai hệ thống chưa được xác nhận giống nhau. Mô hình mT5-small chưa được đánh giá trên test set.

I29 ghi nhận export Safetensors **PASS 8/8** trên GPU. I31 chấm lại 27.000 dự đoán validation của 9 run và đối chiếu **520/520** dự đoán benchmark với dự đoán validation lưu sẵn. Checkpoint và gói model do nhóm lưu riêng. Xem [bằng chứng, cách kiểm lại và quy trình Kaggle](reports/mt5/experiments/i31/README.md).

### Suy luận và chấm điểm

Từ repo root, đặt checkpoint đã xác minh và Kaggle Input đã seal ở kho riêng. Tệp JSONL suy luận cần `id` và `text`, có thể kèm `summary` và `source`. `--config` chọn hồ sơ 768/Beam 4 và đối chiếu SHA-256 checkpoint. Lệnh dưới đây dùng BF16 trên GPU tương thích, cùng phương thức giải mã đã đo.

```powershell
$ckpt = "D:/ds201-private/i28-768-seed42/best.pt"
$bundle = "D:/ds201-private/i06-input"
python -m models.mt5.inference --config configs/mt5/best.yaml --checkpoint $ckpt `
  --offline-input $bundle --input "D:/ds201-private/articles.jsonl" `
  --output outputs/mt5/i31/predictions.jsonl --device cuda --precision bf16
```

Để chấm trên dự đoán validation đã lưu, dùng [metric chung](models/mt5/group_evaluate.py) từ repo root. Lệnh xử lý một tệp hoặc so sánh hai tệp cùng ID và tiêu đề gốc bằng paired bootstrap.

```powershell
python -m models.mt5.group_evaluate "D:/ds201-private/validation-predictions.jsonl"
```

Xem [bàn giao I31](reports/mt5/I31_HANDOFF.md) để chạy validation từ checkpoint, dùng cấu hình huấn luyện Greedy lịch sử và áp overlay vào repository đang stage I14 Revised. [Bàn giao I14](reports/mt5/SOURCE_HANDOFF.md) lưu quy trình kiểm chứng và Kaggle Input gốc.

## Tiền xử lý từ dữ liệu thô

Chỉ cần bước này khi xây dựng lại dữ liệu từ ba nguồn. Lệnh tạo các tập ở `data/splits/`. Bản 30k còn qua khâu duyệt, làm sạch và [lấy mẫu từ v1.1](models/seq2seq_gru/scale_dataset.py).

```powershell
python -m preprocessing.main `
  --vnexpress data/raw/vnexpress_articles.jsonl `
  --dantri data/raw/dantri-29362-schema-nhom.jsonl `
  --tuoitre data/raw/tuoitre.jsonl
```

Mặc định dùng [cấu hình tiền xử lý](configs/preprocessing.yaml), [bảng chuyên mục](configs/category_mapping.yaml), seed 42 và thư mục đích `data/`. Dùng `--profile-only` để khảo sát, `--dry-run` để tính thử hoặc `--strict` để dừng khi phát hiện dòng lỗi. Khi chỉ nối thêm ID mới, dùng `--incremental` sau lần chạy đầy đủ. Nếu sửa bài cũ nhưng giữ ID, hãy chạy lại toàn bộ.

<details>
<summary>Quy trình xử lý và tệp đầu ra</summary>

1. Đọc JSONL, JSON hoặc CSV, thống kê lỗi và chuẩn hóa về 9 trường `id`, `source`, `url`, `title`, `content`, `description`, `category`, `published_at`, `crawled_at`.
2. Làm sạch HTML, chuẩn hóa Unicode NFC, URL và thời gian có múi giờ. Giữ cấu trúc đoạn văn. Đưa chuyên mục chưa nhận diện vào `khac` để rà soát.
3. Kiểm tra trường bắt buộc và nội dung trùng tiêu đề. Lọc trùng theo ID, URL và mã băm nội dung. Dùng SimHash để tìm cặp gần trùng và Jaccard để xác nhận.
4. Chia theo nhóm bài trùng với tỷ lệ mục tiêu 80/10/10. Khi chạy tăng dần, hệ thống vẫn kiểm tra trùng và chia tập trên dữ liệu hợp nhất.

| Thư mục | Nội dung |
| --- | --- |
| `data/normalized/` | Bản ghi chuẩn hóa theo từng nguồn |
| `data/processed/` | `unified_clean.jsonl` có 9 trường và `training_ready.jsonl` có 4 trường |
| `data/splits/` | `train.jsonl`, `validation.jsonl` và `test.jsonl` |
| `data/reports/` | Hồ sơ dữ liệu, thống kê làm sạch và chia tập, danh sách cần duyệt, `manifest.json` và `effective_config.yaml` |

</details>
