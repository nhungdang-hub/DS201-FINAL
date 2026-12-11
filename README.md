# Vietnamese News Headline Dataset Pipeline

Phần preprocessing chuẩn hóa và hợp nhất dữ liệu VnExpress, Dân trí và Tuổi Trẻ cho bài toán sinh tiêu đề; phần TV1 bên dưới triển khai tokenizer và Seq2Seq GRU. Pipeline preprocessing không sửa dữ liệu raw hoặc tải lại nội dung từ web.

## Dữ liệu và schema

Ba file đang dùng:

- `data/raw/vnexpress_articles.jsonl`
- `data/raw/dantri-29362-schema-nhom.jsonl`
- `data/raw/tuoitre.jsonl`

Canonical schema v1.0 giữ đúng thứ tự: `id`, `source`, `url`, `title`, `content`, `description`, `category`, `published_at`, `crawled_at`. Dataset cho mô hình có bốn trường `id`, `text`, `summary`, `source`; `text` chỉ lấy từ `content`, còn `summary` chỉ lấy từ `title`.

## Cài đặt và chạy

Yêu cầu Python 3.11+:

```powershell
python -m pip install -r requirements-preprocessing.txt
python -m preprocessing.main `
  --vnexpress "data/raw/vnexpress_articles.jsonl" `
  --dantri "data/raw/dantri-29362-schema-nhom.jsonl" `
  --tuoitre "data/raw/tuoitre.jsonl" `
  --output-dir "data" `
  --config "configs/preprocessing.yaml" `
  --category-mapping "configs/category_mapping.yaml" `
  --seed 42
```

`--profile-only` chỉ lập báo cáo dữ liệu đầu vào. `--dry-run` chạy tính toán nhưng không ghi file. `--strict` dừng nếu có JSON lỗi hoặc bản ghi không qua hard validation. Kết quả có tính tái lập theo input, config và seed; manifest lưu SHA-256 của input/output, phiên bản pipeline và thời gian chạy.

Khi raw được nối thêm bài mới và đã có output từ một lần chạy đầy đủ, dùng
`--incremental`. Pipeline đối chiếu ID với `data/normalized/{source}.jsonl`,
chỉ normalize và quality-check ID chưa từng xử lý. Exact/near dedup và splits
vẫn được cập nhật trên dataset hợp nhất để phát hiện trùng lặp hoặc leakage
giữa bài mới và bài cũ:

```powershell
python -m preprocessing.main `
  --vnexpress "data/raw/vnexpress_articles.jsonl" `
  --dantri "data/raw/dantri-29362-schema-nhom.jsonl" `
  --tuoitre "data/raw/tuoitre.jsonl" `
  --output-dir "data" `
  --config "configs/preprocessing.yaml" `
  --category-mapping "configs/category_mapping.yaml" `
  --seed 42 `
  --incremental
```

Chi tiết số ID được bỏ qua và số bản ghi mới nằm trong
`data/reports/incremental_statistics.json`. Không dùng incremental nếu bản ghi
cũ bị sửa nội dung nhưng vẫn giữ nguyên ID; trường hợp đó cần chạy full pipeline.

## Các bước xử lý

1. Loader đọc tuần tự JSONL/JSON/CSV và ghi nhận dòng lỗi.
2. Profiling được xuất trước cleaning, gồm schema thực tế, kiểu dữ liệu, null, độ dài theo số từ tách bằng khoảng trắng, category, timestamp, ID và URL trùng.
3. Văn bản được giải mã HTML entity, chuẩn Unicode NFC, loại `script`/`style` và HTML còn sót, chuẩn khoảng trắng nhưng giữ đoạn bằng `\n`. Quy tắc xóa boilerplate chỉ dùng danh sách exact-match trong config; trường hợp không chắc chắn được giữ và cảnh báo.
4. URL bỏ fragment và tracking parameters, giữ query có ý nghĩa và kiểm tra hostname theo nguồn. Timestamp chỉ đổi sang UTC `Z` khi input có timezone; pipeline không đoán timezone.
5. Category dùng dictionary có thể sửa tại `configs/category_mapping.yaml`. So khớp bỏ khác biệt dấu, gạch nối/gạch dưới và hoa/thường; nhãn chưa biết thành `khac` và xuất báo cáo để review.
6. Hard rejection áp dụng cho schema/field bắt buộc sai, timestamp crawl sai và content trùng hoàn toàn title. Ngưỡng độ dài là soft warning, cấu hình tại `configs/preprocessing.yaml`.
7. Exact dedup toàn bộ ba nguồn theo ID, canonical URL, SHA-256 content và cặp title-content. Bản có content dài hơn, metadata đầy đủ hơn và ít cảnh báo hơn được giữ; provenance nằm trong báo cáo.
8. Near duplicate dùng word shingles, SimHash để sinh candidate và Jaccard để xác nhận. Cặp trên ngưỡng review được xuất để kiểm tra; chỉ cặp đạt ngưỡng auto rất chặt mới cùng duplicate group. Không coi hai bài cùng sự kiện là trùng chỉ vì chung từ khóa.
9. Split 80/10/10 theo duplicate group, seed mặc định 42, cố gắng cân bằng source/category sau ưu tiên chống leakage.

## Output và báo cáo

- `data/normalized/{source}.jsonl`: dữ liệu đã chuẩn hóa, trước quality rejection.
- `data/processed/unified_clean.jsonl`: master đủ 9 trường, không cắt nội dung.
- `data/processed/training_ready.jsonl`: dữ liệu bốn trường cho mô hình.
- `data/splits/{train,validation,test}.jsonl`: split training-ready.
- `data/reports/data_profile.json`: profiling trước cleaning.
- `data/reports/cleaning_statistics.json`, `length_statistics.json`, `split_statistics.json`: thống kê sau xử lý, độ dài theo source/category và leakage.
- `duplicate_records.csv`, `near_duplicate_review.csv`, `category_mapping_report.csv`: provenance và hàng đợi review.
- `quality_sample.csv`: tối đa 20 preview mỗi nguồn, không chứa toàn văn.
- `manifest.json`, `effective_config.yaml`: thông tin tái lập.

Test không dùng Internet:

```powershell
python -m pytest tests/preprocessing -q
```

## TV1 — Seq2Seq GRU và Bahdanau Attention

Dataset chính thức cho mô hình là release `v1.2-30k`: 24.000 train, 3.000 validation và
3.000 test, seed 42, lấy mẫu xác định theo nguồn trong các split v1.1 đã audit. Bộ v1.1 gồm
90.782 mẫu chỉ là parent population, không phải dataset dùng cho thí nghiệm cuối. Encoder chỉ
nhận trường `text`; `summary`, `source` và metadata không được đưa vào encoder.

Các JSONL toàn văn không được commit vào GitHub. `dataset_30k_manifest.json`,
`dataset_30k_audit.json` và checksum công khai xác định chính xác phiên bản cần tải từ kho dữ liệu
được nhóm cấp quyền.

### Cài đặt và audit dữ liệu

```powershell
python -m pip install -r requirements.txt
python -m models.seq2seq_gru.data_audit `
  --split-dir data/versions/v1_2_30k/release/splits `
  --output reports/seq2seq_gru/dataset_validation_30k.json
```

### Train tokenizer từ train split

```powershell
python -m models.seq2seq_gru.tokenizer `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/validation.jsonl `
  --test data/versions/v1_2_30k/release/splits/test.jsonl `
  --output-dir outputs/seq2seq_gru/tokenizer_v1_2_30k `
  --vocab-size 16000
```

Nếu `spm.model` đã tồn tại, lệnh chỉ tính lại statistics và không train lại tokenizer.

### Tests, smoke và overfit

```powershell
python -m pytest tests/seq2seq_gru -q

python -m models.seq2seq_gru.train `
  --config configs/seq2seq_gru/smoke.yaml `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/train.jsonl `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --output-dir outputs/seq2seq_gru/smoke_v1_2_30k `
  --max-train-samples 4 --max-val-samples 4

python -m models.seq2seq_gru.train `
  --config configs/seq2seq_gru/overfit32.yaml `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/train.jsonl `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --output-dir outputs/seq2seq_gru/overfit32_v1_2_30k `
  --max-train-samples 32 --max-val-samples 32

# Pilot có giới hạn, không dùng test set
python -m models.seq2seq_gru.train `
  --config configs/seq2seq_gru/pilot.yaml `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/validation.jsonl `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --output-dir outputs/seq2seq_gru/pilot_v1_2_30k `
  --max-train-samples 1000 --max-val-samples 200
```

Overfit dùng cùng 32 mẫu thuộc train cho cả loss train và kiểm tra ghi nhớ; không dùng validation/test.

### Full training và resume

```powershell
# Baseline không attention
python -m models.seq2seq_gru.train `
  --config configs/seq2seq_gru/baseline.yaml `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/validation.jsonl `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --output-dir outputs/seq2seq_gru/baseline_v1_2_30k

# Proposed model có Bahdanau attention
python -m models.seq2seq_gru.train `
  --config configs/seq2seq_gru/attention.yaml `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/validation.jsonl `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --output-dir outputs/seq2seq_gru/attention_v1_2_30k

# Resume, giữ nguyên epoch/optimizer/scheduler/scaler/early stopping
python -m models.seq2seq_gru.train `
  --config configs/seq2seq_gru/attention.yaml `
  --train data/versions/v1_2_30k/release/splits/train.jsonl `
  --validation data/versions/v1_2_30k/release/splits/validation.jsonl `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --output-dir outputs/seq2seq_gru/attention_v1_2_30k `
  --resume outputs/seq2seq_gru/attention_v1_2_30k/last.pt
```

Không dùng test set trong train, early stopping hoặc lựa chọn checkpoint.

### Evaluation, Greedy/Beam Search và inference

```powershell
python -m models.seq2seq_gru.evaluate `
  --config configs/seq2seq_gru/attention.yaml `
  --checkpoint outputs/seq2seq_gru/attention_v1_2_30k/best.pt `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --data data/versions/v1_2_30k/release/splits/test.jsonl `
  --output-dir outputs/seq2seq_gru/attention_v1_2_30k/beam3 `
  --num-beams 3

python -m models.seq2seq_gru.inference `
  --config configs/seq2seq_gru/attention.yaml `
  --checkpoint outputs/seq2seq_gru/attention_v1_2_30k/best.pt `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --text "Nội dung bài báo cần sinh tiêu đề" `
  --num-beams 5

# Inference cả file JSONL; mỗi dòng phải có id và text
python -m models.seq2seq_gru.inference `
  --config configs/seq2seq_gru/attention.yaml `
  --checkpoint outputs/seq2seq_gru/attention_v1_2_30k/best.pt `
  --tokenizer outputs/seq2seq_gru/tokenizer_v1_2_30k/spm.model `
  --input-jsonl path/to/articles.jsonl `
  --output-jsonl outputs/seq2seq_gru/inference_predictions.jsonl `
  --num-beams 3

python -m models.seq2seq_gru.aggregate_results `
  --outputs outputs/seq2seq_gru `
  --output-dir reports/seq2seq_gru
```

Training tạo `training_history.json`, validation summary và loss/ROUGE curves từ số liệu thật.
Evaluation attention bằng greedy search còn tạo attention heatmap; script tổng hợp chỉ ghi các
bảng experiment/ablation/decoding khi đã tìm thấy kết quả tương ứng, không dựng số liệu giả.

Trên Kaggle/Colab, mount hoặc upload repository và shared splits, cài `requirements.txt`,
đặt working directory tại repository root rồi dùng nguyên các CLI trên. Không đổi seed/split giữa
baseline và attention. Notebook `notebooks/train_seq2seq_gru.ipynb` chỉ điều phối các module này.

