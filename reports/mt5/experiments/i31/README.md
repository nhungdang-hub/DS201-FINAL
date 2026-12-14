# Bằng chứng thực nghiệm mT5-small đến I31

Cấu hình cuối của TV2 dùng 768 tokens, LR 3e-4, seed 42, checkpoint epoch 5 và Beam 4 với 64 token sinh mới, length penalty 1,0, sampling tắt. Điểm validation theo metric chung là **31,1541 / 18,1550 / 27,9798** trên thang 0–100. Dữ liệu so sánh gồm 3.000 bài validation.

| Nội dung | Bằng chứng trong kho |
| --- | --- |
| I14, chọn 1024 theo Greedy | [Bảng lịch sử](../model_selection/experiment_summary.csv), [cấu hình](../../../../configs/mt5/experiments/best_i14.yaml) |
| I23, 5 run theo Beam 4 | [Ranking](historical_i23/ranking.csv), [bootstrap](historical_i23/bootstrap.json), [phân tầng 512–1024](historical_i23/stratified_512_vs_1024.csv) |
| I24, kit export cho cấu hình 512 được chọn lúc đó | [Cấu hình](historical_i24/config.json), [validation](historical_i24/validation_metrics.json), [metadata](historical_i24/README.md) |
| I25 và I28/I28B, 512/768/1024 với seed 42, 43, 44 | [Bảng từng run](analysis/multi_seed_scores.csv), [tổng hợp](analysis/multi_seed_summary.csv), [cấu hình gốc](configs/), [lịch sử các run](training/), [tóm tắt Greedy 768/42](i28/summary.json) |
| Tổng hợp I23–I30 và phân tích thống kê | [Bảng 12 run](beam4_scores.csv), [cặp hai run dẫn đầu ở seed 42](bootstrap_top2.json), [paired bootstrap](analysis/paired_bootstrap.csv), [bootstrap theo nguồn và độ dài](analysis/stratified_bootstrap.csv), [equivalence thăm dò](equivalence_analysis.json) |
| I29, factual review và export 768 | [40 bài đã gắn nhãn](factual_review/TV2_I29_FACTUAL_REVIEW_ANNOTATED.csv), [tổng hợp nhãn AI](factual_review/TV2_I29_FACTUAL_REVIEW_SUMMARY.json), [điểm ứng viên tại thời điểm đóng kit](selected_model/validation_metrics.json), [kết luận sau I30](model_selection.json) |
| I30, shared-input benchmark | [Bảng GPU](benchmark_summary.csv), [manifest input](benchmark_input_manifest.json), [peak VRAM](benchmark/length_768_seed_42/peak.json), [kiểm định artifact](analysis/I30_verification.json), [timing validation riêng](validation_benchmark_summary.csv) |

Các JSON và CSV lịch sử giữ trạng thái tại thời điểm tạo. Trạng thái `candidate` trong kit I29 ghi nhận thời điểm trước khi xuất model. I31 chốt cấu hình theo quyết định được giao. Bằng chứng GPU được kế thừa từ I29/I30. Export Safetensors PASS 8/8 là kết quả được ghi nhận từ lần chạy đã báo cáo. Benchmark I30 có 20 warm-up, 500 lượt đo, batch 1, BF16 autocast trên RTX PRO 6000 Blackwell. `model.generate` đồng bộ có mean 188,59 ms, median 182,10 ms và P95 265,51 ms. End-to-end mean 190,14 ms. Peak inference allocated 1.454,82 MiB, reserved 1.750 MiB, đo từ trước load model qua toàn bộ 520 lượt. Các bảng timing validation 3.000 bài và VRAM huấn luyện thuộc giao thức khác.

## Kiểm lại trên CPU

Cần gói nguồn riêng `tv2_unified_results_light_FINAL.zip` có SHA-256 `2832241c4d6d91d5e7785066f9412755af851b793f03eca98b90752f15255220`. Chạy từ repo root. [Danh sách SHA-256](SHA256SUMS.txt) kiểm tra các thành viên trong archive gốc. [Manifest nguồn](source_manifest.json) lưu mã băm những gói dùng trước đó.

```bash
python -m scripts.mt5.verify_final_results /private/tv2_unified_results_light_FINAL.zip
```

Trình kiểm định chấm 27.000 dự đoán của 9 run trên cùng 3.000 ID bằng bản metric chung. Ba dòng I23 còn lại (128, 256, 1024/LR 1e-4) có bảng điểm lịch sử. Nó tính lại paired bootstrap, kiểm tra kết quả phân tầng, SHA input benchmark, thứ tự 520 ID, tiêu đề gốc, nguồn, dự đoán và thời gian trên 500 lượt đo. [Kết quả lần kiểm I31](../../I31_TEST_RESULTS.json) ghi các phép đối chiếu đã chạy. Prediction JSONL gốc và benchmark input lưu trong archive riêng.

## Giới hạn

- Ba training seed là 42, 43, 44. Các phép bootstrap lấy mẫu theo bài báo, có điều kiện theo các seed cố định. Cùng một bài xuất hiện ở cả ba seed.
- CI 95% seed 42 768→1024 chứa 0. Các biên equivalence chưa được định trước. Phân tích CI 90% mang tính thăm dò.
- Một reviewer AI gắn nhãn 120 tiêu đề của 40 bài. Ở cấu hình 768, nhãn S/C/U/A là 24/10/3/3. Chưa xác minh bởi người hoặc đo độ đồng thuận giữa các reviewer. Nhãn phản ánh đối chiếu với bài gốc.
- Benchmark GPU của các thành viên khác nhau về thiết bị. TV1 dùng Tesla T4, TV2 dùng RTX PRO 6000 Blackwell. Phạm vi timing TV1 chưa xác nhận tương đương và giới hạn sinh lần lượt là 63/64 token. Kết quả giữ riêng theo hệ thống.
- Chưa đánh giá test set. I31 chưa chạy lại GPU, chưa đối chiếu byte checkpoint hay ZIP trọng số đã export.
