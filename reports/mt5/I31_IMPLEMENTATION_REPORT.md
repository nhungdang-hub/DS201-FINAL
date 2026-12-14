# I31 · Báo cáo tích hợp source TV2

I31 tích hợp I14 Revised với bằng chứng đến I30 trên `nhungdang-hub/DS201-FINAL`, HEAD `98ea6e759dcbd30844b64b3a3135b1e2be2573d5`. Commit đọc qua GitHub khớp kết quả `git ls-remote` của HEAD và `refs/heads/main`. README được chỉnh từ chính phiên bản đó.

## Cấu hình và tương thích

- [Best profile](../../configs/mt5/best.yaml) khai báo mT5-small, input 768, LR 3e-4, seed 42, epoch 5, Beam 4, max new tokens 64, length penalty 1,0, sampling tắt. Giá trị tối ưu được chốt theo giao thức của nhóm. Checkpoint được chọn theo Greedy trong lịch sử train, kết quả cuối đo sau đó bằng Beam 4.
- [Suy luận](../../models/mt5/inference.py) xác minh SHA-256 checkpoint trước khi đọc, đối chiếu format 2, loại best, epoch và config huấn luyện gốc khi dùng hồ sơ I31. Checkpoint dùng cùng bundle đã seal và vẫn đi qua các kiểm tra identity của I14. Tham số CLI `--num-beams 4` dùng được cả khi mở checkpoint cũ để đánh giá lại. CLI cũ mặc định Greedy.
- [Evaluate](../../models/mt5/evaluate.py) dùng metric chung 0–100 khi chọn hồ sơ I31. Chế độ legacy giữ macro-ROUGE 0–1, cấu trúc provenance của I14 và kiểm tra hash checkpoint/predictions. Report có thêm nhãn giao thức/thang điểm và hash hồ sơ inference nếu được dùng. Chấm lại dữ liệu online chỉ yêu cầu split được chọn. Entry point offline dùng cùng validation và identity gốc.
- [Metric chung](../../models/mt5/group_evaluate.py) khớp byte với `evaluate(2).py`, evaluator trong I23 và evaluator trong unified archive. SHA-256 là `fda803b68a1da9bd21693b470b514499de68726a6ab6ae68b76dca5f6a2c22fe`. Vị trí trong `models/mt5/` giúp dùng trực tiếp từ phạm vi TV2. TV3 viện dẫn API `evaluation.evaluate` khác. Cơ chế này vẫn thuộc phạm vi tích hợp của TV3.
- [Snapshot config I14](../../configs/mt5/experiments/best_i14.yaml) giữ nguyên byte của `best.yaml` trong I14 để `export_best`, `pack_best`, và kiểm định lịch sử dùng 1024/Greedy đúng giao thức. [Config train 768/42](../../configs/mt5/experiments/length_768.yaml) khớp run I28 đã lưu. Giữ riêng các cấu hình bổ sung của seed 43 và 44. Train CLI từ chối hồ sơ inference để tránh tạo run có config khác provenance gốc.
- `checkpoints.py`, `offline.py`, metric legacy, notebook I06, và dữ liệu validation lịch sử kế thừa I14. Hộp lưu Kaggle format 1 vẫn dùng base `b91ee08`. I31 gọi entry point từ repo tích hợp cùng Input cũ.

## Tích hợp evidence

| Nguồn | Nội dung tích hợp |
| --- | --- |
| I14 Revised | Toàn bộ cấu hình, notebook, source, test và báo cáo TV2 trong overlay gốc. Hai đường dẫn `best.yaml` và `scripts/mt5/provenance.py` được cập nhật cho cấu hình cuối. Các chỉnh sửa code bổ sung nằm trong inference, evaluate, train và utils. |
| I23 | Xếp hạng, bootstrap, phân tầng, review và verifier lịch sử trong unified archive. Tệp predictions gốc của ba run I23 chỉ có bảng điểm đã lưu. |
| I24 | Bộ metadata cho ứng viên 512 và source export lịch sử. Kit I24 được lấy thêm từ hồ sơ dự án. I31 đối chiếu predictions của kit với run 512/42 trong unified. |
| I25, I28, I28B | 9 training history/run, checkpoint metadata, cấu hình, bảng điểm từng seed, đồ thị, timing, và đối chiếu generation report với gói gốc. |
| Phân tích hợp nhất đến I29 | 12 kết quả Beam 4, 9 bộ predictions có thể chấm độc lập, tổng hợp đa seed, paired/stratified bootstrap, equivalence, review 40 bài và lựa chọn checkpoint. Các phần giữa I25 và I28 dùng nội dung hợp nhất được cung cấp. Bộ đầu vào chưa có artifact I26/I27 mang tên riêng. |
| I29 | Thêm script export và inference Safetensors, giữ config và metrics trước export, review AI và trạng thái PASS 8/8 xác nhận qua báo cáo. |
| I30 | Script GPU benchmark, kết quả CSV/JSON, manifest input, peak, log, hash và verification metadata. Giữ validation timing riêng. |

Chi tiết file và cách kiểm tra nằm trong [chỉ mục bằng chứng](experiments/i31/README.md). Các archive riêng giữ prediction JSONL của 9 run, trọng số, dữ liệu toàn văn, cache và đầu vào benchmark. Overlay dùng bảng thống kê, cấu hình, đồ thị, annotations chỉ gồm tiêu đề/ghi chú và manifest hash/ID để đưa vào Git. Checkpoint vẫn nằm trong kho của nhóm. Các script GPU lịch sử được giữ theo artifact gốc và dùng checkpoint, Input hay metadata riêng được ghi trong [handoff](I31_HANDOFF.md).

## Điểm và chi phí

| Input | Mean ROUGE-L ± SD, seed 42–44 | Train mean (s) | Peak training allocated mean (GiB) |
| ---: | ---: | ---: | ---: |
| 512 | 27,724 ± 0,100 | 652,79 | 11,21 |
| 768 | 28,078 ± 0,127 | 892,14 | 14,35 |
| 1024 | 28,288 ± 0,265 | 1.176,31 | 18,08 |

Cặp 1024–768 cho seed 42 có chênh 0,053 điểm ROUGE-L và CI 95% [−0,404, 0,488]. Theo dữ liệu đo, cấu hình 768 có thời gian huấn luyện và peak training VRAM thấp hơn 1024. Giữ khoản chênh nhỏ trên validation như quan sát có độ bất định. Với ba training seed cố định, chênh mean ROUGE-L của cùng cặp là +0,210 điểm, CI 95% [−0,094, 0,514]. Equivalence mang tính thăm dò vì chưa định trước biên và các phép bootstrap chỉ lấy lại mẫu theo bài.

Review của một AI trên 40 bài ghi 24 supported, 10 contradicted, 3 unsupported và 3 ambiguous cho cấu hình 768. Chưa xác nhận bằng reviewer người hoặc đo đồng thuận. Benchmark giữa TV1/TV2 dùng T4/Blackwell với giới hạn sinh 63/64 và chưa xác nhận timing scope tương đương. Không suy ra xếp hạng tốc độ giữa các mô hình. Test set chưa được đánh giá.

## Trạng thái kiểm định

| Hạng mục | Mức xác minh ở I31 |
| --- | --- |
| Regression | Chạy lại baseline I14 với HEAD hiện tại, 111/111. Suite I31 chạy Linux CPU, 122/122, gồm 11 case mới. Có tiny mT5 khởi tạo ngẫu nhiên cho test Beam 4 và dữ liệu tổng hợp cho test luồng checkpoint. |
| Điểm validation | Chấm lại độc lập 9 × 3.000 predictions đã lưu, đối chiếu ID/reference/source, checkpoint hash metadata và 12 dòng paired bootstrap cùng 21 dòng phân tầng. Ba run thiếu predictions giữ điểm đã công bố. |
| I29 export | PASS 8/8 theo kết quả GPU đã báo cáo. I31 đối chiếu metadata và SHA khai báo. Byte trọng số, token IDs thật từ 8 lượt và quá trình export GPU chưa được kiểm lại. |
| I30 benchmark | GPU đã đo 20 warm-up và 500 lượt, batch 1, BF16. I31 kiểm SHA của input riêng, khớp 520/520 dự đoán đã lưu theo đúng thứ tự và tính lại latency trên CPU. GPU latency và peak VRAM vẫn là số của lần đo gốc. |
| Phạm vi thực thi | Thử nghiệm code và provenance bằng dữ liệu tổng hợp, kiểm định thống kê bằng predictions đã lưu. Chưa chạy lại Kaggle end-to-end/BF16, export thật, benchmark thật hoặc bài test chính thức. |

Xem [test results](I31_TEST_RESULTS.json) và [phạm vi diff](I31_GIT_DIFF_SUMMARY.md) để RCC rà soát trước khi stage và commit.
