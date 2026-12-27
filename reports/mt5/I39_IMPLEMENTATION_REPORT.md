# I39 · Báo cáo triển khai Context-Aware Decoding

**Trạng thái ngày 26/12/2026** — Module và regression CPU đạt. Nghiệm thu beam trên checkpoint I29 còn chờ GPU preflight. Pilot I42 chưa chạy.

## Điểm tích hợp

HEAD của `nhungdang-hub/DS201-FINAL` là `385709a79d8f6a46c183f729595c12e8f512dd2c`. Kiểm tra GitHub và bản clone local cho cùng SHA. Repo tổ chức notebook trong `notebooks/`, cấu hình mT5 trong `configs/mt5/`, báo cáo mT5 trong `reports/mt5/` và kiểm thử trong `tests/`. Mã CAD thêm dưới `methods/contrastive_decoding/`, theo kế hoạch SG-CAD. Baseline, evaluator và Input Selection ở các gói nguồn được dùng làm đầu vào đối chiếu.

I31 lưu Beam 4 trong cấu hình lựa chọn checkpoint. I32/v4 và kế hoạch nhóm dùng **Beam 3** cho baseline chung mT5. Pilot CAD bám I32/v4 và dùng cùng checkpoint I29 mT5-small 300.176.768 tham số, 768 token đầu vào, seed 42, epoch 5. Config ghim T5Tokenizer legacy, no task prefix, batch 1, FP32, Transformers 4.57.6, SentencePiece 0.2.2, tối đa 64 token mới, length penalty 1.0 và early stopping cho beam. Cấu hình thử nghiệm mới nằm riêng tại `configs/mt5/cad_pilot.yaml`.

Bản I31 đính kèm trùng hash với bản I31 được liệt kê trong assignment. I29 Export Kit và gói common decoding đính kèm cũng trùng với bản đã đặt tên chuẩn. `compare (1).py` trùng từng byte với `evaluation/compare.py` trong gói I43. Đề xuất BERTScore còn chờ nhóm chốt. Pilot xuất JSONL theo evaluator hiện hành.

## Thuật toán

Với cùng trọng số và cùng prefix decoder $y_{<t}$, dùng bài báo ở nhánh có ngữ cảnh và chuỗi rỗng có special token ở nhánh đối chiếu. Khi checkpoint dùng task prefix, nhánh đối chiếu giữ prefix đó. Với mT5, tokenizer tạo `input_ids=[[1]]` và `attention_mask=[[1]]` cho chuỗi rỗng.

```text
z_CAD = (1 + alpha) * z_context - alpha * z_no_context
log_p_CAD = log_softmax(z_CAD)
cumulative_score = parent_score + log_p_CAD[token]
```

Shi et al. chuẩn hóa phân phối sau khi kết hợp logits. Nghiên cứu dùng top-p cho tác vụ tóm tắt và greedy cho một số bài toán xung đột tri thức. I39 dùng greedy tất định và thêm beam search cho encoder–decoder. [Bài báo NAACL 2024, mục 2 và 3](https://aclanthology.org/2024.naacl-short.69/) · [Mã tham chiếu của tác giả](https://github.com/xhan77/context-aware-decoding)

Search dùng cùng hàm ở mọi alpha. Greedy chọn argmax. Beam xếp hạng token tiếp theo trên các parent bằng log xác suất đã chuẩn hóa, lấy tối đa hai lần beam width để giữ đủ ứng viên sống khi có EOS, và chỉ xét ứng viên kết thúc từ top beam width. Ở bước đạt giới hạn token, giữ token thực sự được chọn. Early stopping dừng khi đủ beam kết thúc theo cấu hình. Điểm cuối chia theo độ dài token đã sinh, tính cả EOS khi có. Quy tắc bám chế độ beam tất định của phiên bản Transformers đã ghim. [Transformers 4.57.6 GenerationMixin](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py)

Adapter tái sử dụng encoder output và attention mask của mỗi nhánh. Prefix của cả hai nhánh được dựng từ cùng parent indices. Decoder chạy lại toàn bộ prefix mỗi bước. Chọn cách này để có đường đối chiếu CPU và tránh biến trạng thái cache sai khi reorder. Suy luận dài hoặc beam lớn có thể tăng latency và VRAM do chiếu logits cho toàn bộ prefix ở mỗi lần gọi. Chưa có số đo thực tế trên I29.

Trace giữ token được chọn và top-k trên đường đi của chuỗi thắng. Bao gồm parent index, log xác suất của hai nhánh, log xác suất CAD và điểm tích lũy. Pilot tắt trace khi đo thời gian, còn notebook preflight lưu trace smoke của bốn alpha dương.

## Validation và pilot

Tải riêng `validation.jsonl` từ hai revision ghim của `hnhung/DS201`. Đối chiếu từng byte và kiểm tra trường theo ID cho cả 300 mẫu pilot. Cả hai file có 3.000 dòng và cùng SHA-256 `49e3137bb28f985e2f89fc38fc402b4238abe927c302a3ed1aac8ffac728efd3`. Kiểm tra SHA theo thứ tự toàn bộ ID cũng khớp I32. Tập pilot có 106 VnExpress, 102 Tuổi Trẻ và 92 Dân trí.

| Trường | Số ID pilot sai khác giữa hai revision |
| --- | ---: |
| ID | 0 |
| Reference (summary) | 0 |
| Source | 0 |
| Article (text) | 0 |

Đối chiếu thêm ID, reference, source và prediction của `baseline_pilot.jsonl` với phần tương ứng của Beam 3 trong common decoding v4. Cả 300 dòng khớp trên bốn trường. Runner xác minh ID và hash trước khi nạp checkpoint, chuyển riêng article vào decoder rồi ghép reference khi lưu kết quả. Pilot gồm CAD0/CAD1/CAD2/CAD3/CAD4 tại alpha 0, 0.25, 0.5, 1.0 và 2.0, chỉ trên validation. CAD0 phải khớp tiêu đề baseline đã freeze trên cả 300 mẫu trước khi bắt đầu alpha dương.

## Kết quả kiểm thử

| Kiểm tra | Trạng thái |
| --- | --- |
| Toàn bộ regression CPU | 155 đạt, gồm 33 ca CAD và audit validation |
| Alpha 0 token IDs | Custom greedy và beam khớp `model.generate(use_cache=True)` trên tiny mT5 và T5. Các ca beam đối chiếu thêm điểm chuỗi và parent indices. |
| Beam và trace | Kiểm tra cùng prefix hai nhánh, parent reorder, EOS, length penalty, chỉ dừng ở token cap theo cấu hình, log-softmax trước tích lũy và trace của chuỗi thắng. |
| Tích hợp GRU | Ví dụ adapter trong guide chạy trên tiny `Seq2SeqGRU`, greedy alpha 0 khớp raw IDs của baseline sau khi bỏ BOS. Beam 5 của TV1 cần kiểm tra với search GRU gốc. |
| Notebook và runner | Hai notebook đạt kiểm tra định dạng và biên dịch cell. Runner preflight và pilot đã qua smoke CPU với dữ liệu synthetic, bao gồm gián đoạn, tiếp tục và xuất năm JSONL. |
| GPU và I29 | Runtime kiểm thử dùng PyTorch CPU và các ZIP đầu vào không có trọng số I29. Chưa xác minh token-ID hoặc tốc độ trên checkpoint thực. |
| Cache decoder CAD | Đường recompute-prefix được bàn giao. Kiểm thử equivalence của cache nội bộ CAD chưa áp dụng. |
| Chất lượng mô hình | Chờ chạy pilot và chấm bằng evaluator của TV3. |

Điều kiện nghiệm thu trên I29 là 24 so sánh raw token ID cho Beam 1 và Beam 3 trên 12 ID preflight, kiểm tra logits alpha 0, đầu vào prior hợp lệ, khớp tiêu đề Beam 3 lịch sử, smoke alpha dương và một lần lặp CAD2. Nếu preflight hoặc CAD0 sai khác, xử lý ID lỗi trước khi mở dải alpha hoặc dùng beam trong thí nghiệm chính.
