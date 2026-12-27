# I42B · Triển khai Guarded Context-Aware Decoding

## Phạm vi

I42B thêm các file mới cạnh I39. Cả GitHub và bản clone đều ở HEAD `385709a79d8f6a46c183f729595c12e8f512dd2c`. Dùng `methods.contrastive_decoding_v2`; module này tái sử dụng adapter I39, phép fusion FP32, kiểu kết quả, greedy và đường beam I39 khi guards tắt. Beam cho candidate set thưa được đặt trong module riêng. ZIP bàn giao chỉ chứa file I42B, để workspace chứa I39 và I42 có thể được dùng làm đối chứng.

## Legal mask và plausibility

**Legal mask.** Lấy danh mục ID của tokenizer từ `get_vocab()` hoặc SentencePiece và căn với chiều logits của mô hình. Chặn sentinel `<extra_id_n>` kể cả có dấu `▁` ở đầu, PAD sau decoder start, UNK nếu bật và ID mô hình mà tokenizer không hỗ trợ. EOS luôn được giữ trong legal mask, kể cả khi tokenizer dùng cùng ID cho PAD và EOS. Nếu chặn EOS qua danh sách suppressed IDs thủ công, adapter báo lỗi. Với GRU, có thể thêm BOS vào danh sách suppressed IDs để bám quy tắc baseline.

**Plausibility.** Ở mỗi bước và mỗi parent beam, tính ngưỡng tương đương `p_context(v) >= beta * max(p_context)` bằng `z_context(v) - max(z_context) >= log(beta)`. Tính max trên vocabulary đầy đủ rồi lấy giao với legal mask và danh sách suppressed IDs. Khi bật beta, EOS đi qua cùng điều kiện contextual như các token còn lại. EOS có thể kết thúc bình thường khi hợp lệ, và runner giữ quy tắc dừng ở token cap nếu chưa có EOS. Công thức ngưỡng mượn từ Li et al., mục 3.2. Dự án dùng hai nhánh của cùng checkpoint và chuẩn hóa fusion trên tập ứng viên trước khi tích điểm beam. [Li et al., ACL 2023](https://aclanthology.org/2023.acl-long.687/)

Nếu giao rỗng, fallback giữ đúng một token có contextual logit cao nhất trong tập legal, với argmax xác định. Khi chỉ còn một token, log-probability sau chuẩn hóa bằng 0. Với Beta tắt và legal mask bật, mọi token legal đều tham gia chuẩn hóa. Nếu legal mask tắt và beta tắt, cấu hình mặc định gọi đường I39, giữ hành vi cũ cả khi alpha dương. Cấu hình cũ truyền trực tiếp được chấp nhận.

**Search và trace.** Ghép raw logits trước, mask bằng `-inf`, thực hiện log-softmax trên tập còn lại rồi cộng vào điểm parent. Chỉ ứng viên hữu hạn được đi tiếp hoặc kết thúc. Beam giữ tối đa beam width chuỗi sống và kết thúc, xử lý EOS ở top beam width và kết thúc ngay khi không còn beam sống. Số token dùng cho length penalty bỏ decoder start và tính EOS. Không ép EOS ở token cap. Trong thống kê top-k, tie giữ thứ tự theo phép top-k của runtime. Trace nối đúng parent beam, giữ điểm của token đã chọn và log-probabilities trước/sau mask của các token theo dõi. Việc tính lại toàn bộ decoder prefix của I39 được kế thừa.

## Thiết kế I42C

| Phương án | Alpha | Legal mask | Beta |
| --- | ---: | --- | ---: |
| G01 | 0 | Bật | Tắt |
| G02 | 0 | Bật | 0.1 |
| G03 | 0.25 | Bật | Tắt |
| G04 | 0.25 | Bật | 0.1 |
| G05 | 0.5 | Bật | 0.1 |

Dùng I29 768, Beam 3, FP32, batch 1 và tối đa 64 token mới. Runner giữ đúng 300 ID theo thứ tự I42/I43, kiểm tra config checkpoint, validation revision, SHA của dự đoán đối chứng, raw reference/source và dữ liệu truncation. Đã đối chiếu lại tất cả 300 cờ và độ dài I42/I43, gồm 264 mẫu truncation. Baseline, CAD1 và CAD2 lịch sử được dùng lại cho ROUGE. G01 và G02 là điều kiện thí nghiệm alpha 0 có guard, do đó có thể đổi đầu ra.

I42C đánh giá ROUGE-1/2/L trên thang 0–100 bằng `metrics.py` gốc, báo cáo chênh lệch ROUGE-L với paired bootstrap 10.000 lần, seed 42, cho toàn bộ pilot và hai nhóm truncation. Các so sánh gồm baseline với cả năm cấu hình, Vanilla CAD cùng alpha với ba cấu hình dương, và các cặp kiểm soát cho mỗi guard. CI là mức danh nghĩa cho từng so sánh. Dải alpha được giữ như assignment.

Ngoài ROUGE, runner đo tỷ lệ mẫu có sentinel từ raw IDs hoặc văn bản, tỷ lệ mẫu có trigram lặp, số mẫu chạm token cap, latency đồng bộ GPU và peak allocated VRAM. Baseline lịch sử chỉ có văn bản và latency. Latency/VRAM đối chứng lịch sử được gắn nguồn riêng vì có thể khác môi trường hoặc đường chạy. BERTScore và factuality chờ evaluator/rubric chung.

Nếu một phương án đạt tăng ít nhất 0,2 điểm ROUGE-L và cận dưới CI lớn hơn 0, báo cáo đánh dấu ứng viên cần xác minh ở phần validation ngoài 300 pilot IDs. Chốt chất lượng còn cần rubric factuality của nhóm. I42B không cung cấp kết quả GPU mới hoặc kết luận về chất lượng.

## Trạng thái nghiệm thu

Regression CPU bao gồm adapter T5/mT5 nhỏ, alpha dương, tái hiện I39, tập ứng viên rỗng, EOS, beam reorder, đồng bộ prefix, chuẩn hóa, trace và resume. Chẩn đoán lỗi đã được kiểm tra trên dự đoán thực của I42. Preflight I42B và pilot I42C trên checkpoint I29 chờ GPU. Xem `I42B_TEST_RESULTS.json` để biết số ca và môi trường từng phép kiểm.
