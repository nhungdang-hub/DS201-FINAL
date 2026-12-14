# I06 | Ghi chú học và vấn đáp

## Số học và bộ nhớ

BF16 có 8 bit exponent và 7 bit fraction. FP16 có 5 bit exponent và 10 bit fraction. FP32 có 8 bit exponent và 23 bit fraction. BF16 có khoảng biểu diễn gần FP32, độ phân giải thấp hơn FP16 ở cùng vùng giá trị. AMP autocast chọn dtype theo phép toán. Tham số, gradients và AdamW moments của pipeline này vẫn theo FP32. BF16 autocast khác với gọi model.to(bfloat16) hoặc hạ dtype lưu weights.

GPU memory bao gồm parameters, gradients, optimizer moments, activations, logits, buffers và allocator workspace. Với batch 8, target length 64 và model vocab 250112, riêng một tensor logits BF16 khoảng 244 MiB. Một bản float32 cùng shape khoảng 489 MiB. Con số chưa tính CE, intermediate tensors và cache. Peak allocated đo tensor memory đã cấp phát. Peak reserved gồm memory CUDA allocator giữ để tái sử dụng.

Effective batch bằng micro-batch × accumulation ở một GPU, trừ window cuối chưa đầy. Tại micro 8 × accumulation 2 mô hình cập nhật trên tối đa 16 mẫu, nhưng số token thật khác nhau. Với hai micro-batch có 120 và 80 nhãn hợp lệ, backprop 0,6 lần loss thứ nhất cộng 0,4 lần loss thứ hai. Cùng effective batch giúp giữ quy mô cập nhật khi đổi micro-batch, dù thứ tự phép tính, dynamic padding và dropout có thể gây sai khác số học. VRAM lớn cho phép tăng micro-batch nhưng throughput phải đo trên cùng train rows.

CUDA chạy bất đồng bộ. Synchronized wall-clock đo phần việc chờ GPU thực thi xong. Warm-up loại ảnh hưởng khởi tạo và cấp phát đầu tiên, nên I06 dùng một warm-up update rồi reset peak counters. Benchmark bao gồm phí đo do synchronize từng phase. Pilot đo elapsed train và validation với loop thực tế, cung cấp ước lượng gần epoch hơn.

## Checkpoint và triển khai offline

Weights pretrained chứa trạng thái khởi tạo để fine-tune. Best checkpoint lưu mô hình theo ROUGE-L validation và đủ metadata để đánh giá. Last lưu cả AdamW, LR scheduler, RNG, epoch, history, patience và scaler nếu có. Đang ở giữa training mà khởi tạo lại moments sẽ đổi update, ngay cả khi weights trước update giống nhau. LR phụ thuộc tổng số updates và warmup, nên thay max_epochs làm đổi schedule.

Atomic save bảo vệ file cũ khỏi ghi dở trong cùng filesystem. I06 ghi last mới và dùng nó làm mốc commit cho pending best. Persistence bảo quản bản hoàn tất qua session, dùng Saved Version/output private rồi đọc như Input ở phiên mới. RNG Python, NumPy, Torch và CUDA cần khi tái lập dropout và randomness. Sampler epoch dùng seed + epoch. Kiểm định continuation từ epoch boundary khác kiểm định tiếp tục ngay giữa epoch.

Pinned revision và hash xác nhận tài nguyên. Fingerprint từng split xác nhận nội dung UTF-8, thứ tự và thành viên. Wheelhouse giữ binary ABI thích hợp và closure để pip cài không tra index. Cờ offline và local paths giúp lộ lỗi thiếu tài nguyên với cache sạch. Validation dùng để chọn checkpoint/decode. Test được khóa khỏi tuning để tránh chọn cấu hình dựa trên dữ liệu đánh giá cuối.

## Câu hỏi vấn đáp

| # | Câu hỏi | Hướng trả lời liên hệ I06 |
|---:|---|---|
| 1 | Vì sao resume cần AdamW state? | exp_avg/exp_avg_sq và step chi phối update tiếp theo. I06 lưu optimizer trong last. |
| 2 | Tại sao chọn BF16 trên Blackwell? | Khoảng exponent lớn hơn FP16. Hardware probe kiểm tra matmul BF16 rồi mT5 probe kiểm logits BF16. |
| 3 | BF16 AMP làm checkpoint nhỏ đi một nửa không? | AMP chủ yếu đổi dtype của phép toán và activations. FP32 state_dict và AdamW moments giữ nguyên bytes. |
| 4 | Khi nào dùng GradScaler? | FP16 có khoảng exponent hẹp dễ underflow; scaler tăng loss rồi unscale trước clipping. BF16 path tắt scaler. |
| 5 | Vì sao logits mT5 lớn? | Shape batch × target length × 250112 và CE có thể cần buffer FP32. Đây là một nguồn peak VRAM ngoài activations. |
| 6 | Vì sao tokenizer length 250100 khác model vocab? | Tokenizer biểu diễn tập token khác kích thước embedding/head của checkpoint. Hai số được verify riêng. |
| 7 | Micro 8 × 2 khác 16 × 1 ở đâu? | Effective batch như nhau. Hai micro-batch có activations peak thấp hơn, padding và số kernel launches khác. |
| 8 | Trọng số từng micro-batch tính thế nào? | Valid target tokens chia cho tổng valid tokens của window. Label -100 không tham gia tiêu chuẩn. |
| 9 | Teacher forcing nằm ở đâu? | forward nhận labels. HF shift sang decoder input IDs, điền start và PAD phù hợp. |
| 10 | CUDA synchronization cần để làm gì? | Chờ kernels hoàn tất trước điểm dừng đồng hồ, tránh đo chỉ latency enqueue. |
| 11 | Allocated và reserved khác gì? | Allocated là bytes tensors đang giữ, reserved phản ánh caching allocator kể cả block sẵn sàng tái sử dụng. |
| 12 | Pretrained weights khác best checkpoint thế nào? | Pretrained đến từ HF revision. Best chứa state_dict sau fine-tuning và validation metadata. |
| 13 | Best có dùng để resume không? | Best dành cho model selection, thiếu AdamW/scheduler/RNG. I06 yêu cầu last. |
| 14 | Format v2 giúp luồng Kaggle ra sao? | Best nhỏ, last đầy đủ, identity và run_id rõ, kiểm được cặp sau khi mount và trước resume. |
| 15 | Atomic save khác lưu bền vững thế nào? | Ghi tạm và replace giảm khả năng file dở. Saved Version bảo toàn outputs qua kết thúc session. |
| 16 | Tại sao giữ pending best? | Last là mốc commit. Nếu bị kill giữa last và rename best, resume có thể chọn pending đúng epoch/run. |
| 17 | Seed và RNG có bảo đảm kết quả khớp từng bit trên mọi GPU? | RNG giữ chuỗi ngẫu nhiên và thứ tự sampler. Driver, kernel và phép reduction có thể khác. Test double so exact trong cùng môi trường. |
| 18 | Vì sao I06 không dùng test để chọn micro-batch hoặc beam? | Test là phép đánh giá cuối sau khi đóng băng. I06 chỉ audit/packaging test, so decode trên validation. |
| 19 | Fingerprint dataset phát hiện đổi thứ tự bằng cách nào? | SHA-256 theo chuỗi tuần tự cả bốn field và một hash riêng cho ID. Đổi vị trí hay nội dung làm hash đổi. |
| 20 | Vì sao cài wheelhouse trong venv riêng? | Cô lập Transformers cũ với stack Kaggle, giải dependency đầy đủ và tái sử dụng CUDA/Torch thực. |
| 21 | Official tiny test chứng minh được gì? | Xác nhận API MT5 thật, shape, CE, gradients và generation của cấu hình nhỏ. Pretrained mT5-small cần probe riêng. |
| 22 | Ước lượng quota sau pilot thế nào? | Chia số mẫu mục tiêu cho train throughput, cộng validation, checkpoint và overhead. 1.500 updates/epoch ở effective batch 16. |
