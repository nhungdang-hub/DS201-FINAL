# I06 | Bàn giao RCC / TV2

**IMPLEMENTED / PARTIALLY TESTED.** Base b91ee0846f06ed6fb2efbd3577e42760f9baa0b0. Bản sửa RCC truyền `mode` từ `inspect()` vào `inspect_batch()`. Work chạy lại 29 test trên CPU, trong đó case CUDA BF16 dùng mock. Lần thử smoke CPU ở bản trước bị SIGKILL trước checkpoint. Full training chưa chạy. Kaggle Blackwell, BF16 trên GPU thật và Saved Version còn PENDING.

| Hạng mục | Trạng thái | Bằng chứng hoặc gate |
|---|---|---|
| Repo/I01 | TESTED | 19/19 ZIP I02–I05 entries khớp HEAD, loader I01 online và regression PASS. |
| Dataset, model và wheels | TESTED trên Work CPU | 30.000 rows, fingerprint và hash PASS, 62 wheels, no-index và pip check. |
| Model thật | TESTED trên Work CPU | FP32, 300.176.768 params trainable, finite gradients và generation. |
| Truyền precision | TESTED trên Work CPU | Regression xác nhận CPU truyền `fp32` và nhánh CUDA mô phỏng truyền `bf16` xuống batch probe. |
| Checkpoint/resume/cleanup | PARTIALLY TESTED | Test doubles kiểm tra AdamW/scheduler/RNG, atomic save, resume và cleanup. Kích thước last thật chờ GPU. |
| Kaggle execution | PENDING | CUDA bridge, BF16, storage/quota, run gates và Saved Version. |

## 1. Áp overlay và regression

1. Dùng checkout Git tại commit base ở trên, đã có I02–I05. Chạy `git rev-parse HEAD` tại root và đối chiếu SHA đầy đủ. Kiểm tra các chỉnh sửa cục bộ trùng đường dẫn trước khi Extract Here. ZIP không có thư mục bọc. Giữ các file I06 ở working tree và chạy notebook preparation **trước khi commit I06**.
2. Bản sửa này chỉ cập nhật `models/mt5/kaggle.py`, `tests/mt5/test_offline.py` và ba tài liệu báo cáo, bàn giao, kết quả test. ZIP vẫn chứa toàn bộ overlay 22 file. Manifest chi tiết trong Implementation Report.
3. Từ venv tạo bằng wheelhouse, chạy ở repo root. Notebook GPU cũng chạy đủ tests trong subprocess CPU theo mặc định.

```bash
python -m pip check
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests/mt5 -vv -rs
```

## 2. Chuẩn bị Kaggle Input bằng CPU

1. Mở prepare_mt5_kaggle.ipynb trong Kaggle thường. Chọn Private, Accelerator None, Internet ON. Dùng checkout tại **b91ee08** đã giải nén ZIP tại root và để `OVERLAY=None`, hoặc gắn ZIP qua Input private, điền `OVERLAY` bằng đường dẫn tuyệt đối và bật `CLONE_IF_MISSING=True` nếu `REPO` chưa tồn tại. Cell Source sẽ checkout base rồi áp ZIP.
2. Khai báo REPO, CPU_PYTHON, BUNDLE, RUN_PREP=True. Cần Linux x86_64 CPython 3.13 thường, Torch CPU ≥2.6 và đủ ổ tạm. Nếu CPU image Kaggle không đạt, làm trên CPU Linux tương thích có pip/packaging/Torch. Git riêng tư dùng phiên xác thực hoặc credential helper. Dùng HF Secret đọc nếu kho Hugging Face thực sự riêng tư.
3. Chạy theo thứ tự Environment → Source/commit → Wheelhouse/venv → I01 dataset export → Model export/seal → CPU offline probe. RUN_CPU_BACKWARD bật thêm khi muốn đo một train row trên CPU.
4. Tạo bundle mới để source chứa bản sửa RCC. Lưu output files của notebook CPU vào Saved Version private hoặc tạo một Kaggle Dataset private từ bundle. Giữ nguyên cấu trúc source, dataset, model và wheelhouse cùng manifests. Ghi version đã kiểm tra.
5. Mở train_mt5_kaggle.ipynb, Add Input chọn đúng Saved Version hoặc dataset version. Điền INPUT là thư mục thực chứa manifest.json. Chọn RTX PRO 6000 Blackwell và Internet OFF trong Settings.

Nếu I06 đã được commit hoặc HEAD đã tiến, dùng một checkout riêng tại **b91ee08**, áp lại ZIP vào working tree rồi trỏ `REPO` về đó. Cả cell Source và helper `stage_source()` đều yêu cầu HEAD đúng commit base. Giữ nguyên hằng `BASE` và lịch sử của checkout đang làm việc.

## 3. Chạy các gate offline

| Thứ tự | Cờ/cell | Evidence giữ lại |
|---:|---|---|
| 1 | Setup offline và RUN_TESTS | environment.json, dataset_verification.log, pytest.log và pytest.xml. Kiểm tra pip check và Torch/CUDA trước/sau. |
| 2 | RUN_PRETRAINED | pretrained_verification.json, đối chiếu `mode=bf16` với `train_row_probe.logits_dtype=torch.bfloat16`, shape, CE, gradient và generation. |
| 3 | RUN_SMOKE | 4 train / 2 validation, history, checkpoint storage và persistence.json. |
| 4 | RUN_BENCHMARK | benchmark.json của 4×4, 8×2, 16×1 có timing và peak GPU memory. |
| 5 | RUN_OVERFIT32 | Loss/history trên cùng 32 train rows. Quan sát memorization. |
| 6 | RUN_PILOT | Pilot epoch 1 trên 1.000 train / 200 validation. Giữ candidate batch dự kiến dùng cho baseline. |
| 7 | RUN_RESUME_TEST | Mount pilot Saved Version, RUN_PILOT=False, điền PREVIOUS_PILOT. Kiểm tra epoch 2, history, global step và LR. |
| 8 | RUN_VALIDATION | Chọn pilot/pilot_resume/baseline. Giữ cùng validation subset, so sánh beam 1/3/5. |
| 9 | RUN_FULL_TRAINING | Chờ RCC, chọn FULL_STOP_EPOCH phù hợp timer và quota. Cờ mặc định tắt. |

## 4. Lỗi môi trường và dung lượng

- **Wheel/pip check**. So sánh CPython, glibc và CUDA package metadata với report. Rebuild wheelhouse CPU nếu wheel hoặc lock không khớp. Gửi pre/post probe, nvidia-smi và pip log nếu Kaggle đổi runtime. Dùng runtime tạm mới hoặc restart nếu setup đã chạy dang dở. Giữ bản Torch/CUDA/driver của Kaggle.
- **Input thiếu file/hash lỗi**. Kiểm tra đúng version và path thật. Rebuild hoặc chọn lại Input. Kiểm tra mount root có chính manifest.json và bộ assets bên dưới.
- **OOM**. Tắt gate lỗi, giải phóng subprocess và kiểm tra nvidia-smi. Mở run mới với CANDIDATE_MICRO=4 nếu candidate 8 hay 16 không vừa, giữ effective batch 16. Giảm EVAL_BATCH nếu OOM lúc generation. Khi resume dùng config gốc. Hạ batch là bắt đầu run mới. Giữ bản checkpoint cũ đến khi xác minh run tiếp theo.
- **Disk**. Xem storage preflight và checkpoint_storage.json. Mỗi run ước tính ~4,47 GiB ổn định, ~8,95 GiB peak trong lần cải thiện, cộng 2 GiB reserve và outputs/footprints khác. Lưu diagnostic vào Saved Version private, mount kiểm chứng, rồi bật RUN_CLEANUP với đúng run và PERSISTED_DIAGNOSTIC. Chỉ dọn best/last đã có bản lưu bền vững. Một run bị dừng khi đang commit có thể local resume nếu đã có last hợp lệ. Nếu chưa có last, dùng thư mục mới.

## 5. Save Version và resume

1. Sau mỗi chặng, Save Version private có **output files**. Kiểm tra best.pt, last.pt, persistence.json, logs và history/metrics/curves trong trang Output. Quick Save có tùy chọn lưu outputs. Save & Run bắt đầu session mới và chạy lại flags đang bật.
2. Add Input đúng Saved Version, pin lại bundle source/dataset/model/wheels, cùng config và runtime. Điền PREVIOUS_PILOT hoặc PREVIOUS_BASELINE tới thư mục run dưới /kaggle/input. Helper kiểm tra hashes và identity, đọc last tại mount, sao chép duy nhất best cần giữ và ghi last mới vào working. Với baseline resume cùng phiên, dùng FULL_RESUME_LOCAL=True. Với CLI, dùng --resume cho cùng thư mục hoặc --resume --previous-run cho bản mount, cần thêm --offline-input.
3. Epoch đang dở sẽ chạy lại. Kiểm tra timer và output limit thực tế rồi chừa thời gian save. 30 giờ là quota tổng. Nếu cap output nhỏ hơn cả cặp checkpoints, phải có storage private đủ chỗ và được kiểm tra mount/đọc lại trước khi tiếp tục.
4. Khi đã có benchmark và pilot tương ứng, cập nhật SESSION_OVERHEAD_SECONDS để notebook tính estimate. Sử dụng pilot 200 validation rows cố định và chốt decoding bằng validation. Quyết định final test nằm ngoài I06.

## 6. Điều kiện nghiệm thu RCC

- [ ] Chấp thuận dependency lock, CUDA bridge và checkpoint v2.
- [ ] Kaggle Internet OFF, import/pip check, RTX PRO 6000, BF16 operator và model thật PASS.
- [ ] 29 test pass, smoke finite, đúng output schema.
- [ ] Benchmark, overfit32, pilot và resume từ Saved Version có log thực. Ghi checkpoint bytes, reserve, throughput và session/output giới hạn.
- [ ] Giữ bundle/outputs private. Chỉ bật full khi RCC chốt batch, quota và cấu hình.
