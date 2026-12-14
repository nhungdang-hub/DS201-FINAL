# I06 | Báo cáo triển khai Kaggle Offline cho TV2

**2026-12-13 · IMPLEMENTED / PARTIALLY TESTED.** Đã kiểm định dữ liệu thật, model thật và pipeline offline trên Work CPU. Kaggle Blackwell, BF16 GPU và persistence qua Saved Version chờ RCC xác nhận.

## Bản sửa sau kiểm định RCC

`inspect()` trước đây xác định và ghi `mode=bf16` cho GPU, nhưng gọi `inspect_batch()` mà thiếu đối số `mode`. Vì vậy batch probe dùng mặc định FP32. Bản sửa truyền `mode=mode` để batch probe dùng precision đã chọn cho cả forward và generation. GPU probe hiện đi qua kiểm tra dtype logits BF16 vốn có trong `inspect_batch()`.

Regression được chạy trên Work CPU với Torch 2.11.0+cpu. Hai case kiểm tra đối số `mode` và report tương ứng cho CPU FP32 và CUDA BF16 mô phỏng. Cả hai thất bại trên mã cũ vì thiếu đối số, rồi pass sau sửa. Full suite có 29 test pass. Probe mT5-small thật được chạy lại ở CPU FP32 trên bundle đã áp bản sửa. Nhánh CUDA mô phỏng kiểm tra đường truyền precision. Gate `RUN_PRETRAINED` trên Kaggle vẫn cần xác minh `mode=bf16` và `train_row_probe.logits_dtype=torch.bfloat16` trên GPU thật. Xem log và phạm vi chạy trong I06_TEST_RESULTS.json.

## Repository audit

Remote DS201-FINAL đọc được. HEAD tại lúc audit là **b91ee0846f06ed6fb2efbd3577e42760f9baa0b0**, commit chứa I02–I05. Parent I01 là **3e9e4cef73969a38625b611556fb7c6c168e6b93**. So sánh theo Git blob cho thấy 19/19 file ZIP I02–I05 khớp từng byte với HEAD. Đã đọc README, PLAN_TV1/TV2, hai requirements, .gitignore, release report/manifest, toàn bộ source, configs, tests, notebook cũ và reports TV2, cùng metrics.py TV1. Git diff của code I01, ROUGE, tests cũ, báo cáo cũ, notebook Colab, requirements chung và source TV1/TV3 rỗng. Không ghi lên remote. [Repository tại implementation base](https://github.com/nhungdang-hub/DS201-FINAL/tree/b91ee0846f06ed6fb2efbd3577e42760f9baa0b0)

Notebook preparation và `stage_source()` cùng yêu cầu HEAD đúng **b91ee08**. Giải nén ZIP tại root của checkout này và chạy preparation khi overlay còn ở working tree, trước khi commit I06. Nếu HEAD đã tiến, dùng checkout riêng tại base rồi áp ZIP. Tạo bundle mới để notebook train mount đúng source đã sửa. Các notebook và hằng `BASE` giữ nguyên.

Pipeline kế thừa explicit PyTorch loop, teacher forcing qua HF label shift, padding -100, CE và accumulation theo valid target tokens, AdamW, clipping, linear decay/warmup, finite guards, validation ROUGE-L và early stopping. Giữ schema dự đoán id, reference, prediction, source, inference_time_ms. Offline evaluation chỉ nhận validation. Overfit 32 dùng train subset để đo memorization. Test chỉ được đọc khi packaging và integrity audit.

## Input, dataset và model

Một Kaggle Input private gồm bốn thư mục logic source, dataset, model, wheelhouse. Một manifest SHA-256 đảm bảo chúng cùng version. Source chỉ chứa phần cần chạy của TV2. Mount được khai báo chính xác, kiểm file/size/hash và đọc assets tại chỗ. Venv/cache ghi ở ổ tạm, output training ghi vào working.

| Lựa chọn dữ liệu | Đánh giá |
|---|---|
| DatasetDict save_to_disk/load_from_disk | Được chọn. Giữ features, split, thứ tự. Arrow memory map, cùng Datasets/Arrow khi ghi và đọc. |
| Pinned Hugging Face cache | Phụ thuộc layout cache, metadata, refs và symlink. Khó kiểm định khi chuyển mount. |
| Parquet / JSONL local | Hữu ích khi trao đổi liên công cụ, thêm bước đọc/chuyển và kiểm tra schema/thứ tự. |

I01 load_data đã tải hnhung/DS201 revision f893f4ada30aae3c915e07a8330ed96ab06e0848. Audit PASS, 30.000 ID duy nhất. Online và Arrow local cho cùng SHA-256 trên chuỗi hàng UTF-8 gồm cả bốn cột và trên chuỗi ID tuần tự trong mỗi split. Source counts khớp release. [Dataset ghim](https://huggingface.co/datasets/hnhung/DS201/tree/f893f4ada30aae3c915e07a8330ed96ab06e0848) · [Datasets 3.6.0 APIs](https://huggingface.co/docs/datasets/v3.6.0/en/package_reference/main_classes)

| Split | Rows | Dân trí | Tuổi Trẻ | VnExpress |
|---|---:|---:|---:|---:|
| Train | 24.000 | 7.756 | 8.313 | 7.931 |
| Validation | 3.000 | 970 | 1.039 | 991 |
| Test | 3.000 | 970 | 1.039 | 991 |

Model/tokenizer google/mt5-small tại 73fb5dbe4756edadc8fbe8c769b0a109493acf7a. Tải pytorch_model.bin, config.json, spiece.model, tokenizer_config.json, special_tokens_map.json và generation_config.json. SHA-256 weights là 9daa76f0231b96162833ebfee26e886a781b72e0d95ad1a1826b9147a74a939a. Giữ FP32 weights. Bộ nạp dùng local_files_only=True. Trước import, đặt HF_HUB_OFFLINE/HF_DATASETS_OFFLINE, tắt telemetry và dùng cache mới. Probe khóa network Python, Work bổ sung network namespace riêng với TCP public trả ENETUNREACH. [Model files đúng revision](https://huggingface.co/google/mt5-small/tree/73fb5dbe4756edadc8fbe8c769b0a109493acf7a) · [Transformers 4.51.3 offline](https://huggingface.co/docs/transformers/v4.51.3/en/installation)

Model thật có 300.176.768 tham số, tất cả trainable. Encoder/decoder 8/8 tầng, d_model 512, d_ff 1024, d_kv 64, 6 heads và model vocab 250112. T5Tokenizer chậm, legacy=True, length 250100, PAD/EOS/UNK 0/1/2. Một train row cho encoder [1,512,512], decoder [1,32,512], logits [1,32,250112]. CE độc lập khớp loss hữu hạn (FP32), gradient hữu hạn và khác 0, generation có EOS. Thử smoke CPU 4 train / 2 validation ở bản trước bị SIGKILL sau run.json và trước history/checkpoint, không có optimizer update hay training score được xác nhận. Official tiny mT5 là baseline kiểm thử riêng, khởi tạo ngẫu nhiên.

## Dependencies và runtime

| Thành phần | Kiểm định và quyết định |
|---|---|
| Python Linux x86_64 | Work glibc 2.41, CPython 3.13.18 ở bản đầu và 3.13.5 khi chạy lại sau sửa. Kaggle snapshot CPython 3.13.16/glibc 2.39. Các wheels chọn dựa vào CPython 3.13 và tags manylinux tương thích 2.39. Thực thi trên đúng image Kaggle còn pending. |
| Stack I01 | Transformers 4.51.3, Hub 0.36.2 universal. SentencePiece 0.2.3 cp313 manylinux 2.27/2.28. Protobuf 6.33.6 cp39 abi3 manylinux2014. Tokenizers 0.21.4 cp39 abi3 manylinux 2.17. Bộ này đã chạy T5Tokenizer và official tiny mT5 trên Work. |
| Datasets / Arrow | Datasets 3.6.0 thuộc range I05, hỗ trợ Hub ≥0.24, fsspec ≤2025.3.0. NumPy 2.1.3, PyArrow 23.0.1, pandas 2.2.3 có wheel cp313. |
| Safetensors / Accelerate | Safetensors 0.8.0 wheel cp310 abi3 đáp ứng Transformers ≥0.4.3. Đã xem metadata Accelerate 1.15.0. Explicit loop không gọi API Accelerate nên lock không cần package này. |
| ROUGE / pytest | PyPI phát hành rouge-score 0.1.2 dạng sdist. Build pure wheel tại CPU preparation. NLTK, absl-py và closure nằm trong wheelhouse. Pytest 8.4.2, ROUGE parity PASS. |
| Torch / CUDA | Work giữ nguyên 2.11.0+cpu. PyTorch wheel METADATA 2.11.0+cu130 cp313 xác nhận CUDA Toolkit 13.0.2 extras, cuda-bindings, cuDNN, cuSPARSELt, NCCL, NVSHMEM, Triton 3.6.0. Python dependencies nằm trong lock, binary dependencies lấy từ runtime. |

[Transformers](https://pypi.org/project/transformers/4.51.3/) · [SentencePiece](https://pypi.org/project/sentencepiece/0.2.3/) · [Protobuf](https://pypi.org/project/protobuf/6.33.6/) · [Hub](https://pypi.org/project/huggingface-hub/0.36.2/) · [Tokenizers](https://pypi.org/project/tokenizers/0.21.4/) · [Datasets](https://pypi.org/project/datasets/3.6.0/) · [Safetensors](https://pypi.org/project/safetensors/0.8.0/) · [Accelerate](https://pypi.org/project/accelerate/1.15.0/) · [ROUGE-score](https://pypi.org/project/rouge-score/0.1.2/) · [Torch cu130 wheel index](https://download.pytorch.org/whl/cu130/torch/)

Wheelhouse 62 wheels và 145.621.842 byte. Venv cài với --no-index, --find-links, --require-hashes và --only-binary. Pip giải closure từ wheels cố định. System Torch và binary CUDA bắt buộc được liên kết theo METADATA/RECORD, có kiểm tra version/xung đột. Venv chạy pip check và probe import, đối chiếu Torch path và GPU pre/post. Work CPU đã pass no-index và pip check. GPU probe yêu cầu 2.11.0+cu130, CUDA 13.0, Blackwell CC 12.0, phép matmul BF16 thực, ghi driver và VRAM đo được. Subprocess mới tránh kernel giữ module cũ. Cách liên kết system CUDA packages vào venv chờ RCC kiểm định trên Kaggle.

## Checkpoint, dung lượng và persistence

| Tài nguyên đo trên Work | Dung lượng byte |
|---|---:|
| source | 116,247 |
| dataset | 133,108,930 |
| model | 1,205,105,272 |
| wheelhouse | 145,700,637 |
| Tổng payload theo manifest, 112 file | 1,484,035,200 |
| Pinned pytorch_model.bin | 1,200,794,589 |
| Model-only serialization dry run, reload PASS | 1,200,793,923 |

Dry run dùng weights pretrained thật và đường ghi atomic của I06, không chứa optimizer hoặc kết quả huấn luyện. Thời gian CPU dry run chỉ phục vụ evidence Work. Dấu phân cách hàng nghìn trong bảng là dấu phẩy.

FP32 weights khoảng 1,12 GiB. AdamW giữ thêm hai moment FP32, dự toán last 3,35 GiB. Một run best/last khoảng 4,47 GiB ổn định, khoảng 8,95 GiB peak khi ghi cải thiện còn giữ cặp cũ và hai file đang commit. Cộng reserve 2 GiB, venv/cache và các run khác. 19,5 GiB là phần trống snapshot, helper đo lại free bytes, outputs, venv, cache và dung lượng ghi thêm trước training và checkpoint.

- Best v2 có FP32 weights, model config, identity, best epoch, validation metrics và decoding config. Last v2 thêm optimizer/scheduler/scaler, RNG Python/NumPy/Torch/CUDA, history, patience, epoch và global step. Format I05 cũ vẫn đọc để inference, và resume qua runner online cũ. Resume I06 yêu cầu identity v2. Chỉ load pickle checkpoint từ nguồn nhóm tin cậy. [PyTorch serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html)
- Ghi file tạm cùng filesystem, fsync, load kiểm tra và replace. Best mới ở best.next.pt tới khi last commit để resume có thể hoàn tất promotion sau gián đoạn. Dùng lock cho writer và cleanup. Resume qua mount đọc last tại chỗ, xác minh hash rồi copy duy nhất best sang run mới để lưu chung với last mới. Resume epoch boundary và cùng config, bundle, runtime. Hardware/driver vẫn có thể ảnh hưởng tái lập từng bit.
- Cleanup manual opt-in giới hạn ở diagnostic đã xác minh có bản lưu bền vững độc lập. Chỉ dọn best/last của run tương ứng. Cần lưu outputs cùng Saved Version trước khi session kết thúc. Save & Run khởi động notebook mới, Quick Save có tùy chọn lưu outputs. Competition submission là bước khác. [Kaggle Save Options](https://www.kaggle.com/product-feedback/161328) · [Notebook inputs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) · [Private Datasets](https://www.kaggle.com/docs/datasets)
- Kaggle thông báo 12 giờ cho CPU/GPU session phổ thông, nguồn tháng 11/2026 ghi 20 GB working/output phổ thông. Chưa xác nhận cap riêng cho Blackwell competition hoặc Saved Version của tài khoản này. Đối chiếu timer, disk free và Output Settings tại phiên chạy. 30 giờ là quota tổng được cung cấp. [Thông báo runtime Kaggle](https://www.kaggle.com/product-feedback/302908) · [Kaggle notebook docs](https://www.kaggle.com/docs/notebooks) · [D2L — Kaggle Notebooks](https://d2l.ai/chapter_appendix-tools-for-deep-learning/hosted-notebooks.html)

## Baseline và quota

BF16, micro 8, accumulation 2, eval batch 8, effective 16. Seed 42, 512/64, LR 5e-5, weight decay .01, clip 1, warmup 5%, tối đa 5 epoch, patience 2 và validation ROUGE-L. Benchmark 4×4, 8×2, 16×1 trên cùng train rows/metadata, 1 warm-up update rồi 1–8 updates đo. Log CUDA synchronized forward/backward/optimizer, samples/s, source/target tokens/s, peak allocated/reserved, loss/norm và finite/OOM. Không có số liệu GPU trong deliverable này. [PyTorch AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

| Khoản | Budget lập kế hoạch, giờ |
|---|---:|
| Verification và smoke | 0,5 |
| Benchmark | 0,5 |
| Overfit 32 | 1 |
| Pilot | 2 |
| Full training | 22 |
| Resume và contingency | 4 |
| **Tổng** | **30** |

Baseline 1.500 optimizer updates/epoch. Quota cell dùng pilot và benchmark cùng batch, precision, eval batch và decoding. Train = 24.000 / pilot training samples/s. Nhân thời gian validation và generation theo 3.000 / pilot val rows, cộng checkpoint save và session overhead. Tính kịch bản đủ 5 epoch và dùng early stopping như điều kiện dừng. Lấy save time của epoch có cải thiện để dự toán cả hai checkpoint. Chia epoch theo timer của từng session và budget còn lại.

## Manifest thay đổi

| File | Loại | Lý do, tương thích và test |
|---|---|---|
| models/mt5/model.py, tokenizer.py | Sửa | Loader local-only, kiểm tra BF16. Default giữ API cũ. Tiny HF và model thật CPU PASS. |
| models/mt5/train.py | Sửa | Đọc Input, quản lý checkpoint v2 và timing, giữ entry online. CE, resume I05 và I06 regression PASS. |
| models/mt5/evaluate.py, inference.py | Sửa | Đọc bundle và best v2, giữ schema dự đoán, giới hạn evaluation offline vào validation. CLI/syntax và timing regression. |
| models/mt5/offline.py | Mới | Audit, Arrow, model packaging, offline flags và hashes. Dataset thật và lỗi thiếu file PASS. |
| models/mt5/checkpoints.py | Mới | Preflight, atomic save, best/last, seal, restore và cleanup. Roundtrip, resume cross-directory, lỗi ghi và cleanup guard PASS. |
| models/mt5/kaggle.py | Mới | CLI preparation, probe, benchmark, quota và manual persistence. Bản sửa RCC truyền `mode` vào batch probe. Prep/probe CPU PASS. GPU pending. |
| scripts/mt5/kaggle_environment.py, requirements-mt5-kaggle.txt, constraints-mt5-kaggle.txt | Mới | Wheelhouse, isolated venv và system Torch/CUDA. Wheel resolution/imports/pip check Work PASS. |
| configs/mt5/kaggle_{baseline,smoke,overfit32,pilot}.yaml | Mới | Cấu hình GPU và các gate. Invariant tests PASS. |
| tests/mt5/test_offline.py | Mới | 11 case I06 gồm 9 test cũ và 2 case truyền precision chạy trên CPU. |
| notebooks/prepare_mt5_kaggle.ipynb, notebooks/train_mt5_kaggle.ipynb | Mới | Điều phối hai môi trường. Schema, syntax và CLI kiểm định trong Work. |
| reports/mt5/I06_{IMPLEMENTATION_REPORT,HANDOFF,STUDY_NOTES}.md, reports/mt5/I06_TEST_RESULTS.json | Mới | Báo cáo, hướng dẫn và log thực thi. |

## Chờ RCC

Chốt stack, verify wheel/CUDA bridge, BF16 và model trên Kaggle. Chạy smoke, benchmark, overfit32, pilot và resume qua Saved Version. Đo last thật, peak storage, time budget và giới hạn output/session thực tế. Chỉ full training sau khi RCC chốt cấu hình bằng validation. Không có test evaluation trong I06.
