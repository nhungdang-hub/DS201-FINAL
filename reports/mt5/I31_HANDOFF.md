# Bàn giao I31 · TV2 mT5-small

**Base đã xác minh** `nhungdang-hub/DS201-FINAL` · `main` · `98ea6e759dcbd30844b64b3a3135b1e2be2573d5`.

Hồ sơ cuối dùng 768 token, LR 3e-4, seed 42, checkpoint epoch 5, Beam 4 và tối đa 64 token sinh mới. ROUGE-1/2/L validation là **31,15 / 18,16 / 27,98** theo metric chung. Source được kiểm thử trên Linux CPU. [Kết quả kiểm thử](I31_TEST_RESULTS.json) ghi mức xác minh của từng hạng mục.

## Áp overlay trên Windows khi I14 Revised đang stage

Dùng PowerShell tại repo root. Lưu ZIP I14 Revised và ZIP I31 ngoài repo. Lệnh sau cập nhật ref từ remote và tạo bản sao diff trước khi chép tệp, đồng thời giữ index làm việc.

```powershell
git fetch origin main
$base = '98ea6e759dcbd30844b64b3a3135b1e2be2573d5'
if ((git rev-parse HEAD) -ne $base -or (git rev-parse FETCH_HEAD) -ne $base) {
    throw 'HEAD local hoặc origin/main đã khác base I31. Đối chiếu riêng README và các path TV2 trước khi áp.'
}
$backup = Join-Path ([System.IO.Path]::GetTempPath()) ("ds201-before-i31-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $backup | Out-Null
git status --short
git diff --cached --binary --output="$backup/staged.patch"
git diff --binary --output="$backup/unstaged.patch"
$i14 = 'D:/ds201-private/TV2_I14_Source_Integration_Revised(2).zip'
$i31 = 'D:/ds201-private/TV2_I31_FINAL_SOURCE.zip'
```

Chạy khối kế tiếp. Nó đối chiếu từng đường dẫn với blob của HEAD, index, ZIP I14 và ZIP I31 theo quy tắc xuống dòng của Git. Nếu gặp xung đột, toàn bộ bước chép dừng trước khi ghi. Giữ lại chỉnh sửa riêng ở các đường dẫn được báo và ghép thủ công phần TV2 trước khi stage.

```powershell
@'
from pathlib import Path, PurePosixPath
from subprocess import PIPE, run
import sys
from zipfile import ZipFile

base = "98ea6e759dcbd30844b64b3a3135b1e2be2573d5"
roots = ("configs/mt5/", "models/mt5/", "reports/mt5/", "scripts/mt5/", "tests/mt5/")
exact = {"README.md", "requirements/mt5.txt", "requirements-mt5-kaggle.txt",
         "constraints-mt5-kaggle.txt", "notebooks/train_mt5.ipynb",
         "notebooks/prepare_mt5_kaggle.ipynb", "notebooks/train_mt5_kaggle.ipynb"}

def git(*args, data=None, required=True):
    result = run(["git", *args], input=data, stdout=PIPE, stderr=PIPE)
    if result.returncode and required:
        raise SystemExit(result.stderr.decode(errors="replace"))
    return result.stdout.strip().decode() if result.returncode == 0 else None

def blob(name, data):
    return git("hash-object", f"--path={name}", "--stdin", data=data)

if git("rev-parse", "--show-prefix") or git("rev-parse", "HEAD") != base or git("ls-files", "-u"):
    raise SystemExit("Dùng repo root, đúng HEAD I31 và xử lý conflict index trước.")

with ZipFile(sys.argv[1]) as old, ZipFile(sys.argv[2]) as final:
    names = final.namelist()
    if len(names) != len(set(names)) or final.testzip() is not None:
        raise SystemExit("Overlay có tên lặp hoặc lỗi CRC.")
    old_names = set(old.namelist())
    problems = []
    updates = []
    for name in names:
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or path.as_posix() != name
                or "\\" in name or ":" in name or name in {"", "."}
                or not (name in exact or name.startswith(roots))):
            raise SystemExit(f"Đường dẫn overlay ngoài phạm vi TV2: {name}")
        target = Path(name)
        if (any(item.is_symlink() for item in (target, *target.parents))
                or any(parent.exists() and not parent.is_dir() for parent in target.parents)):
            problems.append(name)
            continue
        head = git("rev-parse", "--verify", f"HEAD:{name}", required=False)
        index = git("rev-parse", "--verify", f":{name}", required=False)
        previous = blob(name, old.read(name)) if name in old_names else None
        data = final.read(name)
        incoming = blob(name, data)
        working = blob(name, target.read_bytes()) if target.is_file() else None
        if ((target.exists() and not target.is_file())
                or (head is not None and index is None)
                or index not in {None, head, previous, incoming}
                or working not in ({index, incoming} if index else {None, previous, incoming})):
            problems.append(name)
        elif working != incoming:
            updates.append((target, data))
    if problems:
        raise SystemExit("Đã dừng trước khi ghi. Rà soát các đường dẫn:\n" + "\n".join(problems))
    for target, data in updates:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    print(f"Đã cập nhật {len(updates)} tệp TV2/README. Git index giữ nguyên.")
'@ | python -X utf8 - "$i14" "$i31"
if ($LASTEXITCODE -ne 0) { throw 'Overlay chưa được áp. Xem đường dẫn cần rà soát.' }
git status --short
git diff -- README.md
git diff --check
```

Tệp I14 đang stage vẫn hiển thị trong index cũ cho đến khi bạn stage phiên bản I31. Sau khi RCC duyệt nội dung, stage đúng các đường dẫn trong overlay. Kiểm tra danh sách staged của cả repo trước khi tự commit. Nếu có thay đổi đã stage của thành viên khác, phối hợp với thành viên đó để giữ đúng phạm vi commit.

```powershell
python -c "import subprocess,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); paths=b''.join(n.encode()+bytes(1) for n in z.namelist()); subprocess.run(['git','add','--pathspec-from-file=-','--pathspec-file-nul'],input=paths,check=True)" "$i31"
git diff --cached --check
git diff --cached --name-status
git diff --cached --stat
```

## Suy luận, validation và tái lập từ dữ liệu đã lưu

- Dùng [cấu hình inference I31](../../configs/mt5/best.yaml) cùng checkpoint epoch 5 gắn SHA-256 `e2c3fdd92babab6c26bfbf7445f7b19af5a53bdcea1e2f25424150dd9741d2df`. `--config` áp Beam 4 và giới hạn 64 token. Mặc định của CLI cũ khi bỏ `--config` vẫn là Greedy và có thể ghi đè bằng `--num-beams`.
- Dùng Input gốc đã seal để checkpoint khớp identity. Đặt biến bên dưới ở PowerShell với đường dẫn thật. Chọn Ubuntu WSL 2 cho test CPU và quy trình I06 có khóa file Linux. Kaggle GPU dùng Input gốc, tài sản cục bộ và Internet OFF.
- [Cấu hình train 768/42](../../configs/mt5/experiments/length_768.yaml) và [winner lịch sử I14](../../configs/mt5/experiments/best_i14.yaml) lưu Greedy. [Các cấu hình seed khác](../../configs/mt5/experiments/) và [metadata run](experiments/i31/configs/) lưu các biến thể nghiên cứu. Các lệnh `scripts.mt5.export_best` và `scripts.mt5.pack_best` gọi hồ sơ lịch sử I14 của 1024. [Handoff I14](SOURCE_HANDOFF.md) ghi quy trình cũ.
- Preparation notebook I06 yêu cầu HEAD gốc `b91ee0846f06ed6fb2efbd3577e42760f9baa0b0` cùng overlay I06 theo danh sách cho phép trong notebook. Để tái lập I06 từ đầu, dùng detached checkout ở commit đó và gói I06 hoặc các đường dẫn I06 trích từ I14 theo handoff lịch sử. I31 chạy từ repo tích hợp và đọc Input gốc đã seal. Overlay I31 áp vào `main` ở base I31.
- GPU export I29 và benchmark I30 có lệnh lưu dưới đây để RCC tra cứu. Thực thi từ repo root trong đúng môi trường Kaggle GPU, chỉ khi nhóm cần tái lập. Các thư mục truyền vào phải nằm ngoài repo. Metadata export lấy từ kit I29, gồm bản predictions riêng và `inference.py` mà export ZIP cần. Benchmark đọc manifest từ thư mục đầu ra có bản `benchmark_input_manifest.json` I30.

```powershell
python -m models.mt5.evaluate --config configs/mt5/best.yaml --checkpoint $ckpt `
  --offline-input $bundle --split validation --batch-size 1 --device cuda --precision bf16 `
  --output-dir outputs/mt5/i31/validation
python -m models.mt5.group_evaluate "D:/ds201-private/validation-predictions.jsonl"
```

Hai biến `$ckpt` và `$bundle` là đường dẫn checkpoint/Input như [README](../../README.md) minh họa. Dữ liệu chấm được giữ bên ngoài Git. Lệnh chấm trên tệp predictions sử dụng cùng công thức với đánh giá tích hợp `--metric group`. `--metric legacy` giữ thang 0–1.

```bash
python -m scripts.mt5.verify_final_results /private/tv2_unified_results_light_FINAL.zip
python -m scripts.mt5.export_i29 /private/i28/best.pt /private/i06-input /private/I29-kit/metadata /private/TV2_FINAL_MODEL.zip
python -m scripts.mt5.benchmark_i30 /private/i06-input /private/TV2_FINAL_MODEL.zip /private/I30-output
```

I29 báo cáo **PASS 8/8**. I31 đối chiếu **520/520** dự đoán I30 và tính lại latency từ dữ liệu lưu sẵn. GPU export và benchmark chưa được chạy lại ở I31. Ba training seed, equivalence thăm dò, factual review AI, GPU khác nhau và việc chưa đánh giá test được ghi trong [bằng chứng thực nghiệm](experiments/i31/README.md).
