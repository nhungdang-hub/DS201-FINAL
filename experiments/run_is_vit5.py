"""experiments/vit5/run_is_vit5.py: pilot / validation Input Selection cho ViT5.
Đặt input_selector.py, metrics.py, compare.py cùng thư mục với file này.

    python run_is_vit5.py --model_dir outputs/vit5_1024/best_model \
        --baseline predictions_val_beam3.jsonl --ids pilot_ids.json

Bỏ --ids để chạy đủ 3.000 mẫu (kèm --methods các cấu hình được giữ lại).
IS0 được chạy trước và phải khớp --baseline, nếu lệch thì script dừng.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from compare import DATASET, REVISION, compare
from input_selector import METHODS, hf_budget, select_input
from metrics import load_predictions, score_rows

MAX_INPUT, BEAM, MAX_NEW = 1024, 3, 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--methods", nargs="+", default=[m for m in METHODS if m != "IS0"])
    ap.add_argument("--out_dir", default="outputs/is_vit5")
    a = ap.parse_args()

    ds = load_dataset(DATASET, split="validation", revision=REVISION)
    data = {r["id"]: r for r in ds}
    ids = json.loads(Path(a.ids).read_text()) if a.ids else list(data)
    saved = {}
    with open(a.baseline, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            saved[r["id"]] = r["prediction"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_dir, torch_dtype=torch.float32).to(device).eval()
    budget = hf_budget(tok)
    cache = {}   # cùng input -> cùng kết quả, bài không bị cắt chỉ sinh một lần

    @torch.no_grad()
    def generate(text):
        if text not in cache:
            start = time.perf_counter()
            enc = tok(text, max_length=MAX_INPUT, truncation=True, return_tensors="pt").to(device)
            out = model.generate(**enc, num_beams=BEAM, max_new_tokens=MAX_NEW, length_penalty=1.0,
                                 do_sample=False, early_stopping=True)
            pred = tok.decode(out[0], skip_special_tokens=True).strip()   # .decode đã đưa kết quả về CPU
            cache[text] = (pred, (time.perf_counter() - start) * 1000)
        return cache[text]

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(method):
        path = out_dir / f"predictions_{method}.jsonl"
        cut = set()
        with open(path, "w", encoding="utf-8") as f:
            for n, i in enumerate(ids, 1):
                start = time.perf_counter()
                text, info = select_input(data[i]["text"], budget, MAX_INPUT, method)
                select_ms = (time.perf_counter() - start) * 1000
                pred, gen_ms = generate(text)
                if info["baseline_truncated"]:
                    cut.add(i)
                f.write(json.dumps({"id": i, "reference": data[i]["summary"], "prediction": pred,
                                    "method": method, "split": "validation",
                                    "select_ms": round(select_ms, 2), "generate_ms": round(gen_ms, 2),
                                    "selection_info": info}, ensure_ascii=False) + "\n")
                if n % 100 == 0:
                    print(f"{method}: {n}/{len(ids)}")
        return path, cut

    path, cut = run("IS0")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    diff = [r["id"] for r in rows if r["prediction"] != saved[r["id"]].strip()]
    if diff:
        raise SystemExit(f"IS0 lệch baseline ở {len(diff)}/{len(ids)} bài, ví dụ {diff[:3]}. Dừng.")
    print(f"IS0 khớp baseline. Số bài bị cắt: {len(cut)}/{len(ids)}")

    base = score_rows(load_predictions(path))
    summary = {}
    for method in a.methods:
        path, _ = run(method)
        summary[method] = compare(base, score_rows(load_predictions(path)), ids, cut)
        for group, r in summary[method].items():
            mean, low, high = r["delta"]
            print(f"{method} | {group} (n={r['n']}): R-L {r['rougeL'][1]:.2f}, Δ {mean:+.2f} [{low:+.2f}; {high:+.2f}]")
    info = {"model_dir": a.model_dir, "dataset_revision": REVISION, "beam": BEAM, "max_input": MAX_INPUT,
            "max_new_tokens": MAX_NEW, "n": len(ids), "torch": torch.__version__,
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None}
    (out_dir / "summary.json").write_text(
        json.dumps({"run_info": info, "results": summary}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")


if __name__ == "__main__":
    main()
