"""P4: chạy test ViT5 một lần, IS0 (cấu hình chính) và IS4a (ablation). Beam 3, input 1024.

    python run_test_vit5.py --model_dir <vit5_1024/best_model>
"""
import argparse
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from bert_score import BERTScorer
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from compare import DATASET, REVISION, compare
from input_selector import hf_budget, select_input
from metrics import bootstrap, load_predictions, score_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    a = ap.parse_args()
    out_dir = Path("outputs/test_vit5")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_dir, torch_dtype=torch.float32).to(device).eval()
    budget = hf_budget(tok)

    @torch.no_grad()
    def generate(text):
        start = time.perf_counter()
        enc = tok(text, max_length=1024, truncation=True, return_tensors="pt").to(device)
        out = model.generate(**enc, num_beams=3, max_new_tokens=64, length_penalty=1.0,
                             do_sample=False, early_stopping=True)
        pred = tok.decode(out[0], skip_special_tokens=True).strip()
        return pred, (time.perf_counter() - start) * 1000

    # Kiểm tra môi trường trên 20 bài validation trước khi đụng tới test
    val = load_dataset(DATASET, split="validation", revision=REVISION)
    val = {r["id"]: r["text"] for r in val}
    with open("predictions_val_beam3.jsonl", encoding="utf-8") as f:
        saved = [json.loads(line) for line in f][:20]
    diff = [r["id"] for r in saved if generate(val[r["id"]])[0] != r["prediction"].strip()]
    if diff:
        raise SystemExit(f"Lệch baseline validation ở {len(diff)}/20 bài. Dừng, chưa chạy test.")
    print("Khớp baseline validation 20/20. Bắt đầu test.")

    data = list(load_dataset(DATASET, split="test", revision=REVISION))
    if len(data) != 3000 or len({r["id"] for r in data}) != 3000:
        raise SystemExit("Test không đúng 3.000 ID duy nhất")
    ids = [r["id"] for r in data]
    cache, cut = {}, set()
    for method in ("IS0", "IS4a"):
        with open(out_dir / f"predictions_test_{method}.jsonl", "w", encoding="utf-8") as f:
            for n, r in enumerate(data, 1):
                start = time.perf_counter()
                text, info = select_input(r["text"], budget, 1024, method)
                select_ms = (time.perf_counter() - start) * 1000
                if text not in cache:   # bài không bị cắt: IS4a trùng input IS0
                    cache[text] = generate(text)
                pred, gen_ms = cache[text]
                if info["baseline_truncated"]:
                    cut.add(r["id"])
                f.write(json.dumps({"id": r["id"], "reference": r["summary"], "prediction": pred,
                                    "model": "vit5", "method": method, "split": "test",
                                    "inference_time_ms": round(select_ms + gen_ms, 2),
                                    "selection_info": info}, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    print(f"{method}: {n}/3000")

    rows = {m: load_predictions(out_dir / f"predictions_test_{m}.jsonl") for m in ("IS0", "IS4a")}
    scored = {m: score_rows(rows[m]) for m in rows}
    rouge = compare(scored["IS0"], scored["IS4a"], ids, cut)

    scorer = BERTScorer(model_type="bert-base-multilingual-cased", num_layers=9, batch_size=32)
    nfc = lambda s: unicodedata.normalize("NFC", s.strip())
    bs, latency = {}, {}
    for m in ("IS0", "IS4a"):
        with open(out_dir / f"predictions_test_{m}.jsonl", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
        _, _, f1 = scorer.score([nfc(r["prediction"]) for r in lines], [nfc(r["reference"]) for r in lines])
        bs[m] = 100 * f1.numpy()
        latency[m] = float(np.mean([r["inference_time_ms"] for r in lines]))

    result = {
        "run_info": {"split": "test", "dataset_revision": REVISION, "model_dir": a.model_dir, "beam": 3,
                     "max_input": 1024, "max_new_tokens": 64, "torch": torch.__version__, "n": 3000,
                     "n_truncated": len(cut),
                     "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None},
        "rouge": rouge,
        "bertscore": {"IS0": float(bs["IS0"].mean()), "IS4a": float(bs["IS4a"].mean()),
                      "delta_ci95": [float(v) for v in bootstrap(bs["IS4a"] - bs["IS0"])]},
        "latency_ms": latency,
    }
    text = json.dumps(result, indent=2, ensure_ascii=False, default=float)
    (out_dir / "test_summary.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
