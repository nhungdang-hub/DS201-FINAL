"""Script đánh giá (ROUGE tiếng Việt, BERTScore, hiệu năng).

Chạy từ thư mục gốc repo:
    python evaluation/evaluate.py
    python evaluation/evaluate.py --bertscore
    python evaluation/evaluate.py --models vit5:predictions_beam1.jsonl vit5:predictions_beam3.jsonl vit5:predictions_beam5.jsonl

Mỗi model dạng `tên_thư_mục` hoặc `tên_thư_mục:file_predictions` (trong outputs/).
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


# ---------- ROUGE tiếng Việt ----------
# Không dùng rouge_score mặc định vì tokenizer của nó xóa ký tự có dấu tiếng Việt.
# Tokenize: chữ thường + tách theo \w+ (giữ nguyên dấu), không stemming.
def _tok(s):
    return re.findall(r"\w+", s.lower())


def _f1(overlap, n_pred, n_ref):
    if overlap == 0:
        return 0.0
    p, r = overlap / n_pred, overlap / n_ref
    return 2 * p * r / (p + r)


def _rouge_n(pred, ref, n):
    grams = lambda t: Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    gp, gr = grams(pred), grams(ref)
    return _f1(sum((gp & gr).values()), max(sum(gp.values()), 1), max(sum(gr.values()), 1))


def _rouge_l(pred, ref):
    if not pred or not ref:
        return 0.0
    prev = [0] * (len(ref) + 1)
    for a in pred:
        cur = [0]
        for j, b in enumerate(ref):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    return _f1(prev[-1], len(pred), len(ref))


def rouge_scores(predictions, references):
    """ROUGE-1/2/L F1 trung bình, thang 0-100."""
    s = {"rouge1": [], "rouge2": [], "rougeL": []}
    for p, r in zip(predictions, references):
        p, r = _tok(p), _tok(r)
        s["rouge1"].append(_rouge_n(p, r, 1))
        s["rouge2"].append(_rouge_n(p, r, 2))
        s["rougeL"].append(_rouge_l(p, r))
    return {k: round(100 * float(np.mean(v)), 2) for k, v in s.items()}


def bert_score(predictions, references):
    from bert_score import score  # pip install bert-score
    _, _, f1 = score(predictions, references, lang="vi", batch_size=32)
    return round(100 * float(f1.mean()), 2)


# ---------- Đọc dữ liệu ----------
HF_DATASET = "hnhung/DS201"   # dataset trên Hugging Face: cột id, text, summary, source; split train/validation/test


def load_split(split):
    """Tải một split ("train" / "validation" / "test") từ Hugging Face."""
    from datasets import load_dataset
    return [dict(r) for r in load_dataset(HF_DATASET, split=split)]


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def lead1(text):
    """Baseline Lead-1: câu đầu tiên của nội dung."""
    return re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]


def fmt_time(sec):
    return "—" if sec is None else f"{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", default="outputs")
    ap.add_argument("--models", nargs="+", default=["seq2seq_gru", "mt5", "vit5"])
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--save_dir", default="reports")
    a = ap.parse_args()

    test = {r["id"]: r for r in load_split("test")}
    ids = list(test)
    refs = [test[i]["summary"] for i in ids]

    runs = {"Lead-1": {"preds": [lead1(test[i]["text"]) for i in ids], "times": [], "dir": None}}
    for spec in a.models:
        name, _, fname = spec.partition(":")
        fname = fname or "predictions.jsonl"
        path = Path(a.outputs_dir) / name / fname
        if not path.exists():
            print(f"[bỏ qua] chưa có {path}")
            continue
        recs = {r["id"]: r for r in read_jsonl(path)}
        if set(recs) != set(ids):
            raise SystemExit(f"{path}: tập ID khác test set "
                             f"(thiếu {len(set(ids) - set(recs))}, thừa {len(set(recs) - set(ids))})")
        if any(recs[i]["reference"] != test[i]["summary"] for i in ids):
            print(f"[cảnh báo] {path}: reference không khớp test set")
        label = name if fname == "predictions.jsonl" else f"{name} ({fname.replace('predictions_', '').replace('.jsonl', '')})"
        runs[label] = {"preds": [recs[i]["prediction"] for i in ids],
                       "times": [recs[i]["inference_time_ms"] for i in ids if "inference_time_ms" in recs[i]],
                       "dir": Path(a.outputs_dir) / name}

    results = {}
    for label, run in runs.items():
        res = rouge_scores(run["preds"], refs)
        if a.bertscore:
            res["bertscore"] = bert_score(run["preds"], refs)
        res["gen_words"] = round(float(np.mean([len(p.split()) for p in run["preds"]])), 2)
        res["inference_ms"] = round(float(np.mean(run["times"])), 2) if run["times"] else None
        cfg_path = run["dir"] / "config.json" if run["dir"] else None
        cfg = json.load(open(cfg_path)) if cfg_path and cfg_path.exists() else {}
        res["parameters"] = cfg.get("num_parameters")
        res["train_time_s"] = cfg.get("train_time_seconds")
        results[label] = res
    results["_reference_gen_words"] = round(float(np.mean([len(r.split()) for r in refs])), 2)

    # ---------- Bảng markdown ----------
    cols = ["ROUGE-1", "ROUGE-2", "ROUGE-L"] + (["BERTScore"] if a.bertscore else [])
    lines = ["### Kết quả chính (test set)", "",
             "| Model | " + " | ".join(cols) + " | Độ dài (từ) |",
             "| --- |" + " --- |" * (len(cols) + 1)]
    for label, r in results.items():
        if label.startswith("_"):
            continue
        vals = [r["rouge1"], r["rouge2"], r["rougeL"]] + ([r["bertscore"]] if a.bertscore else [])
        lines.append(f"| {label} | " + " | ".join(str(v) for v in vals) + f" | {r['gen_words']} |")
    lines += ["", f"Độ dài tiêu đề gốc trung bình: {results['_reference_gen_words']} từ", "",
              "### Hiệu năng", "", "| Model | Parameters | Train time | Inference (ms/mẫu) |", "| --- | --- | --- | --- |"]
    for label, r in results.items():
        if label.startswith("_") or label == "Lead-1":
            continue
        params = "—" if r["parameters"] is None else f"{r['parameters'] / 1e6:.1f}M"
        inf = "—" if r["inference_ms"] is None else r["inference_ms"]
        lines.append(f"| {label} | {params} | {fmt_time(r['train_time_s'])} | {inf} |")
    md = "\n".join(lines)
    print(md)

    save = Path(a.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(save / "evaluation_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(save / "evaluation_results.md", "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main()
