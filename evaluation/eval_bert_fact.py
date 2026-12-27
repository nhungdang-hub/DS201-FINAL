"""evaluation/eval_bert_fact.py: BERTScore (cấu hình nhóm đã chốt) + phiếu chấm factuality, trên validation.
Đặt cạnh compare.py và metrics.py.
Cần: pip install bert-score==0.3.13 datasets transformers sentencepiece

    # ViT5 (file đầu tiên là baseline, các file sau là phương pháp mới)
    python eval_bert_fact.py predictions_IS0.jsonl predictions_IS4a.jsonl predictions_cad_0.25.jsonl --ids pilot_ids.json
    # mT5: thêm --tokenizer <checkpoint> --max_len 768
    # GRU: thêm --trunc_csv per_sample_analysis.csv --trunc_col <tên cột cờ>

Ra: bertscore.json, phieu_factuality.csv (gửi người chấm), answer_key.json (giữ lại).
"""
import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path

import numpy as np
from bert_score import BERTScorer
from datasets import load_dataset

from compare import DATASET, REVISION, truncated_from_csv, truncated_ids
from metrics import bootstrap


def read(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def nfc(xs):
    return [unicodedata.normalize("NFC", x.strip()) for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="baseline trước, sau đó các phương pháp mới")
    ap.add_argument("--ids", required=True, help="pilot_ids.json: chọn bài chấm factuality trong danh sách này")
    ap.add_argument("--n", type=int, default=50, help="số bài bị cắt đưa vào phiếu")
    ap.add_argument("--tokenizer", default="VietAI/vit5-base")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--trunc_csv")
    ap.add_argument("--trunc_col")
    ap.add_argument("--id_col", default="id")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--bert_only", action="store_true")
    mode.add_argument("--fact_only", action="store_true")
    a = ap.parse_args()

    names = [Path(p).stem.replace("predictions_", "") for p in a.files]
    if len(set(names)) != len(names):
        raise SystemExit("Các file dự đoán phải khác tên nhau")
    runs = {n: read(p) for n, p in zip(names, a.files)}
    base = names[0]

    if not a.fact_only:
        # 1. BERTScore
        scorer = BERTScorer(model_type="bert-base-multilingual-cased", num_layers=9, batch_size=32, idf=False, rescale_with_baseline=False, use_fast_tokenizer=False)
        bs = {}
        for name, rows in runs.items():
            _, _, f1 = scorer.score(nfc([r["prediction"] for r in rows.values()]),
                                    nfc([r["reference"] for r in rows.values()]))
            bs[name] = dict(zip(rows, (100 * f1.detach().cpu().numpy()).tolist()))
        result = {base: {"n": len(bs[base]), "bertscore": float(np.mean(list(bs[base].values())))}}
        for name in names[1:]:
            ids = list(bs[name])   # so trên đúng các ID của file mới (pilot hoặc đủ 3.000)
            if any(i not in bs[base] or runs[name][i]["reference"] != runs[base][i]["reference"] for i in ids):
                raise SystemExit(f"{name}: ID hoặc tiêu đề gốc không khớp baseline")
            diff = np.array([bs[name][i] - bs[base][i] for i in ids])
            result[name] = {"n": len(ids), "bertscore": float(np.mean([bs[name][i] for i in ids])),
                            "baseline_same_ids": float(np.mean([bs[base][i] for i in ids])),
                            "delta_ci95": [float(v) for v in bootstrap(diff)]}
        Path("bertscore_per_sample.json").write_text(json.dumps(bs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        Path("bertscore.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    if a.bert_only:
        return

    # 2. Phiếu factuality
    if len(names) > 8:
        raise SystemExit("Phiếu factuality chỉ hỗ trợ tối đa 8 phương pháp trong runner này")
    pool = json.loads(Path(a.ids).read_text(encoding="utf-8"))
    missing = [i for i in pool if any(i not in r for r in runs.values())]
    if missing:
        raise SystemExit(f"{len(missing)} ID trong --ids không có ở đủ mọi file, ví dụ {missing[:3]}")
    if a.trunc_csv:
        cut = truncated_from_csv(pool, a.trunc_csv, a.trunc_col, a.id_col)
    else:
        cut = truncated_ids(pool, a.tokenizer, a.max_len)
    ds = load_dataset(DATASET, split="validation", revision=REVISION)
    text = dict(zip(ds["id"], ds["text"]))
    rng = random.Random(42)
    candidates = [i for i in pool if i in cut]
    chosen = rng.sample(candidates, min(a.n, len(candidates)))
    sheet, key = [], {}
    for n, i in enumerate(chosen, 1):
        titles = {}   # tiêu đề giống nhau chỉ chấm một lần
        for name in names:
            titles.setdefault(runs[name][i]["prediction"], []).append(name)
        options = list(titles.items())
        rng.shuffle(options)
        for k, (title, methods) in enumerate(options):
            opt = "ABCDEFGH"[k]
            key[f"{n}-{opt}"] = {"id": i, "methods": methods}
            sheet.append({"bai": n, "phuong_an": opt, "noi_dung_bai_bao": text[i] if k == 0 else "",
                          "tieu_de": title, "factuality_1_5": "", "loai_loi": "", "ghi_chu": ""})
    with open("phieu_factuality.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    Path("answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Phiếu: {len(chosen)} bài, {len(sheet)} tiêu đề")


if __name__ == "__main__":
    main()
