"""evaluation/compare.py: so sánh baseline với một phương pháp mới (IS, CAD) trên validation.
Đặt cạnh metrics.py (không sửa metrics.py). Cần: pip install numpy datasets transformers sentencepiece

    python evaluation/compare.py base.jsonl new.jsonl
    python evaluation/compare.py base.jsonl new.jsonl --ids pilot_ids.json     # chỉ chấm 300 ID pilot
    # GRU (tokenizer riêng): lấy cờ truncation có sẵn từ CSV, có cột "id" và một cột cờ
    python evaluation/compare.py base.jsonl new.jsonl --trunc_csv per_sample_analysis.csv --trunc_col <tên cột>

In ROUGE và chênh lệch (bootstrap ghép cặp, CI 95%) cho: toàn bộ, bài bị cắt, bài không bị cắt.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from metrics import bootstrap, load_predictions, score_rows

DATASET = "hnhung/DS201"
REVISION = "42856650cd0293317bae6345b7574950a92ba929"


def truncated_ids(ids, tokenizer_name, max_len):
    """ID các bài dài hơn max_len token (tính cả EOS), tức là bị cắt ở baseline."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    ds = load_dataset(DATASET, split="validation", revision=REVISION)
    text = dict(zip(ds["id"], ds["text"]))
    return {i for i in ids if len(tok(text[i])["input_ids"]) > max_len}


def truncated_from_csv(ids, path, col, id_col):
    """ID bị cắt theo cờ trong CSV (True/False hoặc 1/0). Thiếu ID hay giá trị lạ thì dừng."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if col not in cols or id_col not in cols:
            raise SystemExit(f"CSV không có cột '{id_col}' hoặc '{col}'. Các cột: {cols}")
        flags = {}
        for r in reader:
            value = r[col].strip().lower()
            if value not in ("true", "false", "1", "0"):
                raise SystemExit(f"Giá trị cờ không hợp lệ ở ID {r[id_col]}: {r[col]!r}")
            if r[id_col] in flags:
                raise SystemExit(f"CSV trùng ID {r[id_col]}")
            flags[r[id_col]] = value in ("true", "1")
    missing = [i for i in ids if i not in flags]
    if missing:
        raise SystemExit(f"CSV thiếu {len(missing)} ID, ví dụ {missing[:3]}")
    return {i for i in ids if flags[i]}


def compare(base, new, ids, cut):
    out = {}
    for name, group in (("toàn bộ", ids), ("bị cắt", [i for i in ids if i in cut]),
                        ("không bị cắt", [i for i in ids if i not in cut])):
        if not group:
            continue
        row = {"n": len(group)}
        for m in ("rouge1", "rouge2", "rougeL"):
            row[m] = (100 * np.mean([base[i][m] for i in group]), 100 * np.mean([new[i][m] for i in group]))
        diff = 100 * np.array([new[i]["rougeL"] - base[i]["rougeL"] for i in group])
        row["delta"] = bootstrap(diff)
        out[name] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--ids", help="file JSON danh sách ID (mặc định: mọi ID của base)")
    ap.add_argument("--tokenizer", default="VietAI/vit5-base")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--trunc_csv", help="CSV có sẵn cờ truncation (dùng cho GRU)")
    ap.add_argument("--trunc_col", help="tên cột cờ trong CSV")
    ap.add_argument("--id_col", default="id")
    a = ap.parse_args()
    if bool(a.trunc_csv) != bool(a.trunc_col):
        ap.error("--trunc_csv và --trunc_col phải đi cùng nhau")

    base, new = score_rows(load_predictions(a.base)), score_rows(load_predictions(a.new))
    ids = json.loads(Path(a.ids).read_text()) if a.ids else list(base)
    missing = [i for i in ids if i not in base or i not in new]
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ID trong file dự đoán, ví dụ {missing[:3]}")
    if any(base[i]["ref"] != new[i]["ref"] for i in ids):
        raise SystemExit("Tiêu đề gốc của hai file không khớp")

    if a.trunc_csv:
        cut = truncated_from_csv(ids, a.trunc_csv, a.trunc_col, a.id_col)
    else:
        cut = truncated_ids(ids, a.tokenizer, a.max_len)
    res = compare(base, new, ids, cut)
    print("| Nhóm | n | R-1 | R-2 | R-L | Δ R-L [CI 95%] |\n|---|---|---|---|---|---|")
    for name, r in res.items():
        cells = " | ".join(f"{r[m][0]:.2f} → {r[m][1]:.2f}" for m in ("rouge1", "rouge2", "rougeL"))
        mean, low, high = r["delta"]
        print(f"| {name} | {r['n']} | {cells} | {mean:+.2f} [{low:+.2f}; {high:+.2f}] |")


if __name__ == "__main__":
    main()
