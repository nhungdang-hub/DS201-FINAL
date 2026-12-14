"""Script chấm chung: ROUGE-1/2/L và paired bootstrap.

Chấm một file:   python evaluate.py predictions.jsonl
So hai file:     python evaluate.py predictions_A.jsonl predictions_B.jsonl
Kiểm ba file:    python evaluate.py gru.jsonl mt5.jsonl vit5.jsonl
Cần cài:         pip install numpy
"""
import json
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

EXPECTED_N = 3000


def tokens(s):
    return re.findall(r"\w+", unicodedata.normalize("NFC", s).lower())


def f1(match, n_pred, n_ref):
    if match == 0:
        return 0.0
    p, r = match / n_pred, match / n_ref
    return 2 * p * r / (p + r)


def rouge_n(p, r, n):
    cp = Counter(zip(*[p[i:] for i in range(n)]))
    cr = Counter(zip(*[r[i:] for i in range(n)]))
    return f1(sum((cp & cr).values()), sum(cp.values()), sum(cr.values()))


def rouge_l(p, r):
    dp = [0] * (len(r) + 1)
    for x in p:
        prev = 0
        for j, y in enumerate(r, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return f1(dp[-1], len(p), len(r))


def score_file(path):
    scores = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            x = json.loads(line)
            if x["id"] in scores:
                sys.exit(f"{path}: trùng id {x['id']}")
            p, r = tokens(x["prediction"]), tokens(x["reference"])
            scores[x["id"]] = {
                "rouge1": rouge_n(p, r, 1),
                "rouge2": rouge_n(p, r, 2),
                "rougeL": rouge_l(p, r),
                "length": len(p),
                "ref": r,
            }
    if not scores:
        sys.exit(f"{path}: file rỗng")
    if len(scores) != EXPECTED_N:
        print(f"CẢNH BÁO: {path} có {len(scores)} mẫu, cần {EXPECTED_N}")
    return scores


def report(path, s):
    print(f"\n{path} (n = {len(s)})")
    for key, name in [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")]:
        print(f"  {name}: {100 * np.mean([v[key] for v in s.values()]):.2f}")
    print(f"  Độ dài sinh trung bình: {np.mean([v['length'] for v in s.values()]):.1f} âm tiết")


def bootstrap(a, b, n_iter=10_000, seed=42):
    if a.keys() != b.keys():
        sys.exit("Hai file không cùng danh sách ID")
    ids = sorted(a, key=str)
    if any(a[i]["ref"] != b[i]["ref"] for i in ids):
        sys.exit("Hai file có tiêu đề gốc khác nhau ở cùng một ID")
    d = 100 * np.array([b[i]["rougeL"] - a[i]["rougeL"] for i in ids])
    rng = np.random.default_rng(seed)
    means = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_iter)]
    low, high = np.percentile(means, [2.5, 97.5])
    print(f"\nROUGE-L (B - A): {d.mean():+.2f}, khoảng tin cậy 95% [{low:+.2f}; {high:+.2f}]")
    print("Khoảng chứa 0: chưa đủ bằng chứng" if low <= 0 <= high else "Khoảng không chứa 0: chênh lệch đáng tin")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    results = [score_file(p) for p in sys.argv[1:]]
    for path, s in zip(sys.argv[1:], results):
        report(path, s)
        first = results[0]
        if s.keys() != first.keys() or any(s[i]["ref"] != first[i]["ref"] for i in s):
            sys.exit(f"{path}: ID hoặc tiêu đề gốc không khớp với {sys.argv[1]}")
    if len(results) == 2:
        bootstrap(*results)
