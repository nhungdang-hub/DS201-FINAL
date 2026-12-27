"""evaluation/metrics.py: chấm điểm thí nghiệm decoding (validation, sau đó test).

Logic ROUGE (tokenize, F1, LCS) và paired bootstrap giữ y nguyên evaluate.py.
Chạy SAU KHI cả ba model đã sinh xong file dự đoán. Không cần GPU. Cần: pip install numpy

CÁCH DÙNG
  Validation, một model (so beam 3 và 5 với greedy, chọn beam):
      python metrics.py outputs/mt5
  Validation, cả ba model (kiểm cùng ID, in bảng tổng hợp):
      python metrics.py outputs/seq2seq_gru outputs/mt5 outputs/vit5
  Test (chỉ beam đã chọn ở bước validation, đọc từ beam_selection_val.json):
      python metrics.py outputs/mt5 --split test
  Đổi ngưỡng chọn beam:  --delta 0.5      Xem môi trường:  python metrics.py --env

FILE ĐẦU VÀO trong outputs/<model>/ (k = 1, 3, 5; split = val hoặc test)
  predictions_{split}_beam{k}.jsonl   mỗi dòng gồm:
      id, reference, prediction, source, inference_time_ms,
      generated_tokens  = số token của tiêu đề sinh ra, KHÔNG tính token bắt đầu, EOS, PAD
      hit_max_len       = true nếu dừng vì đủ 64 token mà chưa sinh EOS, ngược lại false
  run_info_{split}_beam{k}.json       tạo bằng save_run_info() ngay sau khi chạy xong beam k

Trong code decoding của mình, sau mỗi lượt chạy:
      from metrics import save_run_info
      save_run_info("outputs/mt5", beam=k, split="val",
                    peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 2**20)
  (gọi torch.cuda.reset_peak_memory_stats() ngay trước lượt chạy)
"""
import argparse
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

EXPECTED_N = 3000
BEAMS = (1, 3, 5)
DELTA = 0.2          # ngưỡng chọn beam (ROUGE-L, thang 100); nhóm chốt trước khi chạy
N_BOOT = 10_000      # số lần bootstrap, một con số duy nhất cho cả nhóm
SEED = 42
EXPECTED_ENV = {"torch": "2.11.0+cu130", "python": "3.13.16"}        # mọi model
EXPECTED_ENV_HF = {"transformers": "4.57.6", "sentencepiece": "0.2.2"}  # mT5 và ViT5
BAD_OUTPUT = re.compile(r"<\s*/?\s*(unk|pad|sos|eos|bos|s|extra_id_\d+)\s*>|▁", re.I)
SPLITS = {
    "val": {"pred": "predictions_val_beam{k}.jsonl", "metrics": "validation_metrics_beam{k}.json",
            "info": "run_info_val_beam{k}.json", "label": "validation"},
    "test": {"pred": "predictions_test_beam{k}.jsonl", "metrics": "test_metrics_beam{k}.json",
             "info": "run_info_test_beam{k}.json", "label": "test"},
}


# ---------------------------------------------------------------- ROUGE (như evaluate.py)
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


# ---------------------------------------------------------------- môi trường và run_info
def env_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu_count_visible"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        info["torch"] = f"không đọc được: {e}"
    try:
        from importlib.metadata import version
    except ImportError:
        version = None
    for pkg in ("transformers", "sentencepiece", "numpy"):
        try:
            info[pkg] = version(pkg) if version else None
        except Exception:  # noqa: BLE001
            info[pkg] = None
    return info


def save_run_info(out_dir, beam, split, peak_gpu_mem_mb):
    """Gọi ngay sau khi chạy xong một beam. Lưu môi trường và VRAM đỉnh."""
    info = {"beam": beam, "split": split, "peak_gpu_mem_mb": round(float(peak_gpu_mem_mb), 1),
            "env": env_info()}
    path = Path(out_dir) / SPLITS[split]["info"].format(k=beam)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def check_run_info(name, info):
    if info is None:
        print(f"CẢNH BÁO: {name} chưa có run_info (thiếu VRAM đỉnh và môi trường)")
        return
    env = info.get("env", {})
    if "T4" not in str(env.get("gpu", "")):
        print(f"CẢNH BÁO: {name} chạy trên GPU '{env.get('gpu')}', cần Tesla T4")
    if env.get("gpu_count_visible") not in (1, None):
        print(f"CẢNH BÁO: {name} thấy {env['gpu_count_visible']} GPU, cần chỉ dùng 1 (cuda:0)")
    expected = dict(EXPECTED_ENV)
    if not name.startswith("seq2seq_gru"):
        expected.update(EXPECTED_ENV_HF)
    for key, val in expected.items():
        if env.get(key) != val:
            print(f"CẢNH BÁO: {name} có {key} = {env.get(key)}, nhóm chốt {val}")


# ---------------------------------------------------------------- đọc và chấm
def load_predictions(path):
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            x = json.loads(line)
            for k in ("id", "reference", "prediction"):
                if k not in x:
                    sys.exit(f"{path} dòng {ln}: thiếu trường '{k}'")
            if x["id"] in seen:
                sys.exit(f"{path}: trùng id {x['id']}")
            seen.add(x["id"])
            x["prediction"] = x["prediction"] or ""
            rows.append(x)
    if not rows:
        sys.exit(f"{path}: file rỗng")
    return rows


def score_rows(rows):
    per = {}
    for x in rows:
        p, r = tokens(x["prediction"]), tokens(x["reference"])
        per[x["id"]] = {"rouge1": rouge_n(p, r, 1), "rouge2": rouge_n(p, r, 2),
                        "rougeL": rouge_l(p, r), "ref": r}
    return per


def summarize(rows, per, path=""):
    m = {"n_samples": len(rows)}
    for key in ("rouge1", "rouge2", "rougeL"):
        m[key] = round(100 * float(np.mean([per[x["id"]][key] for x in rows])), 4)

    times = [x.get("inference_time_ms") for x in rows]
    if all(t is not None for t in times):
        m["avg_inference_time_ms"] = round(float(np.mean(times)), 3)
        m["median_inference_time_ms"] = round(float(np.median(times)), 3)
        m["p95_inference_time_ms"] = round(float(np.percentile(times, 95)), 3)
    else:
        print(f"CẢNH BÁO: {path} thiếu inference_time_ms")
        m["avg_inference_time_ms"] = m["median_inference_time_ms"] = m["p95_inference_time_ms"] = None

    m["avg_generated_words"] = round(float(np.mean([len(x["prediction"].split()) for x in rows])), 3)

    gen = [x.get("generated_tokens") for x in rows]
    if all(g is not None for g in gen):
        m["avg_generated_tokens"] = round(float(np.mean(gen)), 3)
    else:
        print(f"CẢNH BÁO: {path} thiếu generated_tokens")
        m["avg_generated_tokens"] = None
    hit = [x.get("hit_max_len") for x in rows]
    if all(h is not None for h in hit):
        m["pct_hit_max_len"] = round(100 * float(np.mean([bool(h) for h in hit])), 3)
    else:
        print(f"CẢNH BÁO: {path} thiếu hit_max_len")
        m["pct_hit_max_len"] = None

    m["pct_empty"] = round(100 * float(np.mean([not x["prediction"].strip() for x in rows])), 3)
    m["n_underscore"] = sum("_" in x["prediction"] for x in rows)
    m["n_special_token"] = sum(bool(BAD_OUTPUT.search(x["prediction"])) for x in rows)
    if m["n_underscore"] or m["n_special_token"]:
        print(f"CẢNH BÁO: {path} còn dấu '_' ở {m['n_underscore']} mẫu, "
              f"token đặc biệt ở {m['n_special_token']} mẫu")
    return m


def bootstrap(d, n_iter=N_BOOT, seed=SEED):
    """d: chênh lệch ROUGE-L từng mẫu (thang 100). Trả về (trung bình, cận thấp, cận cao)."""
    rng = np.random.default_rng(seed)
    means = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_iter)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(low), float(high)


def choose_beam(rl_by_beam, delta):
    """Bắt đầu từ greedy; chỉ nhảy lên beam lớn hơn khi hơn beam đang chọn >= delta."""
    ks = sorted(rl_by_beam)
    chosen = ks[0]
    for k in ks[1:]:
        if round(rl_by_beam[k] - rl_by_beam[chosen], 6) >= delta:
            chosen = k
    return chosen


def same_data(a_name, a_rows, a_per, b_name, b_rows, b_per):
    if a_per.keys() != b_per.keys():
        sys.exit(f"{b_name}: danh sách ID khác {a_name}")
    if any(a_per[i]["ref"] != b_per[i]["ref"] for i in a_per):
        sys.exit(f"{b_name}: tiêu đề gốc khác {a_name} ở cùng một ID")
    if [x["id"] for x in a_rows] != [x["id"] for x in b_rows]:
        print(f"CẢNH BÁO: {b_name} có thứ tự ID khác {a_name}")


# ---------------------------------------------------------------- xử lý một model
def process_model(dir_, a):
    d = Path(dir_)
    name = d.name
    sp = SPLITS[a.split]
    if a.split == "val":
        beams = a.beams
    else:
        selp = d / "beam_selection_val.json"
        if not selp.exists():
            sys.exit(f"{name}: chưa có beam_selection_val.json, hãy chấm validation trước")
        beams = [json.loads(selp.read_text(encoding="utf-8"))["chosen_beam"]]

    data = {}
    for k in beams:
        path = d / sp["pred"].format(k=k)
        if not path.exists():
            if a.split == "test":
                sys.exit(f"thiếu {path}")
            print(f"CẢNH BÁO: thiếu {path}")
            continue
        rows = load_predictions(path)
        if len(rows) != a.n:
            sys.exit(f"{path}: có {len(rows)} mẫu, cần đúng {a.n} (đánh giá thiếu dữ liệu)")
        ip = d / sp["info"].format(k=k)
        info = json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else None
        check_run_info(f"{name} beam{k}", info)
        data[k] = (rows, score_rows(rows), path, info)

    if a.split == "val":
        if 1 not in data:
            sys.exit(f"{name}: thiếu greedy ({d / sp['pred'].format(k=1)})")
        base_rows, base_per = data[1][0], data[1][1]
        for k, (rows, per, _, _) in data.items():
            if k != 1:
                same_data(f"{name} beam1", base_rows, base_per, f"{name} beam{k}", rows, per)
    else:
        k0 = beams[0]
        base_rows, base_per = data[k0][0], data[k0][1]

    ids = sorted(base_per, key=str)
    results = {}
    for k in sorted(data):
        rows, per, path, info = data[k]
        m = summarize(rows, per, str(path))
        m.update({"model": name, "beam": k, "split": sp["label"],
                  "peak_gpu_mem_mb": info.get("peak_gpu_mem_mb") if info else None,
                  "env": info.get("env") if info else None})
        if a.split == "val" and k != 1:
            diff = 100 * np.array([per[i]["rougeL"] - base_per[i]["rougeL"] for i in ids])
            mean, low, high = bootstrap(diff, a.boot, a.seed)
            m["delta_rougeL_vs_greedy"] = {"mean": round(mean, 4), "ci95_low": round(low, 4),
                                           "ci95_high": round(high, 4), "n_boot": a.boot, "seed": a.seed}
            t, t1 = m["avg_inference_time_ms"], results[1]["avg_inference_time_ms"]
            m["time_ratio_vs_greedy"] = round(t / t1, 3) if t and t1 else None
        results[k] = m
        (d / sp["metrics"].format(k=k)).write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    sel = None
    if a.split == "val":
        rl = {k: results[k]["rougeL"] for k in results}
        sel = {"model": name, "delta": a.delta, "rougeL_by_beam": rl, "chosen_beam": choose_beam(rl, a.delta)}
        (d / "beam_selection_val.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    return results, sel, (base_rows, base_per), data[min(data)][3]


# ---------------------------------------------------------------- bảng
def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def make_table(all_results, split):
    if split == "val":
        head = ("| Model | Beam | R-1 | R-2 | R-L | Δ R-L so với greedy [CI 95%] | TB (ms) | P95 (ms) "
                "| × thời gian | Số từ TB | % chạm 64 | % rỗng | VRAM đỉnh (MB) |")
        n_cols = 13
    else:
        head = "| Model | Beam | R-1 | R-2 | R-L | TB (ms) | P95 (ms) | Số từ TB | % chạm 64 | % rỗng | VRAM đỉnh (MB) |"
        n_cols = 11
    lines = [head, "|" + "---|" * n_cols]
    for results in all_results:
        for k in sorted(results):
            m = results[k]
            common_tail = (f"{fmt(m['pct_hit_max_len'])} | {fmt(m['pct_empty'])} | "
                           f"{fmt(m['peak_gpu_mem_mb'], 0)} |")
            if split == "val":
                if k == 1:
                    delta, ratio = "0", "1.00"
                else:
                    dl = m["delta_rougeL_vs_greedy"]
                    delta = f"{dl['mean']:+.2f} [{dl['ci95_low']:+.2f}; {dl['ci95_high']:+.2f}]"
                    ratio = fmt(m.get("time_ratio_vs_greedy"))
                lines.append(
                    f"| {m['model'] if k == 1 else ''} | {k} | {m['rouge1']:.2f} | {m['rouge2']:.2f} | "
                    f"{m['rougeL']:.2f} | {delta} | {fmt(m['avg_inference_time_ms'], 1)} | "
                    f"{fmt(m['p95_inference_time_ms'], 1)} | {ratio} | {m['avg_generated_words']:.1f} | {common_tail}")
            else:
                lines.append(
                    f"| {m['model']} | {k} | {m['rouge1']:.2f} | {m['rouge2']:.2f} | {m['rougeL']:.2f} | "
                    f"{fmt(m['avg_inference_time_ms'], 1)} | {fmt(m['p95_inference_time_ms'], 1)} | "
                    f"{m['avg_generated_words']:.1f} | {common_tail}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Chấm thí nghiệm decoding")
    ap.add_argument("dirs", nargs="*", help="thư mục outputs/<model>, ví dụ outputs/mt5")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--beams", type=int, nargs="+", default=list(BEAMS))
    ap.add_argument("--n", type=int, default=EXPECTED_N, help="số mẫu bắt buộc của split")
    ap.add_argument("--delta", type=float, default=DELTA)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=None)
    ap.add_argument("--env", action="store_true")
    a = ap.parse_args()

    if a.env:
        print(json.dumps(env_info(), indent=2, ensure_ascii=False))
        return
    if not a.dirs:
        sys.exit(__doc__)

    all_results, sels, firsts, infos = [], [], [], []
    for d in a.dirs:
        results, sel, first, info = process_model(d, a)
        all_results.append(results)
        sels.append(sel)
        firsts.append((Path(d).name, first))
        infos.append((Path(d).name, info))

    if len(firsts) > 1:
        n0, (r0, p0) = firsts[0]
        for n, (r, p) in firsts[1:]:
            same_data(n0, r0, p0, n, r, p)
        print(f"\nĐã kiểm tra: {len(firsts)} model cùng {len(p0)} ID và cùng tiêu đề gốc")
        gpus = {str(i["env"].get("gpu")) for _, i in infos if i}
        if len(gpus) > 1:
            print(f"CẢNH BÁO: GPU khác nhau {sorted(gpus)}; thời gian giữa các model không so sánh trực tiếp được")

    label = SPLITS[a.split]["label"]
    lines = [f"## Decoding, {label} (n = {a.n})" + (f", δ = {a.delta}" if a.split == "val" else "") + "\n",
             make_table(all_results, a.split)]
    if a.split == "val":
        lines.append("\n### Beam được chọn\n")
        for s in sels:
            rl = ", ".join(f"beam {k}: {v:.2f}" for k, v in sorted(s["rougeL_by_beam"].items()))
            lines.append(f"- {s['model']}: **beam {s['chosen_beam']}** (ROUGE-L {rl})")
    text = "\n".join(lines)
    out = a.out or f"decoding_summary_{a.split}.md"
    Path(out).write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\nĐã ghi {out}")


if __name__ == "__main__":
    main()
