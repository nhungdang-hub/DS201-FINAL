"""experiments/vit5/run_cad_vit5.py: pilot CAD cho ViT5 (input IS0, beam 3).
Cần cùng thư mục: methods/ (TV2), compare.py, metrics.py, pilot_ids.json, predictions_val_beam3.jsonl

    python run_cad_vit5.py --model_dir <vit5_1024/best_model>
    python run_cad_vit5.py --model_dir ... --preflight_only

Alpha=0 chạy trước: phải khớp baseline đã lưu (và model.generate ở mức token ID), lệch thì dừng.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from compare import DATASET, REVISION, compare
from methods.contrastive_decoding import CADConfig, decode
from methods.contrastive_decoding.mt5_adapter import T5CADAdapter
from metrics import load_predictions, score_rows

MAX_INPUT, BEAM, MAX_NEW = 1024, 3, 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--baseline", default="predictions_val_beam3.jsonl")
    ap.add_argument("--ids", default="pilot_ids.json")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--out_dir", default="outputs/cad_vit5")
    ap.add_argument("--preflight_only", action="store_true")
    a = ap.parse_args()

    ds = load_dataset(DATASET, split="validation", revision=REVISION)
    data = {r["id"]: r for r in ds}
    ids = json.loads(Path(a.ids).read_text())
    with open(a.baseline, encoding="utf-8") as f:
        saved = {r["id"]: r["prediction"].strip() for r in map(json.loads, f)}

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_dir, torch_dtype=torch.float32).to(device).eval()
    adapter = T5CADAdapter(model, tok, max_input_tokens=MAX_INPUT, task_prefix="")
    cut = {i for i in ids if len(tok(data[i]["text"])["input_ids"]) > MAX_INPUT}

    def cad(i, alpha, beam=BEAM):
        return decode(adapter, data[i]["text"], CADConfig(alpha=alpha, beam_size=beam, max_new_tokens=MAX_NEW))

    # So token ID với model.generate: 5 bài bị cắt + 5 bài không bị cắt, beam 1 và 3
    check = [i for i in ids if i in cut][:5] + [i for i in ids if i not in cut][:5]
    for beam in (1, BEAM):
        for i in check:
            with torch.inference_mode():
                ref = model.generate(**adapter.encode_input(data[i]["text"]), num_beams=beam,
                                     max_new_tokens=MAX_NEW, length_penalty=1.0, do_sample=False,
                                     early_stopping=beam > 1, forced_eos_token_id=None)[0].tolist()
            if list(cad(i, 0.0, beam).token_ids) != ref:
                raise SystemExit(f"Alpha=0 lệch model.generate ở ID {i}, beam {beam}. Dừng.")
    print(f"Token ID khớp model.generate trên {len(check)} bài (beam 1 và {BEAM})")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(alpha):
        path = out_dir / f"predictions_cad_{alpha:g}.jsonl"
        for i in ids[:5]:
            cad(i, alpha)   # warm-up
        times = []
        with open(path, "w", encoding="utf-8") as f:
            for n, i in enumerate(ids, 1):
                start = time.perf_counter()
                res = cad(i, alpha)
                pred = tok.decode(list(res.token_ids[1:]), skip_special_tokens=True).strip()
                times.append((time.perf_counter() - start) * 1000)
                f.write(json.dumps({"id": i, "reference": data[i]["summary"], "prediction": pred,
                                    "method": f"CAD alpha={alpha:g}", "split": "validation",
                                    "inference_time_ms": round(times[-1], 2), "stop_reason": res.stop_reason,
                                    "truncated": i in cut}, ensure_ascii=False) + "\n")
                if n % 50 == 0:
                    print(f"alpha={alpha:g}: {n}/{len(ids)}")
        return path, sum(times) / len(times)

    path, ms0 = run(0.0)
    with open(path, encoding="utf-8") as f:
        diff = [r["id"] for r in map(json.loads, f) if r["prediction"] != saved[r["id"]]]
    if diff:
        raise SystemExit(f"CAD0 lệch baseline ở {len(diff)}/{len(ids)} bài, ví dụ {diff[:3]}. Dừng.")
    print(f"CAD0 khớp baseline trên {len(ids)} bài. {ms0:.0f} ms/mẫu")
    if a.preflight_only:
        return

    base = score_rows(load_predictions(path))
    results = {}
    for alpha in a.alphas:
        path, ms = run(alpha)
        res = compare(base, score_rows(load_predictions(path)), ids, cut)
        results[f"{alpha:g}"] = {"ms_per_sample": ms, "groups": res}
        for group, r in res.items():
            mean, low, high = r["delta"]
            print(f"alpha={alpha:g} | {group} (n={r['n']}): R-L {r['rougeL'][1]:.2f}, Δ {mean:+.2f} [{low:+.2f}; {high:+.2f}]")
    info = {"model_dir": a.model_dir, "dataset_revision": REVISION, "beam": BEAM, "max_input": MAX_INPUT,
            "max_new_tokens": MAX_NEW, "input": "IS0", "decoder_cache": False, "n": len(ids),
            "cad0_ms_per_sample": ms0, "torch": torch.__version__,
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None}
    (out_dir / "summary.json").write_text(
        json.dumps({"run_info": info, "results": results}, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8")


if __name__ == "__main__":
    main()
