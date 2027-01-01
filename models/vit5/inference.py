"""TV3 - Inference ViT5-base.

Dùng trong demo:
    from models.vit5.inference import generate_headline

Chạy sinh predictions (E4 - Decoding Study). CHỌN cấu hình decoding trên validation, test chỉ để báo cáo kết quả cuối:
    python models/vit5/inference.py --split validation --num_beams 3   # -> predictions_val_beam3.jsonl, validation_metrics_beam3.json
    python models/vit5/inference.py --split test --num_beams 3 --main  # -> predictions_beam3.jsonl, test_metrics_beam3.json
                                                                       #    --main (chỉ với test): ghi thêm predictions.jsonl / test_metrics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.vit5.evaluate import load_split, rouge_scores  # noqa: E402

MODEL_DIR = "outputs/vit5/best_model"
DEFAULT_MAX_INPUT_TOKENS = 512   # chỉ dùng khi không có config.json
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_tokenizer = None
_model = None
_max_input_tokens = None


def _load():
    global _tokenizer, _model, _max_input_tokens
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(DEVICE).eval()
        # Lấy max_input_tokens từ config.json lúc train để input lúc inference cắt giống lúc train
        cfg_path = Path(MODEL_DIR).parent / "config.json"
        if cfg_path.exists():
            _max_input_tokens = json.load(open(cfg_path))["max_input_tokens"]
        else:
            _max_input_tokens = DEFAULT_MAX_INPUT_TOKENS
            print(f"[cảnh báo] không thấy {cfg_path}, dùng max_input_tokens={_max_input_tokens}")
    return _tokenizer, _model, _max_input_tokens


@torch.no_grad()
def generate_headlines(texts, max_new_tokens=64, num_beams=3):
    tokenizer, model, max_input_tokens = _load()
    enc = tokenizer(texts, max_length=max_input_tokens, truncation=True,
                    padding=True, return_tensors="pt").to(DEVICE)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=num_beams,
                         early_stopping=num_beams > 1)
    return [s.strip() for s in tokenizer.batch_decode(out, skip_special_tokens=True)]


def generate_headline(text: str, max_new_tokens: int = 64, num_beams: int = 3) -> str:
    """Interface thống nhất cho demo Gradio."""
    return generate_headlines([text], max_new_tokens, num_beams)[0]


def main():
    global MODEL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="outputs/vit5_1024")   # thư mục của run: đọc best_model/config.json, ghi predictions
    ap.add_argument("--split", choices=["validation", "test"], default="test")
    ap.add_argument("--num_beams", type=int, default=3)   # 1 = greedy
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=1)  # giữ cố định giữa các lần chạy để so sánh thời gian
    ap.add_argument("--main", action="store_true")
    a = ap.parse_args()
    if a.main and a.split != "test":
        raise SystemExit("--main chỉ dùng với --split test")

    out = Path(a.output_dir)
    MODEL_DIR = str(out / "best_model")   # nạp model và config.json của đúng run này, không phải outputs/vit5
    samples = load_split(a.split)
    _load()
    generate_headline("khởi động", 8, 1)  # warm-up GPU

    records = []
    for i in range(0, len(samples), a.batch_size):
        batch = samples[i:i + a.batch_size]
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds = generate_headlines([s["text"] for s in batch], a.max_new_tokens, a.num_beams)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / len(batch)
        for s, p in zip(batch, preds):
            records.append({"id": s["id"], "reference": s["summary"], "prediction": p,
                            "source": s["source"], "inference_time_ms": round(ms, 2)})
        if (i // a.batch_size) % 100 == 0:
            print(f"{len(records)}/{len(samples)}")

    metrics = rouge_scores([r["prediction"] for r in records], [r["reference"] for r in records])
    metrics.update(
        split=a.split,
        num_beams=a.num_beams,
        max_new_tokens=a.max_new_tokens,
        max_input_tokens=_max_input_tokens,
        batch_size=a.batch_size,
        device=DEVICE,
        avg_generated_words=round(float(np.mean([len(r["prediction"].split()) for r in records])), 2),
        avg_inference_time_ms=round(float(np.mean([r["inference_time_ms"] for r in records])), 2),
        num_samples=len(records),
    )

    if a.split == "test":
        names = [(f"predictions_beam{a.num_beams}.jsonl", f"test_metrics_beam{a.num_beams}.json")]
    else:  # tên khác hẳn để không đè lên kết quả test hay validation_metrics.json lúc train
        names = [(f"predictions_val_beam{a.num_beams}.jsonl", f"validation_metrics_beam{a.num_beams}.json")]
    if a.main:
        names.append(("predictions.jsonl", "test_metrics.json"))
    for pred_name, met_name in names:
        with open(out / pred_name, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(metrics, open(out / met_name, "w"), indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
