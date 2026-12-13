"""TV3 - Fine-tune VietAI/vit5-base cho bài toán sinh tiêu đề.

Chạy (từ thư mục gốc repo):
    pip install "transformers<5" datasets sentencepiece accelerate matplotlib torch pyyaml

    # 1 GPU hoặc DataParallel (chậm hơn):
    python models/vit5/train.py

    # 2 GPU (Kaggle T4 x2) - NÊN dùng, nhanh hơn DataParallel:
    torchrun --nproc_per_node=2 models/vit5/train.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.evaluate import HF_DATASET, rouge_scores  # noqa: E402  (ROUGE + dataset dùng chung)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/vit5/config.yaml"
CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
CFG["dataset"] = HF_DATASET


# ---------- Tiện ích ----------
def pick_precision(setting):
    """Chọn (bf16, fp16). Không dùng torch.cuda.is_bf16_supported() vì nó tính cả bf16 GIẢ LẬP
    (T4 trả về True nhưng chạy rất chậm). Kiểm tra compute capability thật."""
    if not torch.cuda.is_available():
        return False, False
    major = torch.cuda.get_device_capability(0)[0]
    if setting == "auto":
        setting = "bf16" if major >= 8 else ("fp16" if major == 7 else "fp32")
    if setting == "bf16" and major < 8:
        print("[cảnh báo] GPU không có bf16 gốc -> chuyển sang fp32")
        setting = "fp32"
    return setting == "bf16", setting == "fp16"


def world_size():
    """Số tiến trình/GPU thực sự chia batch: torchrun -> WORLD_SIZE, ngược lại (DataParallel) -> số GPU."""
    ws = int(os.environ.get("WORLD_SIZE", 0))
    return ws if ws > 0 else max(1, torch.cuda.device_count())


class StopOnNaN(TrainerCallback):
    """Dừng sớm nếu loss thành NaN/inf (hay gặp với T5 + fp16) để khỏi tốn giờ GPU vô ích."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        loss = (logs or {}).get("loss")
        if loss is not None and not np.isfinite(loss):
            print(f"[LỖI] loss = {loss} tại step {state.global_step}. "
                  "Đặt precision: fp32 trong config.yaml rồi chạy lại.")
            control.should_training_stop = True


# ---------- Training ----------
def plot_curves(history, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    train = [(h["epoch"], h["loss"]) for h in history if "loss" in h]
    val = [(h["epoch"], h["eval_loss"]) for h in history if "eval_loss" in h]
    rouge = [(h["epoch"], h["eval_rougeL"]) for h in history if "eval_rougeL" in h]

    plt.figure()
    if train:
        plt.plot(*zip(*train), label="train loss")
    if val:
        plt.plot(*zip(*val), marker="o", label="validation loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("ViT5-base loss")
    plt.savefig(fig_dir / "loss_curve.png", dpi=150, bbox_inches="tight"); plt.close()

    plt.figure()
    if rouge:
        plt.plot(*zip(*rouge), marker="o", label="validation ROUGE-L")
    plt.xlabel("epoch"); plt.ylabel("ROUGE-L"); plt.legend(); plt.title("ViT5-base ROUGE-L")
    plt.savefig(fig_dir / "rouge_curve.png", dpi=150, bbox_inches="tight"); plt.close()


def split_history(history):
    """Tách log_history: (log trong lúc train, dòng tổng kết train). Các dòng sau dòng tổng kết là eval cuối (beam)."""
    end = next((i for i, h in enumerate(history) if "train_runtime" in h), len(history))
    return history[:end], (history[end] if end < len(history) else {})


def write_training_log(path, model, trainer, args, val, train_time, info):
    """Tự sinh nhật ký huấn luyện (Markdown): kiến trúc, dữ liệu, cấu hình, môi trường, từng epoch, kết quả."""
    import datetime
    import platform

    import datasets
    import transformers

    mc = model.config
    steps, summary = split_history(trainer.state.log_history)
    evals = [h for h in steps if "eval_loss" in h]
    name = lambda x: getattr(x, "value", x)   # enum -> chuỗi
    vn = lambda n: f"{n:,}".replace(",", ".")  # 24000 -> 24.000
    num = lambda x, d: "—" if x is None else f"{x:.{d}f}"   # số thập phân, tránh nhầm với dấu chấm ngăn nghìn

    def train_loss_at(epoch):  # train loss được log gần nhất tính đến hết epoch đó
        losses = [h["loss"] for h in steps if "loss" in h and h["epoch"] <= epoch + 1e-6]
        return losses[-1] if losses else float("nan")

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    peak = f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB (GPU của rank 0)" if gpus else "—"
    hms = lambda s: f"{int(s // 3600)} giờ {int(s % 3600 // 60)} phút {int(s % 60)} giây"
    early = trainer.state.epoch < args.num_train_epochs - 1e-6
    prec = "bf16" if info["bf16"] else ("fp16" if info["fp16"] else "fp32")

    L = [f"# Nhật ký huấn luyện — {CFG['model_name']}", "",
         f"- Thời điểm ghi: {datetime.datetime.now():%Y-%m-%d %H:%M}",
         f"- Thư mục kết quả: `{CFG['output_dir']}` (biểu đồ trong `figures/`)", ""]

    L += ["## 1. Kiến trúc", "", "| Thành phần | Giá trị |", "| --- | --- |",
          f"| Loại | {mc.model_type}, encoder–decoder |",
          f"| Số tầng encoder / decoder | {mc.num_layers} / {mc.num_decoder_layers} |",
          f"| d_model / d_ff | {mc.d_model} / {mc.d_ff} |",
          f"| Số head / d_kv | {mc.num_heads} / {mc.d_kv} |",
          f"| FFN | {mc.feed_forward_proj} |",
          f"| Relative position | {mc.relative_attention_num_buckets} bucket, khoảng cách tối đa {mc.relative_attention_max_distance} |",
          f"| Vocab | {vn(mc.vocab_size)} |",
          f"| Dropout | {mc.dropout_rate} |",
          f"| Tied embedding | {mc.tie_word_embeddings} |",
          f"| Số tham số | {vn(info['n_params'])} |",
          f"| Chiến lược fine-tuning | {info['strategy']} |",
          f"| Tham số train được | {vn(info['n_trainable'])} ({100 * info['n_trainable'] / info['n_params']:.1f}%) |", ""]

    L += ["## 2. Dữ liệu", "", "| Mục | Giá trị |", "| --- | --- |",
          f"| Dataset | `{CFG['dataset']}` |",
          f"| Train | {vn(info['n_train'])} mẫu |",
          f"| Validation (eval cuối) | {vn(info['n_val'])} mẫu |",
          f"| Validation (eval mỗi epoch) | {vn(info['n_val_epoch'])} mẫu, greedy |",
          f"| Input / nhãn tối đa | {CFG['max_input_tokens']} / {CFG['max_output_tokens']} token |", ""]

    L += ["## 3. Cấu hình", "", "| Tham số | Giá trị |", "| --- | --- |"]
    L += [f"| {k} | {v} |" for k, v in CFG.items()]
    L += [f"| (thực tế) precision | {prec} |",
          f"| (thực tế) số GPU | {info['world_size']} |",
          f"| (thực tế) gradient accumulation | {info['grad_accum']} |",
          f"| (thực tế) batch hiệu dụng | {info['eff']} |",
          f"| (thực tế) optimizer | {name(args.optim)} |",
          f"| (thực tế) LR scheduler | {name(args.lr_scheduler_type)} |",
          f"| (thực tế) tổng số bước | {trainer.state.global_step} |", ""]

    L += ["## 4. Môi trường và chi phí", "", "| Mục | Giá trị |", "| --- | --- |",
          f"| GPU | {', '.join(gpus) if gpus else 'không có (CPU)'} |",
          f"| Thư viện | torch {torch.__version__}, transformers {transformers.__version__}, "
          f"datasets {datasets.__version__}, Python {platform.python_version()} |",
          f"| Thời gian train | {hms(train_time)} |",
          f"| Tốc độ | {num(summary.get('train_samples_per_second'), 1)} mẫu/s, "
          f"{num(summary.get('train_steps_per_second'), 2)} bước/s (đã gồm thời gian eval từng epoch) |",
          f"| Bộ nhớ GPU đỉnh | {peak} |",
          f"| Eval cuối (toàn validation, beam {val['num_beams']}) | {val.get('eval_runtime', 0):.0f} giây |", ""]

    L += ["## 5. Quá trình huấn luyện", "",
          f"Eval mỗi epoch: {vn(info['n_val_epoch'])} mẫu validation, greedy. "
          f"Loss có label smoothing {CFG.get('label_smoothing', 0)} nên chỉ nên nhìn xu hướng.", "",
          "| Epoch | Train loss | Eval loss | ROUGE-1 | ROUGE-2 | ROUGE-L | Độ dài sinh (token) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for h in evals:
        L.append(f"| {h['epoch']:g} | {train_loss_at(h['epoch']):.3f} | {h['eval_loss']:.3f} | {h['eval_rouge1']:.2f} | "
                 f"{h['eval_rouge2']:.2f} | {h['eval_rougeL']:.2f} | {h['eval_gen_len']:.2f} |")
    L.append("")
    if evals:
        best_r = max(evals, key=lambda h: h["eval_rougeL"])
        best_l = min(evals, key=lambda h: h["eval_loss"])
        L.append(f"- Epoch có ROUGE-L cao nhất: {best_r['epoch']:g} ({best_r['eval_rougeL']:.2f}); "
                 f"epoch có eval loss thấp nhất: {best_l['epoch']:g} ({best_l['eval_loss']:.3f})")
        if len(evals) > 1:
            L.append(f"- ROUGE-L epoch cuối so với epoch trước: {evals[-1]['eval_rougeL'] - evals[-2]['eval_rougeL']:+.2f}")
    L += [f"- {'Dừng sớm (early stopping)' if early else 'Chạy đủ số epoch'}: "
          f"{trainer.state.epoch:g}/{args.num_train_epochs:g} epoch",
          f"- Checkpoint tốt nhất: `{trainer.state.best_model_checkpoint}`", ""]

    L += ["## 6. Kết quả validation đầy đủ", "", f"Beam {val['num_beams']}, {vn(info['n_val'])} mẫu.", "",
          "| ROUGE-1 | ROUGE-2 | ROUGE-L | Eval loss | Độ dài sinh (token) |", "| --- | --- | --- | --- | --- |",
          f"| {val['eval_rouge1']:.2f} | {val['eval_rouge2']:.2f} | {val['eval_rougeL']:.2f} | "
          f"{val['eval_loss']:.3f} | {val['eval_gen_len']:.2f} |", "",
          "Số này khác bảng từng epoch cả về tập mẫu lẫn cách decode nên không so trực tiếp được. "
          "Độ dài tính theo token và có thể khác với decode của `inference.py`; "
          "muốn so greedy với beam hãy dùng E4 (`experiments/decoding/decoding.py`).", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def main(train_size=None):
    set_seed(CFG["seed"])
    out = Path(CFG["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(CFG["model_name"])
    base_model = model   # T5 gốc (không bọc LoRA): dùng cho collator và log
    strategy = CFG.setdefault("strategy", "full")   # full | freeze_encoder | lora
    if strategy == "freeze_encoder":
        # Đóng băng toàn bộ encoder. Embedding dùng chung (tied) nên embedding và lm_head cũng bị đóng băng theo.
        for p in model.encoder.parameters():
            p.requires_grad = False
    elif strategy == "lora":
        from peft import LoraConfig, TaskType, get_peft_model   # pip install peft
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"],
            lora_dropout=CFG["lora_dropout"], target_modules=["q", "v"]))
    elif strategy != "full":
        raise SystemExit(f"strategy không hợp lệ: {strategy} (full | freeze_encoder | lora)")
    n_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)   # tham số của T5 gốc
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"strategy={strategy} | tham số: {n_params:,} | train được: {n_trainable:,} ({100 * n_trainable / n_params:.1f}%)")

    data = load_dataset(CFG["dataset"])
    data = DatasetDict(train=data["train"], validation=data["validation"])  # không đụng tới test set khi train

    def preprocess(batch):
        enc = tokenizer(batch["text"], max_length=CFG["max_input_tokens"], truncation=True)
        enc["labels"] = tokenizer(text_target=batch["summary"],
                                  max_length=CFG["max_output_tokens"], truncation=True)["input_ids"]
        return enc

    if train_size:  # E5 Learning Curve: cùng seed -> tập nhỏ luôn là tập con của tập lớn
        data["train"] = data["train"].shuffle(seed=CFG["seed"]).select(range(train_size))

    data = data.map(preprocess, batched=True, remove_columns=data["train"].column_names)

    # Eval mỗi epoch trên một tập con cố định cho nhanh; cuối cùng vẫn đánh giá toàn bộ validation.
    full_val = data["validation"]
    n_sub = CFG.get("eval_subset", 0)
    epoch_val = full_val.select(range(min(n_sub, len(full_val)))) if n_sub else full_val

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        dec_p = tokenizer.batch_decode(preds, skip_special_tokens=True)
        dec_l = tokenizer.batch_decode(labels, skip_special_tokens=True)
        res = rouge_scores(dec_p, dec_l)
        res["gen_len"] = float(np.mean([np.count_nonzero(p != tokenizer.pad_token_id) for p in preds]))
        return res

    use_bf16, use_fp16 = pick_precision(CFG.get("precision", "auto"))
    ws = world_size()
    grad_accum = max(1, CFG["effective_batch"] // (CFG["batch_size"] * ws))
    eff = CFG["batch_size"] * ws * grad_accum
    print(f"precision: bf16={use_bf16} fp16={use_fp16} | world_size={ws} | "
          f"grad_accum={grad_accum} | batch hiệu dụng={eff}")

    args = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"),
        learning_rate=CFG["learning_rate"],
        per_device_train_batch_size=CFG["batch_size"],
        per_device_eval_batch_size=CFG["batch_size"] * 4,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=CFG["epochs"],
        weight_decay=CFG["weight_decay"],
        warmup_ratio=CFG.get("warmup_ratio", 0.0),
        label_smoothing_factor=CFG.get("label_smoothing", 0.0),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=CFG["max_output_tokens"],
        generation_num_beams=1,      # greedy khi eval từng epoch cho nhanh
        logging_strategy="steps",
        logging_steps=50,
        bf16=use_bf16,
        fp16=use_fp16,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        group_by_length=True,        # gom mẫu cùng độ dài -> giảm padding
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
        seed=CFG["seed"],
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=data["train"],
        eval_dataset=epoch_val,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=base_model, label_pad_token_id=-100,
                                             pad_to_multiple_of=8),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=CFG["patience"]), StopOnNaN()],
    )

    start = time.time()
    trainer.train()
    train_time = time.time() - start

    # Validation metrics đầy đủ với beam search (mọi tiến trình đều phải gọi evaluate khi chạy DDP)
    val = trainer.evaluate(eval_dataset=full_val, max_length=CFG["max_output_tokens"],
                           num_beams=CFG["eval_num_beams"])
    val["num_beams"] = CFG["eval_num_beams"]

    if trainer.is_world_process_zero():  # chỉ rank 0 ghi file
        if strategy == "lora":  # gộp LoRA vào trọng số gốc: best_model là T5 thường, inference.py nạp được như cũ
            trainer.model.merge_and_unload().save_pretrained(str(out / "best_model"))
        else:
            trainer.save_model(str(out / "best_model"))  # best model đã được load lại sau khi train xong
        tokenizer.save_pretrained(str(out / "best_model"))
        with open(out / "validation_metrics.json", "w") as f:
            json.dump(val, f, indent=2)

        history = trainer.state.log_history
        with open(out / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        plot_curves(split_history(history)[0], out / "figures")  # bỏ eval cuối (beam) để không vẽ thêm điểm trùng epoch cuối

        cfg = dict(CFG)
        cfg.update(train_time_seconds=round(train_time, 1),
                   num_parameters=n_params,
                   trainable_parameters=n_trainable,
                   train_samples=len(data["train"]),
                   effective_batch_used=eff,
                   best_checkpoint=trainer.state.best_model_checkpoint)
        with open(out / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)
        try:  # ghi log cuối cùng: có lỗi cũng không làm mất các file kết quả đã lưu ở trên
            write_training_log(out / "training_log.md", base_model, trainer, args, val, train_time,
                               dict(n_params=n_params, n_trainable=n_trainable, strategy=strategy, world_size=ws, grad_accum=grad_accum, eff=eff, bf16=use_bf16, fp16=use_fp16,
                                    n_train=len(data["train"]), n_val=len(full_val), n_val_epoch=len(epoch_val)))
        except Exception as e:
            print("[cảnh báo] không ghi được training_log.md:", repr(e))
        print("Xong. Kết quả ở", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_size", type=int, default=None)   # chỉ dùng cho E5 Learning Curve
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--max_input_tokens", type=int, default=None)  # thử nhanh 256 vs 512
    ap.add_argument("--strategy", choices=["full", "freeze_encoder", "lora"], default=None)
    a = ap.parse_args()
    if a.output_dir:
        CFG["output_dir"] = a.output_dir
    if a.max_input_tokens:
        CFG["max_input_tokens"] = a.max_input_tokens
    if a.strategy:
        CFG["strategy"] = a.strategy
    main(a.train_size)
