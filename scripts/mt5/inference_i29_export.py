from pathlib import Path
from functools import lru_cache
from contextlib import nullcontext
import torch
from transformers import MT5ForConditionalGeneration, T5Tokenizer

@lru_cache(maxsize=1)
def load(model_dir=str(Path(__file__).resolve().parent / "best_model"), device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = T5Tokenizer.from_pretrained(model_dir, legacy=True, local_files_only=True)
    tok.padding_side = tok.truncation_side = "right"
    model = MT5ForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    return model, tok

@torch.inference_mode()
def generate_ids(model, tok, text):
    inputs = {k:v.to(model.device) for k,v in tok([text], max_length=768, truncation=True, padding=True, return_tensors="pt", add_special_tokens=True).items()}
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if model.device.type == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()
    with ctx:
        ids = model.generate(**inputs, num_beams=4, max_new_tokens=64, do_sample=False, length_penalty=1.0)
    return ids.cpu()

def generate_headline(text, model_dir=str(Path(__file__).resolve().parent / "best_model"), device=None):
    model, tok = load(str(model_dir), device)
    return tok.batch_decode(generate_ids(model, tok, text), skip_special_tokens=True)[0]
