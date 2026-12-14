
from pathlib import Path
from contextlib import nullcontext

import torch
from transformers import MT5ForConditionalGeneration, T5Tokenizer


def load(model_dir, device="cuda"):

    model_dir = Path(model_dir)

    tokenizer = T5Tokenizer.from_pretrained(
        model_dir,
        legacy=True,
        local_files_only=True
    )

    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"

    model = MT5ForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,
        local_files_only=True
    ).to(device).eval()

    return model, tokenizer


@torch.inference_mode()
def generate_ids(model, tokenizer, texts, num_beams=1):

    assert num_beams in (1, 3, 5)

    inputs = tokenizer(
        texts,
        max_length=1024,
        truncation=True,
        padding=True,
        return_tensors="pt",
        add_special_tokens=True
    )

    inputs = {
        k: v.to(model.device)
        for k, v in inputs.items()
    }

    context = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if model.device.type == "cuda"
        else nullcontext()
    )

    with context:
        ids = model.generate(
            **inputs,
            num_beams=num_beams,
            max_new_tokens=64,
            do_sample=False,
            length_penalty=1.0
        )

    return ids.cpu()


def predict(model, tokenizer, texts, num_beams=1):

    ids = generate_ids(
        model, tokenizer, texts, num_beams
    )

    return tokenizer.batch_decode(
        ids,
        skip_special_tokens=True
    )
