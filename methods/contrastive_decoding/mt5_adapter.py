"""Shared Hugging Face encoder-decoder adapter for mT5 and ViT5."""

from collections.abc import Callable

import torch
from torch import Tensor
from transformers.modeling_outputs import BaseModelOutput


class T5CADAdapter:
    def __init__(self, model, tokenizer, max_input_tokens: int = 768, task_prefix: str = ""):
        if not model.config.is_encoder_decoder or model.config.model_type not in {"t5", "mt5"}:
            raise ValueError("T5CADAdapter requires a Hugging Face T5 or mT5 model")
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer")
        if not isinstance(task_prefix, str):
            raise TypeError("task_prefix must be a string")
        if model.training:
            raise ValueError("Call model.eval() before CAD inference")
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.max_input_tokens = max_input_tokens
        self.task_prefix = task_prefix
        self.decoder_start_token_id = model.config.decoder_start_token_id
        self.eos_token_id = model.config.eos_token_id
        if type(self.decoder_start_token_id) is not int or type(self.eos_token_id) is not int:
            raise ValueError("A model decoder start ID and a single EOS ID are required")

    def encode_input(self, article: str | None) -> dict[str, Tensor]:
        content = self.task_prefix if article is None else self.task_prefix + article
        inputs = self.tokenizer(
            content, return_tensors="pt", truncation=True, max_length=self.max_input_tokens,
            add_special_tokens=True, return_attention_mask=True,
        )
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[0] != 1:
            raise ValueError("Expected one tokenized encoder input and aligned attention mask")
        if not bool(mask.any()) or not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("The encoder branch must have a valid, nonempty attention mask")
        return {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}

    def prepare(self, article: str | None) -> Callable[[Tensor], Tensor]:
        inputs = self.encode_input(article)
        hidden = self.model.get_encoder()(**inputs, return_dict=True).last_hidden_state
        mask = inputs["attention_mask"]

        def next_logits(prefixes: Tensor) -> Tensor:
            num_beams = prefixes.shape[0]
            outputs = self.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden.expand(num_beams, -1, -1)),
                attention_mask=mask.expand(num_beams, -1), decoder_input_ids=prefixes,
                use_cache=False, return_dict=True,
            )
            return outputs.logits[:, -1, :].clone()

        return next_logits
