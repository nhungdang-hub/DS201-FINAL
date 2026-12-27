"""Tokenizer/model alignment for the optional legal token mask."""

from dataclasses import dataclass
import re

import torch


SENTINEL = re.compile(r"<extra_id_\d+>")


@dataclass(frozen=True)
class LegalVocabulary:
    size: int
    eos_id: int
    pad_id: int | None
    unk_id: int | None
    sentinel_ids: tuple[int, ...]
    unsupported_ids: tuple[int, ...]

    @classmethod
    def from_tokenizer(cls, tokenizer, model_size: int, eos_id: int):
        """Use exact tokenizer IDs, including holes and separately added tokens."""
        if type(model_size) is not int or not 0 <= eos_id < model_size:
            raise ValueError("EOS must be in the model vocabulary")
        if callable(getattr(tokenizer, "get_vocab", None)):
            pieces = tokenizer.get_vocab().items()
        elif hasattr(tokenizer, "processor"):
            processor = tokenizer.processor
            pieces = ((processor.id_to_piece(i), i) for i in range(processor.get_piece_size()))
        else:
            raise TypeError("Supply a tokenizer with get_vocab or a SentencePiece processor")
        supported = set()
        sentinels = set()
        for piece, index in pieces:
            if 0 <= index < model_size:
                supported.add(index)
                if SENTINEL.fullmatch(piece.lstrip("▁")):
                    sentinels.add(index)
        if eos_id not in supported:
            raise ValueError("EOS is missing from the tokenizer vocabulary")
        pad_id = getattr(tokenizer, "pad_token_id", getattr(tokenizer, "pad_id", None))
        unk_id = getattr(tokenizer, "unk_token_id", getattr(tokenizer, "unk_id", None))
        return cls(model_size, eos_id, pad_id, unk_id, tuple(sorted(sentinels)),
                   tuple(i for i in range(model_size) if i not in supported))

    def mask(self, device: torch.device, *, suppress_unk: bool) -> torch.Tensor:
        ids = set(self.sentinel_ids) | set(self.unsupported_ids) | {self.pad_id}
        if suppress_unk:
            ids.add(self.unk_id)
        mask = torch.ones(self.size, dtype=torch.bool, device=device)
        mask[sorted(i for i in ids if i is not None and 0 <= i < self.size and i != self.eos_id)] = False
        return mask
