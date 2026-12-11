from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .tokenizer import SentencePieceTokenizer


class JsonlHeadlineDataset(Dataset):
    """Indexed, lazy JSONL dataset suitable for large shared splits."""

    def __init__(self, path: str | Path, limit: int | None = None):
        self.path = Path(path)
        self.offsets: list[int] = []
        with self.path.open("rb") as handle:
            while limit is None or len(self.offsets) < limit:
                offset = handle.tell()
                line = handle.readline()
                if not line: break
                if line.strip(): self.offsets.append(offset)

    def __len__(self) -> int: return len(self.offsets)

    def __getitem__(self, index: int) -> dict[str, str]:
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index])
            row = json.loads(handle.readline())
        required = ("id", "text", "summary", "source")
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            raise ValueError(f"Invalid sample at index {index}")
        return {key: row[key] for key in required}


class Seq2SeqCollator:
    def __init__(self, tokenizer: SentencePieceTokenizer, max_source_length: int = 512,
                 max_target_length: int = 64):
        if max_source_length < 2 or max_target_length < 3:
            raise ValueError("Sequence limits are too small")
        self.tok = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    @staticmethod
    def _truncate(ids: list[int], limit: int, eos: int) -> list[int]:
        ids = ids[:limit]
        if ids[-1] != eos: ids[-1] = eos
        return ids

    def __call__(self, rows: list[dict[str, str]]) -> dict[str, Any]:
        source = [self._truncate(self.tok.encode(r["text"], add_eos=True),
                                 self.max_source_length, self.tok.eos_id) for r in rows]
        target = [self._truncate(self.tok.encode(r["summary"], add_bos=True, add_eos=True),
                                 self.max_target_length, self.tok.eos_id) for r in rows]
        src_len = torch.tensor([len(x) for x in source], dtype=torch.long)
        max_src, max_tgt = max(map(len, source)), max(map(len, target))
        src = torch.full((len(rows), max_src), self.tok.pad_id, dtype=torch.long)
        tgt = torch.full((len(rows), max_tgt), self.tok.pad_id, dtype=torch.long)
        for i, ids in enumerate(source): src[i, :len(ids)] = torch.tensor(ids)
        for i, ids in enumerate(target): tgt[i, :len(ids)] = torch.tensor(ids)
        return {"ids": [r["id"] for r in rows], "sources": [r["source"] for r in rows],
                "source_ids": src, "source_lengths": src_len,
                "source_mask": src.ne(self.tok.pad_id),
                "decoder_input_ids": tgt[:, :-1], "labels": tgt[:, 1:],
                "references": [r["summary"] for r in rows]}
