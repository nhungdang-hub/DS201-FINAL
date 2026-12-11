from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable

import sentencepiece as spm


class SentencePieceTokenizer:
    """Small typed wrapper around a SentencePiece model."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.processor = spm.SentencePieceProcessor(model_file=str(self.model_path))
        expected = (0, 1, 2, 3)
        actual = (self.pad_id, self.unk_id, self.bos_id, self.eos_id)
        if actual != expected:
            raise ValueError(f"Unexpected special IDs: {actual}, expected {expected}")

    @property
    def vocab_size(self) -> int: return self.processor.vocab_size()
    @property
    def pad_id(self) -> int: return self.processor.pad_id()
    @property
    def unk_id(self) -> int: return self.processor.unk_id()
    @property
    def bos_id(self) -> int: return self.processor.bos_id()
    @property
    def eos_id(self) -> int: return self.processor.eos_id()

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
        ids = list(self.processor.encode(normalized, out_type=int))
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids: Iterable[int]) -> str:
        special = {self.pad_id, self.bos_id, self.eos_id}
        return self.processor.decode([int(i) for i in ids if int(i) not in special]).strip()

    def checksum(self) -> str:
        return hashlib.sha256(self.model_path.read_bytes()).hexdigest()


def _corpus_lines(path: Path, chunk_chars: int = 4000) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for field in ("text", "summary"):
                value = unicodedata.normalize("NFC", str(row[field])).strip()
                for paragraph in value.splitlines():
                    paragraph = paragraph.strip()
                    for start in range(0, len(paragraph), chunk_chars):
                        chunk = paragraph[start:start + chunk_chars].strip()
                        if chunk:
                            yield chunk


def train_tokenizer(train_path: Path, output_dir: Path, vocab_size: int = 16000) -> Path:
    """Train BPE strictly from the shared training split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / "spm"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt") as corpus:
        corpus_path = Path(corpus.name)
        for text in _corpus_lines(train_path):
            corpus.write(text.replace("\n", " ") + "\n")
    try:
        spm.SentencePieceTrainer.train(
            input=str(corpus_path), model_prefix=str(prefix), model_type="bpe",
            vocab_size=vocab_size, character_coverage=1.0, pad_id=0, unk_id=1,
            bos_id=2, eos_id=3, hard_vocab_limit=False, normalization_rule_name="identity",
            max_sentence_length=8192, num_threads=8,
        )
    finally:
        corpus_path.unlink(missing_ok=True)
    tokenizer = SentencePieceTokenizer(prefix.with_suffix(".model"))
    config = {
        "model_type": "bpe", "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.vocab_size, "character_coverage": 1.0,
        "pad_id": tokenizer.pad_id, "unk_id": tokenizer.unk_id,
        "bos_id": tokenizer.bos_id, "eos_id": tokenizer.eos_id,
        "train_split": str(train_path), "model_sha256": tokenizer.checksum(),
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return tokenizer.model_path


def tokenizer_statistics(tokenizer: SentencePieceTokenizer, paths: dict[str, Path]) -> dict:
    result: dict = {"model_sha256": tokenizer.checksum(), "splits": {}}
    for split, path in paths.items():
        source_lengths: list[int] = []
        target_lengths: list[int] = []
        unknown = total = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for field, bucket in (("text", source_lengths), ("summary", target_lengths)):
                    ids = tokenizer.encode(row[field])
                    bucket.append(len(ids))
                    unknown += sum(i == tokenizer.unk_id for i in ids)
                    total += len(ids)
        def stats(values: list[int]) -> dict:
            ordered = sorted(values)
            q = lambda p: ordered[round((len(ordered) - 1) * p)]
            return {"min": min(values), "max": max(values), "mean": statistics.mean(values),
                    "median": statistics.median(values), "p90": q(.90), "p95": q(.95), "p99": q(.99)}
        result["splits"][split] = {
            "records": len(source_lengths), "source_tokens": stats(source_lengths),
            "target_tokens": stats(target_lengths), "unk_rate": unknown / max(total, 1),
            "source_truncation_rate": {
                str(limit): sum(n + 1 > limit for n in source_lengths) / max(len(source_lengths), 1)
                for limit in (128, 256, 512, 1024)
            },
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/inspect the TV1 SentencePiece tokenizer")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=16000)
    args = parser.parse_args()
    model = args.output_dir / "spm.model"
    if not model.exists():
        train_tokenizer(args.train, args.output_dir, args.vocab_size)
    tokenizer = SentencePieceTokenizer(model)
    paths = {"train": args.train}
    if args.validation: paths["validation"] = args.validation
    if args.test: paths["test"] = args.test
    stats = tokenizer_statistics(tokenizer, paths)
    (args.output_dir / "tokenizer_statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
