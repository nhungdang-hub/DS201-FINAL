from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .dataset import Seq2SeqCollator
from .tokenizer import SentencePieceTokenizer
from .train import build_model
from .utils import load_config, restore_checkpoint


class HeadlineGenerator:
    """Load-once inference service for CLI or Gradio integration."""
    def __init__(self, config: Path, checkpoint: Path, tokenizer: Path, device: str|None=None):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.config=load_config(config); self.tokenizer=SentencePieceTokenizer(tokenizer)
        self.model=build_model(self.config,self.tokenizer).to(self.device)
        state=restore_checkpoint(checkpoint,self.model,map_location=self.device)
        if state["tokenizer_sha256"]!=self.tokenizer.checksum(): raise ValueError("Tokenizer checksum mismatch")
        self.model.eval(); self.collator=Seq2SeqCollator(self.tokenizer,self.config["data"]["max_source_length"],self.config["data"]["max_target_length"])

    def generate_headline(self,text:str,max_new_tokens:int=63,num_beams:int=1)->str:
        row={"id":"inference","text":text,"summary":"placeholder","source":"inference"}; batch=self.collator([row])
        with torch.inference_mode():
            out=self.model.generate(batch["source_ids"].to(self.device),batch["source_lengths"].to(self.device),batch["source_mask"].to(self.device),max_new_tokens,num_beams)
        return self.tokenizer.decode(out.sequences[0].tolist())

    def generate_file(self, input_jsonl: Path, output_jsonl: Path | None = None,
                      max_new_tokens: int = 63, num_beams: int = 1) -> list[dict]:
        """Generate headlines for JSONL rows containing ``id`` and ``text``."""
        rows = []
        with input_jsonl.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                record = json.loads(line)
                if not isinstance(record.get("text"), str) or not record["text"].strip():
                    raise ValueError(f"Missing text at {input_jsonl}:{number}")
                rows.append({
                    "id": record.get("id", str(number)),
                    "prediction": self.generate_headline(
                        record["text"], max_new_tokens=max_new_tokens, num_beams=num_beams),
                })
        if output_jsonl is not None:
            output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with output_jsonl.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return rows


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--tokenizer",type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True);source.add_argument("--text");source.add_argument("--input-jsonl",type=Path)
    p.add_argument("--output-jsonl",type=Path);p.add_argument("--max-new-tokens",type=int,default=63);p.add_argument("--num-beams",type=int,default=1)
    a=p.parse_args(); service=HeadlineGenerator(a.config,a.checkpoint,a.tokenizer)
    if a.text is not None:
        print(service.generate_headline(a.text,a.max_new_tokens,a.num_beams))
    else:
        rows=service.generate_file(a.input_jsonl,a.output_jsonl,a.max_new_tokens,a.num_beams)
        if a.output_jsonl is None:
            for row in rows: print(json.dumps(row,ensure_ascii=False))
    return 0
if __name__=="__main__":raise SystemExit(main())
