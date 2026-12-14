"""Separate source and target tokenization; dynamic padding per batch."""
import torch

MODEL_ID = 'google/mt5-small'
REVISION = '73fb5dbe4756edadc8fbe8c769b0a109493acf7a'


def load_tokenizer(path=MODEL_ID, revision=REVISION, *, local_files_only=False):
    from transformers import T5Tokenizer
    if local_files_only:
        from pathlib import Path
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing local pretrained directory: {path}")
    kwargs = {'revision': revision} if path == MODEL_ID else {}
    if local_files_only:
        kwargs['local_files_only'] = True
    tok = T5Tokenizer.from_pretrained(path, legacy=True, **kwargs)
    assert (tok.pad_token_id, tok.eos_token_id, tok.unk_token_id, len(tok)) == (0, 1, 2, 250100)
    tok.truncation_side = tok.padding_side = 'right'
    return tok


def shift_labels(labels, pad=0, start=0):
    shifted = torch.full_like(labels, pad)
    shifted[:, 0] = start
    shifted[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1].eq(-100), pad)
    return shifted


class Collator:
    def __init__(self, tok, max_source_length=512, max_target_length=64):
        self.tok, self.source_length, self.target_length = tok, max_source_length, max_target_length

    def sources(self, texts):
        return dict(self.tok(texts, max_length=self.source_length, truncation=True,
                             padding=True, return_tensors='pt', add_special_tokens=True))

    def __call__(self, rows):
        batch = self.sources([r['text'] for r in rows])
        target = self.tok(text_target=[r['summary'] for r in rows], max_length=self.target_length,
                          truncation=True, padding=True, return_tensors='pt', add_special_tokens=True)
        batch['labels'] = target['input_ids'].masked_fill(target['attention_mask'].eq(0), -100)
        batch['rows'] = rows
        return batch
