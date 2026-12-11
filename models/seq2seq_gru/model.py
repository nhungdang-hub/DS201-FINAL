from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import nn

from .decoder import GRUDecoder
from .encoder import GRUEncoder


@dataclass
class GenerationOutput:
    sequences: torch.Tensor
    attention: torch.Tensor | None = None


class Seq2SeqGRU(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 256, hidden_size: int = 256,
                 num_layers: int = 2, dropout: float = .2, attention_dim: int = 256,
                 use_attention: bool = True, pad_id: int = 0, bos_id: int = 2, eos_id: int = 3):
        super().__init__()
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.encoder = GRUEncoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout, pad_id)
        self.decoder = GRUDecoder(vocab_size, embedding_dim, hidden_size, num_layers, dropout,
                                  pad_id, use_attention, attention_dim)

    def encode(self, source_ids: torch.Tensor, source_lengths: torch.Tensor):
        return self.encoder(source_ids, source_lengths)

    def forward(self, source_ids: torch.Tensor, source_lengths: torch.Tensor,
                source_mask: torch.Tensor, decoder_input_ids: torch.Tensor,
                teacher_forcing_ratio: float = 1.0) -> tuple[torch.Tensor, torch.Tensor | None]:
        enc, hidden = self.encode(source_ids, source_lengths)
        keys = self.decoder.attention.project_keys(enc) if self.decoder.attention else None
        logits, attentions, token = [], [], decoder_input_ids[:, 0]
        for step in range(decoder_input_ids.size(1)):
            out, hidden, weights = self.decoder.step(token, hidden, enc, source_mask, keys)
            logits.append(out)
            if weights is not None: attentions.append(weights)
            if step + 1 < decoder_input_ids.size(1):
                token = (decoder_input_ids[:, step + 1] if random.random() < teacher_forcing_ratio
                         else out.argmax(-1))
        return torch.stack(logits, 1), (torch.stack(attentions, 1) if attentions else None)

    @torch.no_grad()
    def greedy(self, source_ids: torch.Tensor, source_lengths: torch.Tensor,
               source_mask: torch.Tensor, max_new_tokens: int = 63) -> GenerationOutput:
        enc, hidden = self.encode(source_ids, source_lengths)
        keys = self.decoder.attention.project_keys(enc) if self.decoder.attention else None
        token = torch.full((source_ids.size(0),), self.bos_id, device=source_ids.device, dtype=torch.long)
        sequences, attentions = [], []
        finished = torch.zeros_like(token, dtype=torch.bool)
        for _ in range(max_new_tokens):
            logits, hidden, weights = self.decoder.step(token, hidden, enc, source_mask, keys)
            logits[:, [self.pad_id, self.bos_id]] = -torch.inf
            token = logits.argmax(-1)
            token = torch.where(finished, torch.full_like(token, self.eos_id), token)
            sequences.append(token)
            if weights is not None: attentions.append(weights)
            finished |= token.eq(self.eos_id)
            if finished.all(): break
        return GenerationOutput(torch.stack(sequences, 1),
                                torch.stack(attentions, 1) if attentions else None)

    @torch.no_grad()
    def generate(self, source_ids: torch.Tensor, source_lengths: torch.Tensor,
                 source_mask: torch.Tensor, max_new_tokens: int = 63, num_beams: int = 1,
                 length_penalty: float = 1.0) -> GenerationOutput:
        if num_beams == 1:
            return self.greedy(source_ids, source_lengths, source_mask, max_new_tokens)
        outputs = [self._beam_one(source_ids[i:i+1], source_lengths[i:i+1], source_mask[i:i+1],
                                  max_new_tokens, num_beams, length_penalty)
                   for i in range(source_ids.size(0))]
        width = max(len(x) for x in outputs)
        tensor = torch.full((len(outputs), width), self.pad_id, dtype=torch.long, device=source_ids.device)
        for i, seq in enumerate(outputs): tensor[i, :len(seq)] = torch.tensor(seq, device=tensor.device)
        return GenerationOutput(tensor)

    def _beam_one(self, ids, lengths, mask, max_tokens: int, beams: int, penalty: float) -> list[int]:
        enc, hidden = self.encode(ids, lengths)
        keys = self.decoder.attention.project_keys(enc) if self.decoder.attention else None
        active = [([], 0.0, hidden)]
        finished = []
        for _ in range(max_tokens):
            candidates = []
            for seq, score, state in active:
                token = torch.tensor([seq[-1] if seq else self.bos_id], device=ids.device)
                logits, new_state, _ = self.decoder.step(token, state, enc, mask, keys)
                logits[:, [self.pad_id, self.bos_id]] = -torch.inf
                values, indices = torch.topk(torch.log_softmax(logits, -1)[0], beams)
                for value, index in zip(values.tolist(), indices.tolist()):
                    item = (seq + [index], score + value, new_state.clone())
                    (finished if index == self.eos_id else candidates).append(item)
            if not candidates: break
            rank = lambda x: x[1] / (max(len(x[0]), 1) ** penalty)
            active = sorted(candidates, key=rank, reverse=True)[:beams]
        pool = finished or active
        return max(pool, key=lambda x: x[1] / (max(len(x[0]), 1) ** penalty))[0]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
