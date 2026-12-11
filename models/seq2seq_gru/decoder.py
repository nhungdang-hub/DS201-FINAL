from __future__ import annotations

import torch
from torch import nn

from .attention import BahdanauAttention


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_size: int,
                 num_layers: int = 2, dropout: float = .2, pad_id: int = 0,
                 use_attention: bool = False, attention_dim: int = 256):
        super().__init__()
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hidden_size, attention_dim) if use_attention else None
        input_size = embedding_dim + (hidden_size if use_attention else 0)
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers,
                          dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        output_size = hidden_size + (hidden_size + embedding_dim if use_attention else 0)
        self.output = nn.Linear(output_size, vocab_size)

    def step(self, token: torch.Tensor, hidden: torch.Tensor, encoder_outputs: torch.Tensor,
             source_mask: torch.Tensor, projected_keys: torch.Tensor | None = None
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        embedded = self.dropout(self.embedding(token)).unsqueeze(1)
        weights = None
        if self.attention:
            context, weights = self.attention(hidden[-1], encoder_outputs, source_mask, projected_keys)
            gru_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)
        else:
            context = None
            gru_input = embedded
        output, hidden = self.gru(gru_input, hidden)
        features = output.squeeze(1)
        if context is not None:
            features = torch.cat([features, context, embedded.squeeze(1)], dim=-1)
        return self.output(features), hidden, weights
