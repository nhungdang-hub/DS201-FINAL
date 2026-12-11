from __future__ import annotations

import torch
from torch import nn


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size: int, attention_dim: int):
        super().__init__()
        self.key = nn.Linear(hidden_size, attention_dim, bias=False)
        self.query = nn.Linear(hidden_size, attention_dim, bias=False)
        self.energy = nn.Linear(attention_dim, 1, bias=False)

    def project_keys(self, encoder_outputs: torch.Tensor) -> torch.Tensor:
        return self.key(encoder_outputs)

    def forward(self, query: torch.Tensor, encoder_outputs: torch.Tensor,
                source_mask: torch.Tensor, projected_keys: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        keys = self.project_keys(encoder_outputs) if projected_keys is None else projected_keys
        scores = self.energy(torch.tanh(keys + self.query(query).unsqueeze(1))).squeeze(-1)
        scores = scores.masked_fill(~source_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1).masked_fill(~source_mask, 0.0)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights
