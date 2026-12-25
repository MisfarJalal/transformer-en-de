"""Attention (paper, section 3.2)."""

import math

import torch


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """softmax(QK^T / sqrt(d_k)) V. In mask, True means 'may attend'."""
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


class MultiHeadAttention(torch.nn.Module):
    """Run attention in several smaller heads and combine the results."""

    def __init__(self, d_model: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_k = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_v = torch.nn.Linear(d_model, d_model, bias=False)
        self.w_o = torch.nn.Linear(d_model, d_model, bias=False)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.d_k).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        out = out.transpose(1, 2).flatten(2)
        return self.w_o(out)


def padding_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """(batch, 1, 1, length): True for real tokens, False for padding."""
    return (ids != pad_id)[:, None, None, :]


def causal_mask(length: int, device: torch.device | None = None) -> torch.Tensor:
    """(length, length): each position sees itself and earlier ones."""
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()


def decoder_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """(batch, 1, length, length): padding and causal masks combined."""
    return padding_mask(ids, pad_id) & causal_mask(ids.size(1), ids.device)
