"""Group sentence pairs of similar length into batches (paper, section 5.1)."""

import random

import torch
from torch.nn.utils.rnn import pad_sequence


def make_batches(
    lengths: list[tuple[int, int]], max_tokens: int, seed: int = 0
) -> list[list[int]]:
    """Return batches of indices, each within max_tokens per side after padding."""
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order.sort(key=lambda i: lengths[i])

    batches: list[list[int]] = []
    batch: list[int] = []
    longest = 0
    for i in order:
        length = max(lengths[i])
        if length > max_tokens:
            raise ValueError(f"Pair {i} is longer than max_tokens={max_tokens}")
        if batch and max(longest, length) * (len(batch) + 1) > max_tokens:
            batches.append(batch)
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, length)
    if batch:
        batches.append(batch)

    rng.shuffle(batches)
    return batches


def pad(sequences: list[list[int]], pad_id: int) -> torch.Tensor:
    """Turn token ID lists into one (batch, longest) tensor."""
    tensors = [torch.tensor(s, dtype=torch.long) for s in sequences]
    return pad_sequence(tensors, batch_first=True, padding_value=pad_id)
