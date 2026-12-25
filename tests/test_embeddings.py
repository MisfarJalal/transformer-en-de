import math

import torch

from transformer.embeddings import PositionalEncoding, TokenEmbedding


def test_embedding_shape_and_padding():
    layer = TokenEmbedding(vocab_size=100, d_model=16, pad_id=0)
    out = layer(torch.tensor([[5, 6, 0], [7, 0, 0]]))
    assert out.shape == (2, 3, 16)
    assert torch.all(out[0, 2] == 0)


def test_positional_values_match_paper_formula():
    layer = PositionalEncoding(d_model=16, dropout=0.0)
    out = layer(torch.zeros(1, 10, 16))
    pos, i = 3, 2
    angle = pos / 10000 ** (2 * i / 16)
    assert math.isclose(out[0, pos, 2 * i].item(), math.sin(angle), abs_tol=1e-5)
    assert math.isclose(out[0, pos, 2 * i + 1].item(), math.cos(angle), abs_tol=1e-5)


def test_same_token_differs_by_position():
    embed = TokenEmbedding(vocab_size=100, d_model=16)
    position = PositionalEncoding(d_model=16, dropout=0.0)
    out = position(embed(torch.tensor([[5, 5]])))
    assert not torch.allclose(out[0, 0], out[0, 1])
