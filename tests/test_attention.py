import torch

from transformer.attention import (
    MultiHeadAttention,
    causal_mask,
    decoder_mask,
    padding_mask,
    scaled_dot_product_attention,
)


def test_weights_sum_to_one_and_respect_mask():
    x = torch.randn(2, 4, 8)
    mask = causal_mask(4)
    _, weights = scaled_dot_product_attention(x, x, x, mask)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4))
    assert torch.all(weights[:, ~mask] == 0)


def test_multi_head_keeps_shape():
    attention = MultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(2, 5, 32)
    assert attention(x, x, x).shape == (2, 5, 32)


def test_future_words_do_not_change_earlier_outputs():
    torch.manual_seed(0)
    attention = MultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(1, 5, 32)
    changed = x.clone()
    changed[0, 3:] = torch.randn(2, 32)
    before = attention(x, x, x, causal_mask(5))
    after = attention(changed, changed, changed, causal_mask(5))
    assert torch.allclose(before[0, :3], after[0, :3])
    assert not torch.allclose(before[0, 3:], after[0, 3:])


def test_masks_hide_padding():
    ids = torch.tensor([[5, 6, 0]])
    assert padding_mask(ids).tolist() == [[[[True, True, False]]]]
    assert decoder_mask(ids)[0, 0].tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, False],
    ]
