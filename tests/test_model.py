import torch

from transformer.model import Transformer


def small_model() -> Transformer:
    torch.manual_seed(0)
    model = Transformer(vocab_size=100, d_model=32, num_heads=4, num_layers=2, d_ff=64)
    return model.eval()


def test_forward_shape():
    src = torch.randint(1, 100, (2, 5))
    tgt = torch.randint(1, 100, (2, 7))
    assert small_model()(src, tgt).shape == (2, 7, 100)


def test_source_padding_has_no_effect():
    model = small_model()
    src = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0]])
    tgt = torch.tensor([[2, 8, 9]])
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)


def test_later_target_words_do_not_change_earlier_scores():
    model = small_model()
    src = torch.tensor([[5, 6, 7]])
    first = model(src, torch.tensor([[2, 8, 9, 10]]))
    second = model(src, torch.tensor([[2, 8, 40, 41]]))
    assert torch.allclose(first[:, :2], second[:, :2], atol=1e-5)


def test_parameter_count():
    model = Transformer(vocab_size=8000)
    assert sum(p.numel() for p in model.parameters()) == 7_568_384
