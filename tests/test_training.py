import torch

from transformer.model import Transformer
from transformer.training import (
    compute_loss,
    learning_rate,
    make_optimizer,
    train_step,
)


def test_schedule_rises_then_falls():
    rate = [learning_rate(s, d_model=256, warmup_steps=100) for s in (1, 50, 100, 400)]
    assert rate[0] < rate[1] < rate[2]
    assert rate[3] < rate[2]


def test_loss_ignores_padding():
    logits = torch.randn(1, 3, 10)
    targets = torch.tensor([[4, 5, 0]])
    changed = logits.clone()
    changed[0, 2] = torch.randn(10)
    assert torch.allclose(compute_loss(logits, targets), compute_loss(changed, targets))


def test_training_reduces_loss():
    torch.manual_seed(0)
    model = Transformer(
        vocab_size=50, d_model=32, num_heads=4, num_layers=1, d_ff=64, dropout=0.0
    )
    optimizer, scheduler = make_optimizer(model, d_model=32, warmup_steps=20)
    src = torch.randint(1, 50, (2, 5))
    tgt = torch.randint(1, 50, (2, 6))
    losses = [train_step(model, src, tgt, optimizer, scheduler) for _ in range(30)]
    assert losses[-1] < losses[0] / 2
