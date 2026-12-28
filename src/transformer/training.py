"""Training pieces (paper, sections 5.3 and 5.4)."""

import torch
from torch.nn import functional as F


def learning_rate(step: int, d_model: int, warmup_steps: int) -> float:
    """Equation 3: linear warmup, then inverse square root decay."""
    return d_model**-0.5 * min(step**-0.5, step * warmup_steps**-1.5)


def make_optimizer(model: torch.nn.Module, d_model: int, warmup_steps: int):
    """Adam with the paper's settings and the warmup schedule."""
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda done: learning_rate(done + 1, d_model, warmup_steps)
    )
    return optimizer, scheduler


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int = 0,
    smoothing: float = 0.1,
) -> torch.Tensor:
    """Cross-entropy with label smoothing, ignoring padding."""
    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
        ignore_index=pad_id,
        label_smoothing=smoothing,
    )


def train_step(model, src, tgt, optimizer, scheduler) -> float:
    """Learn from one batch and return its loss."""
    model.train()
    optimizer.zero_grad()
    logits = model(src, tgt[:, :-1])
    loss = compute_loss(logits, tgt[:, 1:], model.pad_id)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    return loss.item()
