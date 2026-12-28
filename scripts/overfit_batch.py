"""Sanity check: the model should be able to memorise one batch."""

import json
from itertools import islice

import torch
from tokenizers import Tokenizer

from transformer.batching import pad
from transformer.model import Transformer
from transformer.training import compute_loss, make_optimizer, train_step


def main() -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    with open("data/raw/train.jsonl", encoding="utf-8") as handle:
        pairs = [json.loads(line) for line in islice(handle, 32)]
    src = pad([tokenizer.encode(p["en"]).ids for p in pairs], 0).to(device)
    tgt = pad([tokenizer.encode(p["de"]).ids for p in pairs], 0).to(device)

    model = Transformer(tokenizer.get_vocab_size(), dropout=0.0).to(device)
    optimizer, scheduler = make_optimizer(model, d_model=256, warmup_steps=800)
    for step in range(1, 401):
        loss = train_step(model, src, tgt, optimizer, scheduler)
        if step % 50 == 0:
            print(f"step {step}: loss {loss:.3f}")

    model.eval()
    with torch.no_grad():
        logits = model(src, tgt[:, :-1])
    expected = tgt[:, 1:]
    real = expected != 0
    accuracy = (logits.argmax(-1)[real] == expected[real]).float().mean().item()
    plain = compute_loss(logits, expected, smoothing=0.0).item()
    print(f"device {device}, plain loss {plain:.3f}, accuracy {accuracy:.1%}")


if __name__ == "__main__":
    main()
