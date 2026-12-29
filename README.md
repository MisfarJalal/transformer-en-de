# transformer-en-de

English-to-German translation with a small encoder-decoder Transformer, following
[Attention Is All You Need](https://arxiv.org/abs/1706.03762), trained on Multi30k.

## Results

| Split | Greedy BLEU | Beam 4 BLEU |
|---|---|---|
| Validation | 39.54 | 39.79 |
| Test (run once) | 37.88 | 37.18 |

Copying the English input scores about 0.5. These scores are not comparable with
the paper's, which used a different and much larger dataset.

## Experiments (validation set, one seed each)

| Experiment | Best val loss | Beam 4 BLEU |
|---|---|---|
| Base: dropout 0.1, 30 epochs | 1.838 | 37.10 |
| 4 heads | 1.784 | 37.68 |
| 4 layers | 1.793 | 36.53 |
| Dropout 0.3, 30 epochs | 1.666 | 38.40 |
| **Dropout 0.3, 45 epochs (chosen)** | **1.623** | **39.79** |

Differences under 1 BLEU point may be chance.

## Differences from the paper

- 3 layers, width 256, feed-forward 1024, about 7.6 million parameters
- Byte-level BPE with a shared vocabulary of 8,000 tokens
- Warmup of 2,000 steps
- Added gradient clipping (max norm 1.0) and Xavier initialisation
- No checkpoint averaging

## Known limitations

- Trained only on short image captions, so other kinds of text will translate poorly.
- A sample from the first model showed dropped details, invented details and
  nonsense on unusual words. Output can be fluent but wrong.

## Reproduce

```bash
uv sync
uv run dvc repro
uv run pytest -q
uv run python scripts/train.py
uv run python scripts/evaluate.py --model outputs/base/best.pt
```

The chosen model was trained on a Kaggle T4 with PyTorch 2.11.0, while `uv.lock`
pins 2.16.0. The DVC remote is private.
