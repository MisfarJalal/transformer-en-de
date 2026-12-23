import random

from transformer.batching import make_batches, pad


def fake_lengths(n: int = 500) -> list[tuple[int, int]]:
    rng = random.Random(42)
    return [(rng.randint(3, 40), rng.randint(3, 40)) for _ in range(n)]


def test_every_pair_appears_exactly_once():
    batches = make_batches(fake_lengths(), max_tokens=200)
    assert sorted(i for batch in batches for i in batch) == list(range(500))


def test_no_batch_exceeds_token_limit():
    lengths = fake_lengths()
    for batch in make_batches(lengths, max_tokens=200):
        longest = max(max(lengths[i]) for i in batch)
        assert longest * len(batch) <= 200


def test_same_seed_gives_same_batches():
    lengths = fake_lengths()
    assert make_batches(lengths, 200, seed=1) == make_batches(lengths, 200, seed=1)


def test_pad_fills_short_sequences():
    assert pad([[5, 6, 7], [8]], pad_id=0).tolist() == [[5, 6, 7], [8, 0, 0]]
