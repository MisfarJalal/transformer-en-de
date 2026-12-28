import torch

from transformer.decoding import beam_decode, greedy_decode
from transformer.model import Transformer


def test_beam_of_one_matches_greedy():
    torch.manual_seed(0)
    model = Transformer(vocab_size=50, d_model=32, num_heads=4, num_layers=1, d_ff=64)
    model.eval()
    src = torch.tensor([[2, 7, 9, 3]])
    greedy = greedy_decode(model, src, bos=2, eos=3, max_len=8)
    beam = beam_decode(model, src, bos=2, eos=3, beam_size=1, max_len=8)
    assert beam == greedy
