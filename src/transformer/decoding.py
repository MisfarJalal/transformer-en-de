"""Turn a trained model into translations."""

import torch
from tokenizers import Tokenizer

from transformer.model import Transformer


def load_model(model_path: str, device: str = "cpu") -> Transformer:
    saved = torch.load(model_path, map_location=device, weights_only=True)
    vocab_size = saved["model"]["embed.embedding.weight"].shape[0]
    model = Transformer(vocab_size, **saved["config"]["model"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


@torch.no_grad()
def greedy_decode(
    model: Transformer, src: torch.Tensor, bos: int, eos: int, max_len: int = 60
) -> list[int]:
    """Pick the most likely next token until <eos>."""
    memory, src_mask = model.encode(src)
    ids = [bos]
    for _ in range(max_len):
        tgt = torch.tensor([ids], device=src.device)
        next_id = model.decode(tgt, memory, src_mask)[0, -1].argmax().item()
        ids.append(next_id)
        if next_id == eos:
            break
    return ids


def translate(
    model: Transformer, tokenizer: Tokenizer, text: str, beam_size: int = 4
) -> str:
    device = next(model.parameters()).device
    src = torch.tensor([tokenizer.encode(text).ids], device=device)
    bos, eos = tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")
    return tokenizer.decode(beam_decode(model, src, bos, eos, beam_size)).strip()


@torch.no_grad()
def beam_decode(
    model: Transformer,
    src: torch.Tensor,
    bos: int,
    eos: int,
    beam_size: int = 4,
    alpha: float = 0.6,
    max_len: int = 60,
) -> list[int]:
    """Keep the best partial translations, with the paper's length penalty."""

    def normalised(ids: list[int], score: float) -> float:
        return score / (((5 + len(ids) - 1) / 6) ** alpha)

    memory, src_mask = model.encode(src)
    beams = [([bos], 0.0)]
    finished: list[tuple[list[int], float]] = []
    for _ in range(max_len):
        tgt = torch.tensor([ids for ids, _ in beams], device=src.device)
        logits = model.decode(tgt, memory.expand(len(beams), -1, -1), src_mask)
        log_probs = logits[:, -1].log_softmax(dim=-1)
        previous = torch.tensor([score for _, score in beams], device=src.device)
        totals = log_probs + previous[:, None]
        best = totals.flatten().topk(2 * beam_size)
        candidates = []
        for score, index in zip(best.values.tolist(), best.indices.tolist()):
            beam, token = divmod(index, log_probs.size(-1))
            ids = beams[beam][0] + [token]
            if token == eos:
                finished.append((ids, score))
            else:
                candidates.append((ids, score))
            if len(candidates) == beam_size:
                break
        beams = candidates
        if len(finished) >= beam_size:
            break
    return max(finished or beams, key=lambda item: normalised(*item))[0]
