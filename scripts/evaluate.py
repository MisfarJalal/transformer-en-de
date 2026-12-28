"""Score translations with BLEU."""

import argparse
import json
from pathlib import Path

import sacrebleu
import torch
from tokenizers import Tokenizer

from transformer.decoding import load_model, translate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    parser.add_argument("--model", default="models/best.pt")
    args = parser.parse_args()

    with open(f"data/raw/{args.split}.jsonl", encoding="utf-8") as handle:
        pairs = [json.loads(line) for line in handle]
    sources = [p["en"] for p in pairs]
    references = [p["de"] for p in pairs]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, device)
    tokenizer = Tokenizer.from_file("data/tokenizer/tokenizer.json")

    results = {"copy the English": sources}
    for name, size in (("greedy", 1), ("beam 4", 4)):
        print(f"translating with {name}...", flush=True)
        results[name] = [translate(model, tokenizer, s, size) for s in sources]

    scores = {}
    for name, output in results.items():
        scores[name] = sacrebleu.corpus_bleu(output, [references]).score
        print(f"{args.split} BLEU, {name}: {scores[name]:.2f}")

    folder = Path("outputs/eval")
    folder.mkdir(parents=True, exist_ok=True)
    report = {"scores": scores, "source": sources, "reference": references}
    report |= {"greedy": results["greedy"], "beam": results["beam 4"]}
    path = folder / f"{Path(args.model).parent.name}-{args.split}.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
