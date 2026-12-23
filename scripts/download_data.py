"""Download Multi30k (English-German) and save the raw splits."""

from pathlib import Path

from datasets import load_dataset

RAW_DIR = Path("data/raw")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("bentrevett/multi30k")

    for name, split in dataset.items():
        path = RAW_DIR / f"{name}.jsonl"
        split.to_json(path, force_ascii=False)
        print(f"{name}: {len(split)} pairs -> {path}")

    for pair in dataset["train"].select(range(3)):
        print(pair["en"], "|", pair["de"])


if __name__ == "__main__":
    main()
