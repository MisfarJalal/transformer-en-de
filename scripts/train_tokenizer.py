"""Train a shared English-German byte-pair tokenizer (paper, section 5.1)."""

import json
import tomllib
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

CONFIG_PATH = Path("configs/tokenizer.toml")


def read_sentences(files: list[str]) -> Iterator[str]:
    for file in files:
        with open(file, encoding="utf-8") as handle:
            for line in handle:
                pair = json.loads(line)
                yield pair["en"]
                yield pair["de"]


def main() -> None:
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=config["vocab_size"],
        min_frequency=config["min_frequency"],
        special_tokens=config["special_tokens"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(read_sentences(config["train_files"]), trainer)

    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[(t, tokenizer.token_to_id(t)) for t in ("<bos>", "<eos>")],
    )

    output = Path(config["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))

    print("Vocabulary size:", tokenizer.get_vocab_size())
    for text in ("A little girl is playing.", "Ein kleines Mädchen spielt."):
        encoded = tokenizer.encode(text)
        print(encoded.tokens)
        print(tokenizer.decode(encoded.ids))


if __name__ == "__main__":
    main()
