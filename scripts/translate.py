import sys

from tokenizers import Tokenizer

from transformer.decoding import load_model, translate

model = load_model("models/best.pt")
tokenizer = Tokenizer.from_file("data/tokenizer/tokenizer.json")
for sentence in sys.argv[1:]:
    print(sentence, "->", translate(model, tokenizer, sentence))
