"""Train the Transformer with validation, resumable checkpoints and MLflow."""

import argparse
import json
import subprocess
import tomllib
from pathlib import Path

import mlflow
import torch
from tokenizers import Tokenizer

from transformer.batching import make_batches, pad
from transformer.model import Transformer
from transformer.training import compute_loss, make_optimizer, train_step


def load_split(name, tokenizer, limit=None):
    with open(f"data/raw/{name}.jsonl", encoding="utf-8") as handle:
        pairs = [json.loads(line) for line in handle][:limit]
    return [
        (tokenizer.encode(p["en"]).ids, tokenizer.encode(p["de"]).ids) for p in pairs
    ]


def batches_for(data, max_tokens, seed, device):
    lengths = [(len(src), len(tgt)) for src, tgt in data]
    for batch in make_batches(lengths, max_tokens, seed):
        src = pad([data[i][0] for i in batch], 0).to(device)
        tgt = pad([data[i][1] for i in batch], 0).to(device)
        yield src, tgt


@torch.no_grad()
def validate(model, data, max_tokens, device):
    """Average loss per real target token, without smoothing."""
    model.eval()
    total, count = 0.0, 0
    for src, tgt in batches_for(data, max_tokens, 0, device):
        loss = compute_loss(model(src, tgt[:, :-1]), tgt[:, 1:], smoothing=0.0)
        tokens = (tgt[:, 1:] != 0).sum().item()
        total += loss.item() * tokens
        count += tokens
    return total / count


def save(path, state):
    """Write to a temporary file first, so a crash cannot corrupt the checkpoint."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.toml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, help="use only N training pairs")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    config["epochs"] = args.epochs or config["epochs"]
    config["output_dir"] = args.output_dir or config["output_dir"]
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"

    torch.manual_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    train_data = load_split("train", tokenizer, args.limit)
    val_data = load_split("validation", tokenizer)

    model = Transformer(tokenizer.get_vocab_size(), **config["model"]).to(device)
    optimizer, scheduler = make_optimizer(
        model, config["model"]["d_model"], config["warmup_steps"]
    )

    state = {"epoch": 0, "next_batch": 0, "step": 0, "best": float("inf")}
    run_id = None
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state, run_id = saved["state"], saved["run_id"]
        print(f"Resuming at epoch {state['epoch'] + 1}, step {state['step']}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("transformer-en-de")
    with mlflow.start_run(run_id=run_id) as run:
        if run_id is None:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
            params = {k: v for k, v in config.items() if k != "model"}
            mlflow.log_params(params | config["model"] | {"limit": args.limit})
            mlflow.set_tag("git_commit", commit.strip())

        def checkpoint():
            save(
                latest,
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "state": state,
                    "run_id": run.info.run_id,
                    "config": config,
                },
            )

        for epoch in range(state["epoch"], config["epochs"]):
            seed = config["seed"] + epoch
            batches = batches_for(train_data, config["max_tokens"], seed, device)
            for index, (src, tgt) in enumerate(batches):
                if index < state["next_batch"]:
                    continue
                loss = train_step(model, src, tgt, optimizer, scheduler)
                state["step"] += 1
                state["next_batch"] = index + 1
                if state["step"] % 50 == 0:
                    mlflow.log_metric("train_loss", loss, step=state["step"])
                if state["step"] % config["checkpoint_every"] == 0:
                    checkpoint()

            val_loss = validate(model, val_data, config["max_tokens"], device)
            mlflow.log_metric("val_loss", val_loss, step=state["step"])
            print(f"epoch {epoch + 1}: step {state['step']}, val_loss {val_loss:.3f}")
            if val_loss < state["best"]:
                state["best"] = val_loss
                save(
                    output / "best.pt", {"model": model.state_dict(), "config": config}
                )
            state["epoch"], state["next_batch"] = epoch + 1, 0
            checkpoint()


if __name__ == "__main__":
    main()
