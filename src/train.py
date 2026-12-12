"""Train one model and save checkpoints dense enough to see grokking if it happens.

    .venv/bin/python -m src.train --model a

Checkpoints are close together early (every ~20% more steps) and never more than
CHECKPOINT_MAX_GAP steps apart later, so a late jump in held-out accuracy is
captured whenever it comes. Each checkpoint also appends a line to metrics.jsonl.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from src import data
from src.model import ModelConfig, Transformer

RUNS_DIR = Path("runs")
EVAL_SAMPLE_SIZE = 20_000
EVAL_SEED = 0
CHECKPOINT_GROWTH = 1.2
CHECKPOINT_MAX_GAP = 500
SOLVED_ACCURACY = 0.999
SOLVED_CHECKPOINTS_BEFORE_STOP = 20


@dataclass(frozen=True)
class TrainConfig:
    """Optimiser settings shared by every model."""

    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    max_steps: int = 50_000
    train_examples: int | None = None
    device: str = "auto"


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_examples(path: Path, device: torch.device) -> Tensor:
    return torch.from_numpy(np.load(path).astype(np.int64)).to(device)


def eval_sample(examples: Tensor) -> Tensor:
    """A fixed random subset, so accuracy is comparable across checkpoints."""
    generator = torch.Generator().manual_seed(EVAL_SEED)
    chosen = torch.randperm(len(examples), generator=generator)[:EVAL_SAMPLE_SIZE]
    return examples[chosen.to(examples.device)]


@torch.no_grad()
def accuracy(model: Transformer, examples: Tensor) -> float:
    """Fraction of examples whose answer token the model predicts exactly."""
    prompts, answers = examples[:, : data.PROMPT_LENGTH], examples[:, data.ANSWER_COLUMN]
    correct = 0
    for start in range(0, len(examples), EVAL_SAMPLE_SIZE):
        chunk = slice(start, start + EVAL_SAMPLE_SIZE)
        correct += int((model(prompts[chunk]).argmax(dim=-1) == answers[chunk]).sum())
    return correct / len(examples)


def next_checkpoint_step(step: int) -> int:
    grown = int(step * CHECKPOINT_GROWTH)
    return max(step + 1, min(grown, step + CHECKPOINT_MAX_GAP))


def save_checkpoint(run_dir: Path, model: Transformer, step: int) -> None:
    payload = {"step": step, "config": model.config.to_dict(), "state": model.state_dict()}
    torch.save(payload, run_dir / "checkpoints" / f"step_{step:07d}.pt")


def load_training_set(
    model_name: str, train_config: TrainConfig, device: torch.device
) -> tuple[Tensor, str]:
    """Return a model's training examples and the name of the run they define."""
    training = load_examples(data.DATA_DIR / f"train_{model_name}.npy", device)
    if train_config.train_examples is None:
        return training, f"model_{model_name}"
    # The saved sample is already in random order, so a prefix is a random subset.
    return (
        training[: train_config.train_examples],
        f"model_{model_name}_n{train_config.train_examples}",
    )


def record_checkpoint(
    run_dir: Path, model: Transformer, step: int, eval_sets: tuple[Tensor, Tensor], started: float
) -> float:
    """Save the model and log its accuracy; return held-out accuracy."""
    train_eval, heldout_eval = eval_sets
    model.eval()
    record = {
        "step": step,
        "train_accuracy": accuracy(model, train_eval),
        "heldout_accuracy": accuracy(model, heldout_eval),
        "seconds": round(time.time() - started, 1),
    }
    model.train()
    save_checkpoint(run_dir, model, step)
    with (run_dir / "metrics.jsonl").open("a") as metrics_file:
        metrics_file.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    return record["heldout_accuracy"]


def take_training_step(model: Transformer, optimizer: torch.optim.Optimizer, batch: Tensor) -> None:
    logits = model(batch[:, : data.PROMPT_LENGTH])
    loss = F.cross_entropy(logits, batch[:, data.ANSWER_COLUMN])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def train(model_name: str, train_config: TrainConfig, model_config: ModelConfig) -> Path:
    """Train one model, writing checkpoints and metrics; return its run directory."""
    seed = data.MODEL_SEEDS[model_name]
    device = pick_device() if train_config.device == "auto" else torch.device(train_config.device)
    training, run_name = load_training_set(model_name, train_config, device)
    heldout = load_examples(data.DATA_DIR / "heldout.npy", device)
    eval_sets = (eval_sample(training), eval_sample(heldout))

    torch.manual_seed(seed)
    model = Transformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    batch_generator = torch.Generator(device=device).manual_seed(seed)

    run_dir = RUNS_DIR / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.jsonl").write_text("")

    checkpoint_at, solved_streak, started = 0, 0, time.time()
    for step in range(train_config.max_steps + 1):
        if step == checkpoint_at:
            heldout_accuracy = record_checkpoint(run_dir, model, step, eval_sets, started)
            checkpoint_at = next_checkpoint_step(step)
            solved_streak = solved_streak + 1 if heldout_accuracy >= SOLVED_ACCURACY else 0
            if solved_streak >= SOLVED_CHECKPOINTS_BEFORE_STOP:
                break
        batch_rows = torch.randint(
            len(training), (train_config.batch_size,), device=device, generator=batch_generator
        )
        take_training_step(model, optimizer, training[batch_rows])

    final = {
        "final_step": step,
        "train_accuracy_full": accuracy(model.eval(), training),
        "heldout_accuracy_full": accuracy(model, heldout),
        "seconds": round(time.time() - started, 1),
    }
    (run_dir / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final), flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(data.MODEL_SEEDS))
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--train-examples", type=int, help="train on only this many examples")
    parser.add_argument("--device", default=TrainConfig.device, choices=("auto", "cpu", "mps"))
    args = parser.parse_args()
    train_config = TrainConfig(
        max_steps=args.max_steps, train_examples=args.train_examples, device=args.device
    )
    train(args.model, train_config, ModelConfig())


if __name__ == "__main__":
    main()
