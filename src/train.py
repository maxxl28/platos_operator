"""Train one model and save checkpoints dense enough to see grokking if it happens.

    .venv/bin/python -m src.train --model a

Checkpoints are close together early (every ~20% more steps) and never more than
CHECKPOINT_MAX_GAP steps apart later, so a late jump in held-out accuracy is
captured whenever it comes. Each checkpoint also appends a line to metrics.jsonl.
A run that was interrupted, or needs a higher step limit, continues with --resume.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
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
SOLVED_CHECKPOINTS_BEFORE_STOP = 5
RESUME_FILE = "resume_state.pt"


@dataclass(frozen=True)
class TrainConfig:
    """Optimiser settings shared by every model."""

    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    max_steps: int = 50_000
    train_examples: int | None = None
    device: str = "auto"
    label: str = ""
    layout: str = data.DEFAULT_LAYOUT


@dataclass
class Progress:
    """Where a run has got to; saved so the run can be resumed."""

    step: int = 0
    checkpoint_at: int = 0
    solved_streak: int = 0
    seconds: float = 0.0


@dataclass
class Run:
    """Everything that changes while one model trains."""

    directory: Path
    model: Transformer
    optimizer: torch.optim.Optimizer
    batch_generator: torch.Generator
    progress: Progress = field(default_factory=Progress)


def resolve_device(train_config: TrainConfig) -> torch.device:
    if train_config.device != "auto":
        return torch.device(train_config.device)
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
    data_dir = data.layout_dir(train_config.layout)
    training = load_examples(data_dir / f"train_{model_name}.npy", device)
    run_name = f"model_{model_name}"
    if train_config.layout != data.DEFAULT_LAYOUT:
        run_name += f"_{train_config.layout}"
    if train_config.train_examples is not None:
        # The saved sample is already in random order, so a prefix is a random subset.
        training = training[: train_config.train_examples]
        run_name += f"_n{train_config.train_examples}"
    if train_config.label:
        run_name += f"_{train_config.label}"
    return training, run_name


def start_run(
    directory: Path, seed: int, train_config: TrainConfig, model_config: ModelConfig
) -> Run:
    """Create a freshly initialised model and optimiser, seeded for reproducibility."""
    torch.manual_seed(seed)
    device = resolve_device(train_config)
    model = Transformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    # Batches are drawn on the CPU because its generator state can be saved and restored.
    return Run(directory, model, optimizer, torch.Generator().manual_seed(seed))


def save_resume_state(run: Run) -> None:
    state = {
        "model": run.model.state_dict(),
        "optimizer": run.optimizer.state_dict(),
        "batch_generator": run.batch_generator.get_state(),
        "progress": asdict(run.progress),
    }
    torch.save(state, run.directory / RESUME_FILE)


def load_resume_state(run: Run, max_steps: int) -> None:
    """Restore a run in place. Raises if there is nothing to resume or nothing left to do."""
    resume_path = run.directory / RESUME_FILE
    if not resume_path.exists():
        raise FileNotFoundError(f"cannot resume: {resume_path} does not exist")
    state = torch.load(resume_path, map_location=next(run.model.parameters()).device)
    run.model.load_state_dict(state["model"])
    run.optimizer.load_state_dict(state["optimizer"])
    # The generator lives on the CPU, whatever device the model was loaded onto.
    run.batch_generator.set_state(state["batch_generator"].cpu())
    run.progress = Progress(**state["progress"])
    if run.progress.step >= max_steps:
        raise ValueError(
            f"cannot resume: run is at step {run.progress.step}, max_steps is {max_steps}"
        )


def record_checkpoint(run: Run, eval_sets: tuple[Tensor, Tensor], peak_loss: float) -> None:
    """Save the model, log its accuracy, and update the run's progress."""
    train_eval, heldout_eval = eval_sets
    progress = run.progress
    run.model.eval()
    record = {
        "step": progress.step,
        "train_accuracy": accuracy(run.model, train_eval),
        "heldout_accuracy": accuracy(run.model, heldout_eval),
        "peak_train_loss": peak_loss,
        "seconds": round(progress.seconds, 1),
    }
    run.model.train()
    save_checkpoint(run.directory, run.model, progress.step)
    with (run.directory / "metrics.jsonl").open("a") as metrics_file:
        metrics_file.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    is_solved = record["heldout_accuracy"] >= SOLVED_ACCURACY
    progress.solved_streak = progress.solved_streak + 1 if is_solved else 0
    progress.checkpoint_at = next_checkpoint_step(progress.step)
    save_resume_state(run)


def take_training_step(run: Run, batch: Tensor) -> Tensor:
    """Update the model on one batch and return that batch's loss."""
    logits = run.model(batch[:, : data.PROMPT_LENGTH])
    loss = F.cross_entropy(logits, batch[:, data.ANSWER_COLUMN])
    run.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    run.optimizer.step()
    return loss.detach()


def run_training_loop(
    run: Run, training: Tensor, heldout: Tensor, train_config: TrainConfig
) -> None:
    """Train until the task stays solved or max_steps is reached, checkpointing as it goes."""
    eval_sets = (eval_sample(training), eval_sample(heldout))
    progress, max_steps = run.progress, train_config.max_steps
    peak_loss = torch.zeros((), device=training.device)
    last_tick = time.time()
    while True:
        if progress.step >= min(progress.checkpoint_at, max_steps):
            progress.seconds += time.time() - last_tick
            record_checkpoint(run, eval_sets, float(peak_loss))
            peak_loss, last_tick = torch.zeros_like(peak_loss), time.time()
            if (
                progress.solved_streak >= SOLVED_CHECKPOINTS_BEFORE_STOP
                or progress.step >= max_steps
            ):
                return
        batch_rows = torch.randint(
            len(training), (train_config.batch_size,), generator=run.batch_generator
        )
        loss = take_training_step(run, training[batch_rows.to(training.device)])
        peak_loss = torch.maximum(peak_loss, loss)
        progress.step += 1


def train(
    model_name: str, train_config: TrainConfig, model_config: ModelConfig, resume: bool = False
) -> Path:
    """Train one model, writing checkpoints and metrics; return its run directory."""
    device = resolve_device(train_config)
    training, run_name = load_training_set(model_name, train_config, device)
    heldout = load_examples(data.layout_dir(train_config.layout) / "heldout.npy", device)
    run_dir = RUNS_DIR / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    run = start_run(run_dir, data.MODEL_SEEDS[model_name], train_config, model_config)
    if resume:
        load_resume_state(run, train_config.max_steps)
    else:
        (run_dir / "metrics.jsonl").write_text("")
    settings = {"train": asdict(train_config), "model": model_config.to_dict()}
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")

    run_training_loop(run, training, heldout, train_config)

    final = {
        "final_step": run.progress.step,
        "train_accuracy_full": accuracy(run.model.eval(), training),
        "heldout_accuracy_full": accuracy(run.model, heldout),
        "seconds": round(run.progress.seconds, 1),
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
    parser.add_argument("--label", default="", help="suffix for the run directory name")
    parser.add_argument("--resume", action="store_true", help="continue an existing run")
    parser.add_argument("--num-layers", type=int, default=ModelConfig.num_layers)
    parser.add_argument("--width", type=int, default=ModelConfig.width)
    parser.add_argument("--layout", default=data.DEFAULT_LAYOUT, choices=sorted(data.LAYOUTS))
    args = parser.parse_args()
    train_config = TrainConfig(
        max_steps=args.max_steps,
        train_examples=args.train_examples,
        device=args.device,
        label=args.label,
        layout=args.layout,
    )
    model_config = ModelConfig(num_layers=args.num_layers, width=args.width)
    train(args.model, train_config, model_config, resume=args.resume)


if __name__ == "__main__":
    main()
