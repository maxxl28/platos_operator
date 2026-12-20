"""Move a hidden state from one model into another through a fitted rotation.

    .venv/bin/python -m src.swap --source model_a --target model_b --vary number

The source model reads a "source" prompt; its state at the first number is rotated
into the target model's space and pasted into the target model while it reads a
"base" prompt. The two prompts differ in one token only: the first number
(--vary number) or the unary operator (--vary operator, where the source prompt
always says NOT and the rotation is fit without ever seeing NOT). The swap works
if the target model then gives the source prompt's answer.

Every prompt scored here comes from the held-out pool no model trained on. The
rotation is fit on one set of numbers, a layer is chosen on a second, and the
result is reported on a third.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from src import data, vocab
from src.model import ModelConfig, Patch, Transformer
from src.rotation import Alignment, fit_alignment, with_random_rotation
from src.train import RUNS_DIR, SOLVED_ACCURACY

NUMBER_SPLIT = {"fit": 200, "validation": 28, "test": 28}
SPLIT_SEED = 0
RANDOM_ROTATION_SEED = 0
SWAP_POSITION = data.FIRST_NUMBER_COLUMN
VARIED_COLUMN = {"number": 1, "operator": 0}
PROMPT_COLUMNS = 4
NOT_TOKEN = vocab.TOKEN_IDS["NOT"]
RESULTS_DIR = RUNS_DIR / "swaps"

Models = tuple[Transformer, Transformer]
LayerPair = tuple[int, int]


@dataclass(frozen=True)
class Pairs:
    """Rows of [u, x, b, y, =, answer]. The source row's state is moved into the base row."""

    source: Tensor
    base: Tensor

    def __len__(self) -> int:
        return len(self.source)


def split_numbers() -> dict[str, np.ndarray]:
    """Divide 0-255 into numbers for fitting, choosing a layer, and the final test."""
    order = np.random.default_rng(SPLIT_SEED).permutation(vocab.NUM_VALUES)
    bounds = np.cumsum(list(NUMBER_SPLIT.values()))[:-1]
    return dict(zip(NUMBER_SPLIT, np.split(order, bounds), strict=True))


def load_solved_model(run_name: str) -> Transformer:
    """Load a run's latest checkpoint that solves the task, skipping collapsed ones."""
    run_dir = RUNS_DIR / run_name
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    solved = [
        record["step"]
        for record in map(json.loads, lines)
        if min(record["train_accuracy"], record["heldout_accuracy"]) >= SOLVED_ACCURACY
    ]
    if not solved:
        raise ValueError(f"{run_name} has no checkpoint that solves the task")
    path = run_dir / "checkpoints" / f"step_{solved[-1]:07d}.pt"
    payload = torch.load(path, map_location="cpu")
    model = Transformer(ModelConfig(**payload["config"]))
    model.load_state_dict(payload["state"])
    return model.eval()


def fit_openings(numbers: np.ndarray, vary: str) -> Tensor:
    """Every `u x` opening over the given numbers; without NOT for the operator swap."""
    unary = np.arange(len(vocab.UNARY_OPS)) + vocab.UNARY_BASE
    if vary == "operator":
        unary = unary[unary != NOT_TOKEN]
    grid = np.stack(np.meshgrid(unary, numbers, indexing="ij"), axis=-1).reshape(-1, 2)
    return torch.from_numpy(grid.astype(np.int64))


def make_pairs(heldout: np.ndarray, numbers: np.ndarray, vary: str) -> Pairs:
    """Pair held-out rows that differ only in the varied token."""
    rows = heldout[np.isin(heldout[:, data.FIRST_NUMBER_COLUMN], numbers)].astype(np.int64)
    fixed = [column for column in range(PROMPT_COLUMNS) if column != VARIED_COLUMN[vary]]
    keys = rows[:, fixed] @ (vocab.VOCAB_SIZE ** np.arange(len(fixed)))
    order = np.argsort(keys, kind="stable")
    rows, keys = rows[order], keys[order]
    _, starts, counts = np.unique(keys, return_index=True, return_counts=True)
    group_start, group_size = np.repeat(starts, counts), np.repeat(counts, counts)
    # Each row is paired with the next row of its group, wrapping round at the end.
    partner = group_start + (np.arange(len(rows)) - group_start + 1) % group_size
    keep = group_size > 1
    if vary == "operator":
        keep &= rows[:, 0] == NOT_TOKEN
    return Pairs(torch.from_numpy(rows[keep]), torch.from_numpy(rows[partner[keep]]))


def prompts(rows: Tensor) -> Tensor:
    return rows[:, : data.PROMPT_LENGTH]


@torch.no_grad()
def keep_known(pairs: Pairs, models: Models) -> Pairs:
    """Keep the pairs where both models answer both prompts correctly on their own."""
    known = torch.ones(len(pairs), dtype=torch.bool)
    for model in models:
        for rows in (pairs.source, pairs.base):
            known &= model(prompts(rows)).argmax(dim=-1) == rows[:, data.ANSWER_COLUMN]
    return Pairs(pairs.source[known], pairs.base[known])


@torch.no_grad()
def fit_alignments(models: Models, openings: Tensor) -> dict[LayerPair, Alignment]:
    """One alignment for every (source layer, target layer) pair.

    Models of different depths have no matching layer numbers, so every pair is tried.
    """
    source_states, target_states = (model.states_at(openings, SWAP_POSITION) for model in models)
    return {
        (source_layer, target_layer): fit_alignment(source, target)
        for source_layer, source in enumerate(source_states)
        for target_layer, target in enumerate(target_states)
    }


def hit_rate(model: Transformer, pairs: Pairs, patch: Patch | None) -> float:
    """How often the model, reading the base prompt, gives the source prompt's answer."""
    predicted = model(prompts(pairs.base), patch).argmax(dim=-1)
    return float((predicted == pairs.source[:, data.ANSWER_COLUMN]).float().mean())


@torch.no_grad()
def swap_results(
    models: Models, alignments: dict[LayerPair, Alignment], pairs: Pairs
) -> list[dict]:
    """For each layer pair: the swap's hit rate, and the controls to compare it with."""
    source_model, target_model = models
    source_states = source_model.states_at(prompts(pairs.source), SWAP_POSITION)
    own_states = target_model.states_at(prompts(pairs.source), SWAP_POSITION)
    no_swap = hit_rate(target_model, pairs, None)
    self_swap = [
        hit_rate(target_model, pairs, Patch(layer, SWAP_POSITION, states))
        for layer, states in enumerate(own_states)
    ]
    results = []
    for (source_layer, target_layer), alignment in alignments.items():
        shuffled = with_random_rotation(alignment, RANDOM_ROTATION_SEED)
        row = {
            name: hit_rate(
                target_model,
                pairs,
                Patch(target_layer, SWAP_POSITION, mapping(source_states[source_layer])),
            )
            for name, mapping in (("transfer", alignment), ("random_rotation", shuffled))
        }
        layers = {"source_layer": source_layer, "target_layer": target_layer}
        results.append({**layers, **row, "self_swap": self_swap[target_layer], "no_swap": no_swap})
    return results


def run_swap(source_run: str, target_run: str, vary: str) -> dict:
    """Fit on the fit numbers, choose a layer on validation, report it on test."""
    models = (load_solved_model(source_run), load_solved_model(target_run))
    heldout = np.load(data.DATA_DIR / "heldout.npy")
    numbers = split_numbers()
    alignments = fit_alignments(models, fit_openings(numbers["fit"], vary))
    report: dict = {"source": source_run, "target": target_run, "vary": vary}
    for split in ("validation", "test"):
        pairs = keep_known(make_pairs(heldout, numbers[split], vary), models)
        report[split] = {"pairs": len(pairs), "layers": swap_results(models, alignments, pairs)}
    validation_rows = report["validation"]["layers"]
    best = max(range(len(validation_rows)), key=lambda index: validation_rows[index]["transfer"])
    report["test_at_chosen_layers"] = report["test"]["layers"][best]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="run directory name, e.g. model_a")
    parser.add_argument("--target", required=True)
    parser.add_argument("--vary", required=True, choices=sorted(VARIED_COLUMN))
    args = parser.parse_args()
    report = run_swap(args.source, args.target, args.vary)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path: Path = RESULTS_DIR / f"{args.source}_to_{args.target}_{args.vary}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
