"""Move a hidden state from one model into another through a fitted rotation.

    .venv/bin/python -m src.swap --source model_a --target model_b --vary number

The source model reads a "source" prompt; its state at the first number is rotated
into the target model's space and pasted into the target model while it reads a
"base" prompt. The two prompts differ in one token only: the first number
(--vary number) or the unary operator, where the source prompt always says NOT
and the rotation is fit without ever seeing NOT. For the operator the state can be
swapped at the number (--vary operator) or at the operator token itself
(--vary operator_token). Only four states exist at the operator token, too few to
fit a rotation, so that swap borrows the rotation fit at the number.

The binary operator is swapped at its own token, where thousands of states exist
because the token has two tokens before it: with every operator in the fit
(--vary binary), or with XOR never shown to the fit and always in the source
prompt (--vary binary_unseen).

Runs trained on the "xu" layout (`x u b y =`) have the unary operator as the
second token, so --vary operator pastes at the operator itself, with a rotation
fit at that position; --vary operator_seen does the same with NOT in the fit. The swap works
if the target model then gives the source prompt's answer.

Every prompt scored here comes from the held-out pool no model trained on. The
rotation is fit on one set of numbers, a layer is chosen on a second, and the
result is reported on a third.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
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
BINARY_COLUMN = 2
PROMPT_COLUMNS = 4
OPENING_END = 1
NOT_TOKEN = vocab.TOKEN_IDS["NOT"]
XOR_TOKEN = vocab.TOKEN_IDS["XOR"]


@dataclass(frozen=True)
class SwapKind:
    """One kind of swap: which token differs, and where states are fit and pasted.

    `unseen_token`, if set, is never shown to the rotation fit and is always the
    varied token of the source prompt.
    """

    number_column: int
    varied_column: int
    swap_position: int
    fit_position: int
    unseen_token: int | None = None


def swap_kinds(layout: str) -> dict[str, SwapKind]:
    """The kinds of swap available for prompts in the given layout.

    "operator" pastes at the second token. In the "ux" layout that is the number,
    which leaves the operator token saying something else; in "xu" it is the
    operator itself. "operator_token" pastes at the operator with the rotation fit
    at the second token, which only differs from "operator" in the "ux" layout.
    """
    operator, number = data.LAYOUTS[layout]
    return {
        "number": SwapKind(number, number, number, number),
        "operator": SwapKind(number, operator, OPENING_END, OPENING_END, NOT_TOKEN),
        "operator_seen": SwapKind(number, operator, OPENING_END, OPENING_END),
        "operator_token": SwapKind(number, operator, operator, OPENING_END, NOT_TOKEN),
        "binary": SwapKind(number, BINARY_COLUMN, BINARY_COLUMN, BINARY_COLUMN),
        "binary_unseen": SwapKind(number, BINARY_COLUMN, BINARY_COLUMN, BINARY_COLUMN, XOR_TOKEN),
    }


RESULTS_DIR = RUNS_DIR / "swaps"

Models = tuple[Transformer, Transformer]
LayerPair = tuple[int, int]
Alignments = dict[LayerPair, Alignment]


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


def run_layout(run_name: str) -> str:
    """The token order a run was trained on."""
    settings = json.loads((RUNS_DIR / run_name / "config.json").read_text())
    return settings["train"].get("layout", data.DEFAULT_LAYOUT)


def shared_layout(run_names: Sequence[str]) -> str:
    """The token order all the given runs were trained on; raises if they differ."""
    layouts = {run_layout(run_name) for run_name in run_names}
    if len(layouts) != 1:
        raise ValueError(f"runs were trained on different token orders: {sorted(layouts)}")
    return layouts.pop()


def fit_openings(numbers: np.ndarray, kind: SwapKind) -> Tensor:
    """Every opening up to the fit position over the given numbers, without the unseen token."""
    unary = np.arange(len(vocab.UNARY_OPS)) + vocab.UNARY_BASE
    binary = np.arange(len(vocab.BINARY_OPS)) + vocab.BINARY_BASE
    grid = np.stack(np.meshgrid(unary, numbers, binary, indexing="ij"), axis=-1).reshape(-1, 3)
    if kind.number_column == 0:
        grid = grid[:, [1, 0, 2]]
    openings = np.unique(grid[:, : kind.fit_position + 1], axis=0)
    seen = openings[:, kind.varied_column] != kind.unseen_token
    return torch.from_numpy(openings[seen].astype(np.int64))


def make_pairs(heldout: np.ndarray, numbers: np.ndarray, kind: SwapKind) -> Pairs:
    """Pair held-out rows that differ only in the varied token."""
    rows = heldout[np.isin(heldout[:, kind.number_column], numbers)].astype(np.int64)
    fixed = [column for column in range(PROMPT_COLUMNS) if column != kind.varied_column]
    keys = rows[:, fixed] @ (vocab.VOCAB_SIZE ** np.arange(len(fixed)))
    order = np.argsort(keys, kind="stable")
    rows, keys = rows[order], keys[order]
    _, starts, counts = np.unique(keys, return_index=True, return_counts=True)
    group_start, group_size = np.repeat(starts, counts), np.repeat(counts, counts)
    # Each row is paired with the next row of its group, wrapping round at the end.
    partner = group_start + (np.arange(len(rows)) - group_start + 1) % group_size
    keep = group_size > 1
    if kind.unseen_token is not None:
        keep &= rows[:, kind.varied_column] == kind.unseen_token
    return Pairs(torch.from_numpy(rows[keep]), torch.from_numpy(rows[partner[keep]]))


def prompts(rows: Tensor) -> Tensor:
    return rows[:, : data.PROMPT_LENGTH]


@torch.no_grad()
def keep_known(pairs: Pairs, models: Sequence[Transformer]) -> Pairs:
    """Keep the pairs where every model answers both prompts correctly on its own."""
    known = torch.ones(len(pairs), dtype=torch.bool)
    for model in models:
        for rows in (pairs.source, pairs.base):
            known &= model(prompts(rows)).argmax(dim=-1) == rows[:, data.ANSWER_COLUMN]
    return Pairs(pairs.source[known], pairs.base[known])


@torch.no_grad()
def fit_alignments(models: Models, openings: Tensor) -> Alignments:
    """One alignment for every (source layer, target layer) pair.

    Models of different depths have no matching layer numbers, so every pair is tried.
    """
    source_states, target_states = (
        model.states_at(openings, openings.shape[1] - 1) for model in models
    )
    return {
        (source_layer, target_layer): fit_alignment(source, target)
        for source_layer, source in enumerate(source_states)
        for target_layer, target in enumerate(target_states)
    }


@torch.no_grad()
def with_operator_means(alignments: Alignments, models: Models) -> Alignments:
    """The same rotations and scales, centred on each model's operator-token states.

    States at the operator token sit around a different average from states at the
    number. The averages here are taken over the operators other than NOT.
    """
    unary = torch.arange(len(vocab.UNARY_OPS)) + vocab.UNARY_BASE
    operators = unary[unary != NOT_TOKEN].unsqueeze(1)
    source_means, target_means = (
        model.states_at(operators, 0).double().mean(dim=1) for model in models
    )
    return {
        (source_layer, target_layer): replace(
            alignment,
            source_mean=source_means[source_layer],
            target_mean=target_means[target_layer],
        )
        for (source_layer, target_layer), alignment in alignments.items()
    }


def hit_rate(model: Transformer, pairs: Pairs, patch: Patch | None) -> float:
    """How often the model, reading the base prompt, gives the source prompt's answer."""
    predicted = model(prompts(pairs.base), patch).argmax(dim=-1)
    return float((predicted == pairs.source[:, data.ANSWER_COLUMN]).float().mean())


@torch.no_grad()
def swap_results(
    models: Models, variants: dict[str, Alignments], pairs: Pairs, position: int
) -> list[dict]:
    """For each layer pair: each variant's hit rate, and the controls to compare it with."""
    source_model, target_model = models
    source_states = source_model.states_at(prompts(pairs.source), position)
    own_states = target_model.states_at(prompts(pairs.source), position)
    no_swap = hit_rate(target_model, pairs, None)
    self_swap = [
        hit_rate(target_model, pairs, Patch(layer, position, states))
        for layer, states in enumerate(own_states)
    ]
    results = []
    for source_layer, target_layer in variants["transfer"]:
        layers = (source_layer, target_layer)
        mappings = {name: alignments[layers] for name, alignments in variants.items()}
        mappings["random_rotation"] = with_random_rotation(
            mappings["transfer"], RANDOM_ROTATION_SEED
        )
        row = {
            name: hit_rate(
                target_model,
                pairs,
                Patch(target_layer, position, mapping(source_states[source_layer])),
            )
            for name, mapping in mappings.items()
        }
        row |= {"self_swap": self_swap[target_layer], "no_swap": no_swap}
        results.append({"source_layer": source_layer, "target_layer": target_layer, **row})
    return results


def run_swap(source_run: str, target_run: str, vary: str) -> dict:
    """Fit on the fit numbers, choose layers on validation, report them on test."""
    models = (load_solved_model(source_run), load_solved_model(target_run))
    layout = shared_layout((source_run, target_run))
    heldout = np.load(data.layout_dir(layout) / "heldout.npy")
    numbers, kind = split_numbers(), swap_kinds(layout)[vary]
    variants = {"transfer": fit_alignments(models, fit_openings(numbers["fit"], kind))}
    if kind.swap_position != kind.fit_position:
        variants["transfer_operator_means"] = with_operator_means(variants["transfer"], models)
    report: dict = {"source": source_run, "target": target_run, "vary": vary}
    for split in ("validation", "test"):
        pairs = keep_known(make_pairs(heldout, numbers[split], kind), models)
        layers = swap_results(models, variants, pairs, kind.swap_position)
        report[split] = {"pairs": len(pairs), "layers": layers}
    report["test_at_chosen_layers"] = {
        name: report["test"]["layers"][best_row(report["validation"]["layers"], name)]
        for name in variants
    }
    return report


def best_row(rows: list[dict], name: str) -> int:
    """Index of the layer pair where the named variant scores highest."""
    return max(range(len(rows)), key=lambda index: rows[index][name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="run directory name, e.g. model_a")
    parser.add_argument("--target", required=True)
    parser.add_argument("--vary", required=True, choices=sorted(swap_kinds(data.DEFAULT_LAYOUT)))
    args = parser.parse_args()
    report = run_swap(args.source, args.target, args.vary)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path: Path = RESULTS_DIR / f"{args.source}_to_{args.target}_{args.vary}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
