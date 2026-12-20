"""Synthetic data: every prompt of the form `u x b y =` and its answer.

`u x b y =` means "apply unary op u to x, then combine with y using binary op b".
One shared held-out pool is set aside that no model trains on; each model then
draws its own training sample from the rest.

A second layout, "xu", writes the same examples as `x u b y =` (number first, then
the unary op). There the unary op has a token before it, so its hidden state takes
many different values and a rotation can be fit at its position.

Run as a script to write the datasets to disk:
    .venv/bin/python -m src.data
"""

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src import vocab

PROMPT_LENGTH = 5
ANSWER_COLUMN = PROMPT_LENGTH
FIRST_NUMBER_COLUMN = 1

HELDOUT_FRACTION = 0.2
TRAIN_FRACTION_OF_POOL = 0.5
HELDOUT_SEED = 0
MODEL_SEEDS: dict[str, int] = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6}

DATA_DIR = Path("data")
DEFAULT_LAYOUT = "ux"
# For each layout: the column of the unary operator and of the first number.
LAYOUTS: dict[str, tuple[int, int]] = {"ux": (0, 1), "xu": (1, 0)}

Rows = NDArray[np.int16]


def all_examples() -> Rows:
    """Every possible example, one per row: [u, x, b, y, =, answer] as token ids."""
    unary, first, binary, second = (
        axis.ravel()
        for axis in np.meshgrid(
            np.arange(len(vocab.UNARY_OPS)),
            np.arange(vocab.NUM_VALUES),
            np.arange(len(vocab.BINARY_OPS)),
            np.arange(vocab.NUM_VALUES),
            indexing="ij",
        )
    )
    answer = vocab.apply_binary(binary, vocab.apply_unary(unary, first), second)
    columns = (
        unary + vocab.UNARY_BASE,
        first,
        binary + vocab.BINARY_BASE,
        second,
        np.full_like(first, vocab.EQUALS_ID),
        answer,
    )
    return np.stack(columns, axis=1).astype(np.int16)


def in_layout(examples: Rows, layout: str) -> Rows:
    """Reorder rows of [u, x, ...] so the operator and number sit where the layout puts them."""
    operator_column, number_column = LAYOUTS[layout]
    reordered = examples.copy()
    reordered[:, operator_column], reordered[:, number_column] = examples[:, 0], examples[:, 1]
    return reordered


def layout_dir(layout: str) -> Path:
    return DATA_DIR if layout == DEFAULT_LAYOUT else DATA_DIR / layout


def split_heldout(examples: Rows) -> tuple[Rows, Rows]:
    """Split into (training pool, held-out pool). The split is the same every call."""
    order = np.random.default_rng(HELDOUT_SEED).permutation(len(examples))
    heldout_size = round(len(examples) * HELDOUT_FRACTION)
    return examples[order[heldout_size:]], examples[order[:heldout_size]]


def sample_training(pool: Rows, seed: int) -> Rows:
    """Draw one model's training sample from the training pool."""
    sample_size = round(len(pool) * TRAIN_FRACTION_OF_POOL)
    chosen = np.random.default_rng(seed).choice(len(pool), sample_size, replace=False)
    return pool[chosen]


def write_datasets(data_dir: Path = DATA_DIR, layout: str = DEFAULT_LAYOUT) -> dict[str, int]:
    """Write the held-out pool and each model's training sample; return row counts.

    Every layout gets the same examples in the same split; only the token order differs.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    pool, heldout = (in_layout(rows, layout) for rows in split_heldout(all_examples()))
    np.save(data_dir / "heldout.npy", heldout)
    counts = {"heldout": len(heldout), "training_pool": len(pool)}
    for name, seed in MODEL_SEEDS.items():
        training = sample_training(pool, seed)
        np.save(data_dir / f"train_{name}.npy", training)
        counts[f"train_{name}"] = len(training)
    (data_dir / "manifest.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts


if __name__ == "__main__":
    for layout_name in LAYOUTS:
        print(layout_name, json.dumps(write_datasets(layout_dir(layout_name), layout_name)))
