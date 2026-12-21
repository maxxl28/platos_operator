"""Move a single "NOT" vector from one model to another and add it there.

    .venv/bin/python -m src.operator_vector --source model_a_xu --target model_b_xu

The vector is the source model's average state at the operator over `x NOT` minus
its average over `x ID`, so the numbers cancel and only the operator is left. It
is rotated and scaled into the target model's space and added to the target's
state while it reads `x ID ...`. Nothing is overwritten. It works if the target
then answers `x NOT ...`.

The vector and the rotation come from the fit numbers; layers are chosen on the
validation numbers and the result is reported on the test numbers. Runs must be
trained on the "xu" layout, where the operator has a number before it.
"""

import argparse
import json

import numpy as np
import torch
from torch import Tensor

from src import data, swap, vocab
from src.model import Patch, Transformer
from src.swap import Alignments, Models, Pairs

LAYOUT = "xu"
OPERATOR_COLUMN = data.LAYOUTS[LAYOUT][0]
ID_TOKEN = vocab.TOKEN_IDS["ID"]
RANDOM_VECTOR_SEED = 0


@torch.no_grad()
def operator_vectors(model: Transformer, numbers: np.ndarray) -> Tensor:
    """NOT minus ID at the operator, averaged over numbers: (num_layers + 1, width)."""
    means = []
    for token in (swap.NOT_TOKEN, ID_TOKEN):
        openings = torch.tensor([[int(number), token] for number in numbers])
        means.append(model.states_at(openings, OPERATOR_COLUMN).mean(dim=1))
    return means[0] - means[1]


def id_to_not_pairs(heldout: np.ndarray, numbers: np.ndarray, models: Models) -> Pairs:
    """Pairs whose base prompt says ID and whose source prompt says NOT."""
    pairs = swap.make_pairs(heldout, numbers, swap.swap_kinds(LAYOUT)["operator"])
    from_id = pairs.base[:, OPERATOR_COLUMN] == ID_TOKEN
    return swap.keep_known(Pairs(pairs.source[from_id], pairs.base[from_id]), models)


def random_like(vectors: Tensor) -> Tensor:
    """Random directions with the same lengths as the given vectors: a control."""
    generator = torch.Generator().manual_seed(RANDOM_VECTOR_SEED)
    noise = torch.randn(vectors.shape, generator=generator)
    return noise / noise.norm(dim=-1, keepdim=True) * vectors.norm(dim=-1, keepdim=True)


@torch.no_grad()
def vector_results(
    models: Models, alignments: Alignments, vectors: tuple[Tensor, Tensor], pairs: Pairs
) -> list[dict]:
    """For each layer pair: how often adding each vector makes the target answer NOT."""
    target, (source_vectors, own_vectors) = models[1], vectors
    base_states = target.states_at(swap.prompts(pairs.base), OPERATOR_COLUMN)

    def hit(layer: int, shift: Tensor) -> float:
        return swap.hit_rate(
            target, pairs, Patch(layer, OPERATOR_COLUMN, base_states[layer] + shift)
        )

    controls = [
        {"own_vector": hit(layer, own), "random_vector": hit(layer, noise)}
        for layer, (own, noise) in enumerate(
            zip(own_vectors, random_like(own_vectors), strict=True)
        )
    ]
    no_change = swap.hit_rate(target, pairs, None)
    return [
        {
            "source_layer": source_layer,
            "target_layer": target_layer,
            "transfer": hit(target_layer, alignment.direction(source_vectors[source_layer])),
            **controls[target_layer],
            "no_change": no_change,
        }
        for (source_layer, target_layer), alignment in alignments.items()
    ]


def run_operator_vector(source_run: str, target_run: str) -> dict:
    """Build and fit on the fit numbers, choose layers on validation, report them on test."""
    if swap.shared_layout((source_run, target_run)) != LAYOUT:
        raise ValueError(f"the operator vector needs runs trained on the {LAYOUT!r} layout")
    models = (swap.load_solved_model(source_run), swap.load_solved_model(target_run))
    heldout = np.load(data.layout_dir(LAYOUT) / "heldout.npy")
    numbers, kind = swap.split_numbers(), swap.swap_kinds(LAYOUT)["operator_seen"]
    alignments = swap.fit_alignments(models, swap.fit_openings(numbers["fit"], kind))
    vectors = (
        operator_vectors(models[0], numbers["fit"]),
        operator_vectors(models[1], numbers["fit"]),
    )
    report: dict = {"source": source_run, "target": target_run}
    for split in ("validation", "test"):
        pairs = id_to_not_pairs(heldout, numbers[split], models)
        layers = vector_results(models, alignments, vectors, pairs)
        report[split] = {"pairs": len(pairs), "layers": layers}
    best = swap.best_row(report["validation"]["layers"], "transfer")
    report["test_at_chosen_layers"] = report["test"]["layers"][best]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="run directory name, e.g. model_a_xu")
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    report = run_operator_vector(args.source, args.target)
    swap.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = swap.RESULTS_DIR / f"{args.source}_to_{args.target}_not_vector.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["test_at_chosen_layers"], indent=2))


if __name__ == "__main__":
    main()
