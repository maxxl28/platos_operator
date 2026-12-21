"""Pass a hidden state through a chain of models: A to B to C.

    .venv/bin/python -m src.chain --runs model_a_xu model_b_xu model_c_xu --vary operator_seen

The first model's state is rotated into the second model's space, and that
result is rotated again into the third model's space and pasted there. The second
model never runs on the source prompt: it is only a stop along the way. The
result is compared with rotating straight from the first model to the third.

Rotations are fit on the fit numbers, the three layers are chosen on the
validation numbers, and the result is reported on the test numbers.
"""

import argparse
import json

import numpy as np
import torch

from src import data, swap
from src.model import Patch, Transformer
from src.swap import Alignments, Pairs

Chain = tuple[Transformer, Transformer, Transformer]


@torch.no_grad()
def chain_results(
    models: Chain, hops: tuple[Alignments, Alignments], pairs: Pairs, position: int
) -> list[dict]:
    """The swap's hit rate for every choice of source, middle and target layer."""
    source, _, target = models
    first_hop, second_hop = hops
    states = source.states_at(swap.prompts(pairs.source), position)
    results = []
    for (source_layer, middle_layer), first in first_hop.items():
        in_middle = first(states[source_layer])
        for (from_layer, target_layer), second in second_hop.items():
            if from_layer != middle_layer:
                continue
            patch = Patch(target_layer, position, second(in_middle))
            layers = {"source_layer": source_layer, "middle_layer": middle_layer}
            layers["target_layer"] = target_layer
            results.append({**layers, "transfer": swap.hit_rate(target, pairs, patch)})
    return results


def run_chain(runs: tuple[str, str, str], vary: str) -> dict:
    """Compare the two-hop chain with the direct swap, on the same test pairs."""
    layout = swap.shared_layout(runs)
    first, middle, last = (swap.load_solved_model(run_name) for run_name in runs)
    heldout = np.load(data.layout_dir(layout) / "heldout.npy")
    numbers, kind = swap.split_numbers(), swap.swap_kinds(layout)[vary]
    openings = swap.fit_openings(numbers["fit"], kind)
    hops = (
        swap.fit_alignments((first, middle), openings),
        swap.fit_alignments((middle, last), openings),
    )
    direct = {"transfer": swap.fit_alignments((first, last), openings)}
    report: dict = {"runs": list(runs), "vary": vary}
    for split in ("validation", "test"):
        pairs = swap.keep_known(
            swap.make_pairs(heldout, numbers[split], kind), (first, middle, last)
        )
        report[split] = {
            "pairs": len(pairs),
            "chain": chain_results((first, middle, last), hops, pairs, kind.swap_position),
            "direct": swap.swap_results((first, last), direct, pairs, kind.swap_position),
        }
    for route in ("chain", "direct"):
        best = swap.best_row(report["validation"][route], "transfer")
        report[f"test_{route}"] = report["test"][route][best]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, nargs=3, help="three run directory names")
    parser.add_argument(
        "--vary", required=True, choices=sorted(swap.swap_kinds(data.DEFAULT_LAYOUT))
    )
    args = parser.parse_args()
    report = run_chain(tuple(args.runs), args.vary)
    swap.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = swap.RESULTS_DIR / f"chain_{'_to_'.join(args.runs)}_{args.vary}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("test_chain", "test_direct")}, indent=2))


if __name__ == "__main__":
    main()
