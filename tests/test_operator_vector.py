import numpy as np
import torch

from src import chain, data, operator_vector, swap, vocab
from src.model import ModelConfig, Patch, Transformer
from src.rotation import fit_alignment


def _model(seed: int) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(ModelConfig()).eval()


def test_direction_translates_a_difference_of_states() -> None:
    torch.manual_seed(0)
    alignment = fit_alignment(torch.randn(100, 8) + 2.0, torch.randn(100, 8) - 1.0)
    first, second = torch.randn(5, 8), torch.randn(5, 8)
    expected = alignment(first) - alignment(second)
    assert torch.allclose(alignment.direction(first - second), expected, atol=1e-5)


def test_adding_the_embedding_layer_vector_equals_reading_not() -> None:
    model = _model(0)
    vectors = operator_vector.operator_vectors(model, np.arange(20))
    assert vectors.shape == (5, 128)
    base = torch.tensor([vocab.encode("108 ID AND 7 =")])
    wanted = torch.tensor([vocab.encode("108 NOT AND 7 =")])
    state = model.states_at(base, operator_vector.OPERATOR_COLUMN)[0]
    patch = Patch(0, operator_vector.OPERATOR_COLUMN, state + vectors[0])
    assert torch.allclose(model(base, patch), model(wanted), atol=1e-4)


def test_random_vectors_match_lengths_but_not_directions() -> None:
    vectors = torch.randn(5, 16)
    noise = operator_vector.random_like(vectors)
    assert torch.allclose(noise.norm(dim=-1), vectors.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(noise, vectors, atol=1e-2)


def test_chain_through_a_copy_of_the_target_matches_the_direct_swap() -> None:
    source, target = _model(0), _model(1)
    _, heldout = data.split_heldout(data.all_examples())
    numbers, kind = swap.split_numbers(), swap.swap_kinds("xu")["operator_seen"]
    pairs = swap.make_pairs(data.in_layout(heldout, "xu"), numbers["test"][:4], kind)
    openings = swap.fit_openings(numbers["fit"], kind)
    to_target = swap.fit_alignments((source, target), openings)
    identity = swap.fit_alignments((target, target), openings)
    chained = chain.chain_results((source, target, target), (to_target, identity), pairs, 1)
    direct = swap.swap_results((source, target), {"transfer": to_target}, pairs, 1)
    lookup = {(row["source_layer"], row["target_layer"]): row["transfer"] for row in direct}
    same_layer = [row for row in chained if row["middle_layer"] == row["target_layer"]]
    assert len(chained) == 125 and len(same_layer) == 25
    for row in same_layer:
        assert row["transfer"] == lookup[(row["source_layer"], row["target_layer"])]
