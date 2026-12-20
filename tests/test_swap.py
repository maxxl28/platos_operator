import numpy as np
import torch

from src import data, swap, vocab
from src.model import ModelConfig, Patch, Transformer
from src.rotation import fit_alignment, with_random_rotation


def _random_rotation(width: int) -> torch.Tensor:
    rotation, _ = torch.linalg.qr(torch.randn(width, width, dtype=torch.float64))
    return rotation


def test_fit_recovers_a_known_rotation_shift_and_scale() -> None:
    torch.manual_seed(0)
    source = torch.randn(200, 16, dtype=torch.float64) + 3.0
    rotation = _random_rotation(16)
    target = 5.0 + 2.5 * (source - source.mean(dim=0)) @ rotation
    alignment = fit_alignment(source, target)
    assert torch.allclose(alignment.rotation, rotation, atol=1e-8)
    assert abs(alignment.scale - 2.5) < 1e-8
    assert torch.allclose(alignment(source), target, atol=1e-8)


def test_fit_works_between_different_widths() -> None:
    torch.manual_seed(0)
    source = torch.randn(200, 8, dtype=torch.float64)
    rotation = _random_rotation(16)[:8]
    target = 1.0 + 0.5 * (source - source.mean(dim=0)) @ rotation
    alignment = fit_alignment(source, target)
    assert alignment.rotation.shape == (8, 16)
    assert torch.allclose(alignment(source), target, atol=1e-8)
    narrowing = fit_alignment(target, source)
    assert torch.allclose(narrowing(target), source, atol=1e-8)
    assert with_random_rotation(narrowing, seed=0).rotation.shape == (16, 8)


def test_random_rotation_is_a_rotation_but_not_the_fitted_one() -> None:
    torch.manual_seed(0)
    alignment = fit_alignment(torch.randn(50, 8), torch.randn(50, 8))
    control = with_random_rotation(alignment, seed=0)
    identity = torch.eye(8, dtype=torch.float64)
    assert torch.allclose(control.rotation @ control.rotation.T, identity, atol=1e-8)
    assert not torch.allclose(control.rotation, alignment.rotation, atol=1e-3)


def test_patching_a_models_own_state_changes_nothing() -> None:
    torch.manual_seed(0)
    model = Transformer(ModelConfig()).eval()
    tokens = torch.tensor([vocab.encode("NOT 193 AND 111 ="), vocab.encode("ID 0 OR 255 =")])
    states = model.states_at(tokens, position=1)
    assert states.shape == (5, 2, 128)
    for layer in range(5):
        patched = model(tokens, Patch(layer, 1, states[layer]))
        assert torch.allclose(patched, model(tokens), atol=1e-5)


def test_patching_the_embedding_equals_changing_the_token() -> None:
    torch.manual_seed(0)
    model = Transformer(ModelConfig()).eval()
    base = torch.tensor([vocab.encode("NOT 193 AND 111 =")])
    source = torch.tensor([vocab.encode("NOT 7 AND 111 =")])
    patch = Patch(0, 1, model.states_at(source, position=1)[0])
    assert torch.allclose(model(base, patch), model(source), atol=1e-5)
    assert not torch.allclose(model(base), model(source), atol=1e-5)


def test_number_splits_are_disjoint_and_cover_every_number() -> None:
    parts = swap.split_numbers()
    assert {name: len(part) for name, part in parts.items()} == swap.NUMBER_SPLIT
    assert sorted(np.concatenate(list(parts.values())).tolist()) == list(range(256))


def test_pairs_differ_only_in_the_varied_token() -> None:
    _, heldout = data.split_heldout(data.all_examples())
    numbers = swap.split_numbers()["test"]
    kinds = [(layout, kind) for layout in data.LAYOUTS for kind in swap.swap_kinds(layout).values()]
    for layout, kind in kinds:
        pairs = swap.make_pairs(data.in_layout(heldout, layout), numbers, kind)
        differs = pairs.source[:, :4] != pairs.base[:, :4]
        assert len(pairs) > 500
        assert differs[:, kind.varied_column].all() and differs.sum() == len(pairs)
        assert np.isin(pairs.source[:, kind.number_column].numpy(), numbers).all()
        if kind.unseen_token is not None:
            assert (pairs.source[:, kind.varied_column] == kind.unseen_token).all()


def test_fit_openings_never_contain_the_unseen_token() -> None:
    numbers = swap.split_numbers()["fit"]
    expected = {
        ("ux", "number"): 800,
        ("ux", "operator"): 600,
        ("ux", "binary"): 2400,
        ("ux", "binary_unseen"): 1600,
        ("xu", "number"): 200,
        ("xu", "operator"): 600,
        ("xu", "operator_seen"): 800,
    }
    for (layout, name), count in expected.items():
        kind = swap.swap_kinds(layout)[name]
        openings = swap.fit_openings(numbers, kind)
        assert openings.shape == (count, kind.fit_position + 1)
        assert len(np.unique(openings.numpy(), axis=0)) == count
        assert not (openings == (kind.unseen_token or -1)).any()


def test_operator_means_keep_the_rotation_and_never_use_not() -> None:
    torch.manual_seed(0)
    models = (Transformer(ModelConfig()).eval(), Transformer(ModelConfig()).eval())
    fitted = swap.fit_alignments(
        models, swap.fit_openings(np.arange(40), swap.swap_kinds("ux")["operator_token"])
    )
    moved = swap.with_operator_means(fitted, models)
    others = torch.tensor([[256], [258], [259]])
    expected = models[1].states_at(others, 0).double().mean(dim=1)
    for layers, alignment in moved.items():
        assert torch.equal(alignment.rotation, fitted[layers].rotation)
        assert torch.allclose(alignment.target_mean, expected[layers[1]])
