from itertools import pairwise

from src.train import CHECKPOINT_MAX_GAP, next_checkpoint_step


def _schedule(last_step: int) -> list[int]:
    steps = [0]
    while steps[-1] < last_step:
        steps.append(next_checkpoint_step(steps[-1]))
    return steps


def test_checkpoints_always_move_forward() -> None:
    steps = _schedule(5_000)
    assert all(later > earlier for earlier, later in pairwise(steps))


def test_checkpoints_are_never_further_apart_than_the_cap() -> None:
    steps = _schedule(20_000)
    assert max(later - earlier for earlier, later in pairwise(steps)) == CHECKPOINT_MAX_GAP


def test_early_checkpoints_are_dense_enough_to_resolve_fast_learning() -> None:
    steps = _schedule(500)
    assert sum(1 for step in steps if 100 <= step <= 450) >= 8
