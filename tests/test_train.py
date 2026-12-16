import json
from itertools import pairwise

import pytest
import torch

from src import data
from src import train as train_module
from src.model import ModelConfig
from src.train import CHECKPOINT_MAX_GAP, TrainConfig, next_checkpoint_step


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


def _tiny_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(train_module, "RUNS_DIR", tmp_path / "runs")
    data.write_datasets(tmp_path / "data")
    return ModelConfig(num_layers=1, width=16, num_heads=2)


def _final_weights(run_dir):
    return torch.load(run_dir / train_module.RESUME_FILE)["model"]


def test_resumed_run_matches_an_uninterrupted_run(tmp_path, monkeypatch) -> None:
    model_config = _tiny_setup(tmp_path, monkeypatch)

    def config(max_steps: int, label: str) -> TrainConfig:
        return TrainConfig(batch_size=64, max_steps=max_steps, device="cpu", label=label)

    straight = train_module.train("a", config(40, "straight"), model_config)
    train_module.train("a", config(20, "split"), model_config)
    resumed = train_module.train("a", config(40, "split"), model_config, resume=True)

    for name, weights in _final_weights(straight).items():
        assert torch.equal(weights, _final_weights(resumed)[name]), name
    steps = [
        json.loads(line)["step"] for line in (resumed / "metrics.jsonl").read_text().splitlines()
    ]
    assert steps == sorted(set(steps)) and steps[-1] == 40


def test_resume_refuses_a_run_already_at_its_step_limit(tmp_path, monkeypatch) -> None:
    model_config = _tiny_setup(tmp_path, monkeypatch)
    config = TrainConfig(batch_size=64, max_steps=10, device="cpu")
    train_module.train("a", config, model_config)
    with pytest.raises(ValueError, match="max_steps is 10"):
        train_module.train("a", config, model_config, resume=True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the Apple GPU")
def test_run_on_the_gpu_can_be_resumed(tmp_path, monkeypatch) -> None:
    model_config = _tiny_setup(tmp_path, monkeypatch)
    train_module.train("a", TrainConfig(batch_size=64, max_steps=10, device="mps"), model_config)
    longer = TrainConfig(batch_size=64, max_steps=20, device="mps")
    resumed = train_module.train("a", longer, model_config, resume=True)
    assert json.loads((resumed / "final.json").read_text())["final_step"] == 20
