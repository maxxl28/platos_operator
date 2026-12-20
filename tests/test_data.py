import numpy as np
import torch

from src import data, vocab
from src.model import ModelConfig, Transformer


def _as_set(rows: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in np.ascontiguousarray(rows)}


def test_worked_examples_have_the_right_answers() -> None:
    examples = {tuple(row[:5]): row[5] for row in data.all_examples().tolist()}
    assert examples[tuple(vocab.encode("NOT 172 AND 15 ="))] == 3
    assert examples[tuple(vocab.encode("NOT 193 AND 111 ="))] == 46
    assert examples[tuple(vocab.encode("ID 172 AND 15 ="))] == 12
    assert examples[tuple(vocab.encode("ROL 129 OR 0 ="))] == 3
    assert examples[tuple(vocab.encode("REV 1 XOR 0 ="))] == 128


def test_every_prompt_appears_exactly_once() -> None:
    examples = data.all_examples()
    expected = len(vocab.UNARY_OPS) * vocab.NUM_VALUES * len(vocab.BINARY_OPS) * vocab.NUM_VALUES
    assert len(examples) == expected
    assert len(np.unique(examples[:, : data.PROMPT_LENGTH], axis=0)) == expected


def test_encode_and_decode_round_trip() -> None:
    text = "NOT 193 AND 111 ="
    assert vocab.encode(text) == [257, 193, 260, 111, 263]
    assert vocab.decode(vocab.encode(text)) == text


def test_no_training_sample_overlaps_the_heldout_pool() -> None:
    pool, heldout = data.split_heldout(data.all_examples())
    heldout_rows = _as_set(heldout)
    assert len(pool) + len(heldout) == len(data.all_examples())
    for seed in data.MODEL_SEEDS.values():
        assert not _as_set(data.sample_training(pool, seed)) & heldout_rows


def test_models_get_different_training_samples() -> None:
    pool, _ = data.split_heldout(data.all_examples())
    first, second = (_as_set(data.sample_training(pool, seed)) for seed in (1, 2))
    assert first != second


def test_heldout_pool_covers_every_opening() -> None:
    _, heldout = data.split_heldout(data.all_examples())
    openings = np.unique(heldout[:, :2], axis=0)
    assert len(openings) == len(vocab.UNARY_OPS) * vocab.NUM_VALUES


def test_model_returns_one_logit_per_token() -> None:
    model = Transformer(ModelConfig())
    prompts = torch.tensor([vocab.encode("NOT 193 AND 111 ="), vocab.encode("ID 0 OR 255 =")])
    assert model(prompts).shape == (2, vocab.VOCAB_SIZE)


def test_number_first_layout_only_reorders_the_opening() -> None:
    examples = data.all_examples()
    reordered = data.in_layout(examples, "xu")
    assert (reordered[:, [1, 0]] == examples[:, :2]).all()
    assert (reordered[:, 2:] == examples[:, 2:]).all()
    assert (data.in_layout(examples, "ux") == examples).all()
    assert vocab.decode(reordered[0, :5].tolist()) == "0 ID AND 0 ="
