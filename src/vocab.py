"""Token table and the bitwise operations the tokens stand for.

Token ids: 0-255 are the 8-bit numbers, then the unary operators, the binary
operators, and "=". The ids are labels: a model is never told what they mean.
"""

import numpy as np
from numpy.typing import NDArray

BITS = 8
NUM_VALUES = 1 << BITS
VALUE_MASK = NUM_VALUES - 1

UNARY_OPS = ("ID", "NOT", "ROL", "REV")
BINARY_OPS = ("AND", "OR", "XOR")
EQUALS = "="

UNARY_BASE = NUM_VALUES
BINARY_BASE = UNARY_BASE + len(UNARY_OPS)
EQUALS_ID = BINARY_BASE + len(BINARY_OPS)
VOCAB_SIZE = EQUALS_ID + 1

TOKEN_NAMES: tuple[str, ...] = (
    *(str(value) for value in range(NUM_VALUES)),
    *UNARY_OPS,
    *BINARY_OPS,
    EQUALS,
)
TOKEN_IDS: dict[str, int] = {name: token for token, name in enumerate(TOKEN_NAMES)}

IntArray = NDArray[np.int64]


def _reverse_bits(values: IntArray) -> IntArray:
    reversed_values = np.zeros_like(values)
    for bit in range(BITS):
        reversed_values |= ((values >> bit) & 1) << (BITS - 1 - bit)
    return reversed_values


def apply_unary(op_index: IntArray, values: IntArray) -> IntArray:
    """Apply UNARY_OPS[op_index] to each value, element-wise."""
    results = (
        values,
        ~values & VALUE_MASK,
        ((values << 1) | (values >> (BITS - 1))) & VALUE_MASK,
        _reverse_bits(values),
    )
    return np.choose(op_index, results)


def apply_binary(op_index: IntArray, left: IntArray, right: IntArray) -> IntArray:
    """Apply BINARY_OPS[op_index] to each (left, right) pair, element-wise."""
    return np.choose(op_index, (left & right, left | right, left ^ right))


def encode(text: str) -> list[int]:
    """Turn 'NOT 193 AND 111 =' into token ids. Raises KeyError on unknown words."""
    return [TOKEN_IDS[word] for word in text.split()]


def decode(tokens: list[int]) -> str:
    """Turn token ids back into readable text."""
    return " ".join(TOKEN_NAMES[token] for token in tokens)
