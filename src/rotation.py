"""Fit a rotation (plus shift and scale) from one model's hidden states to another's.

This is orthogonal Procrustes: centre both sets of states, then find the rotation
that lines the first set up with the second as closely as possible.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Alignment:
    """Maps source states to target states: target_mean + scale * (x - source_mean) @ rotation."""

    source_mean: Tensor
    target_mean: Tensor
    rotation: Tensor
    scale: float

    def __call__(self, states: Tensor) -> Tensor:
        centred = states.to(self.rotation.dtype) - self.source_mean
        return (self.target_mean + self.scale * centred @ self.rotation).to(states.dtype)

    def direction(self, vectors: Tensor) -> Tensor:
        """Translate a difference between two states: rotate and scale, with no shift."""
        return (self.scale * vectors.to(self.rotation.dtype) @ self.rotation).to(vectors.dtype)


def fit_alignment(source: Tensor, target: Tensor) -> Alignment:
    """Best rotation and scale taking source rows to target rows.

    The two models may have different widths; the rotation is then rectangular,
    with orthonormal rows or columns (whichever is the shorter side).
    """
    source, target = source.double(), target.double()
    source_mean, target_mean = source.mean(dim=0), target.mean(dim=0)
    source_centred, target_centred = source - source_mean, target - target_mean
    left, singular_values, right = torch.linalg.svd(
        source_centred.T @ target_centred, full_matrices=False
    )
    rotation = left @ right
    scale = float(singular_values.sum() / (source_centred @ rotation).square().sum())
    return Alignment(source_mean, target_mean, rotation, scale)


def with_random_rotation(alignment: Alignment, seed: int) -> Alignment:
    """The same shift and scale with a random rotation: a control that should not transfer."""
    generator = torch.Generator().manual_seed(seed)
    source_width, target_width = alignment.rotation.shape
    largest = max(source_width, target_width)
    gaussian = torch.randn(largest, largest, generator=generator, dtype=torch.float64)
    rotation = torch.linalg.qr(gaussian)[0][:source_width, :target_width]
    return Alignment(alignment.source_mean, alignment.target_mean, rotation, alignment.scale)
