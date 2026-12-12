"""A small decoder-only transformer, written out so its internals are easy to reach."""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src import data, vocab


@dataclass(frozen=True)
class ModelConfig:
    """Shape of one transformer. Defaults are the first-stage models."""

    num_layers: int = 4
    width: int = 128
    num_heads: int = 4
    mlp_ratio: int = 4
    vocab_size: int = vocab.VOCAB_SIZE
    max_length: int = data.PROMPT_LENGTH

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class Block(nn.Module):
    """One layer: causal self-attention then an MLP, each added to the residual stream."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.attention_norm = nn.LayerNorm(config.width)
        self.query_key_value = nn.Linear(config.width, 3 * config.width)
        self.attention_out = nn.Linear(config.width, config.width)
        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, config.mlp_ratio * config.width),
            nn.GELU(),
            nn.Linear(config.mlp_ratio * config.width, config.width),
        )

    def _attend(self, residual: Tensor) -> Tensor:
        batch, length, width = residual.shape
        heads_shape = (batch, length, self.num_heads, width // self.num_heads)
        query, key, value = (
            part.view(heads_shape).transpose(1, 2)
            for part in self.query_key_value(residual).chunk(3, dim=-1)
        )
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.attention_out(attended.transpose(1, 2).reshape(batch, length, width))

    def forward(self, residual: Tensor) -> Tensor:
        residual = residual + self._attend(self.attention_norm(residual))
        return residual + self.mlp(self.mlp_norm(residual))


class Transformer(nn.Module):
    """Reads a prompt of token ids and predicts the answer token after the last one."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.max_length, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.final_norm = nn.LayerNorm(config.width)
        self.unembedding = nn.Linear(config.width, config.vocab_size)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return answer logits, shape (batch, vocab_size), read at the last position."""
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        residual = self.token_embedding(tokens) + self.position_embedding(positions)
        for block in self.blocks:
            residual = block(residual)
        return self.unembedding(self.final_norm(residual[:, -1]))
