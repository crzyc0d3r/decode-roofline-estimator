"""Transformer model shapes and the byte/FLOP counts that follow from them.

Only a handful of dimensions matter for the roofline: total parameter count
(bytes that must stream through the GPU on every decode step), the number of
layers and KV heads (bytes of attention cache per token), and the precision
each is stored in.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .validation import integer, positive


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params: float  # total parameters
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    weight_bits: int = 16
    kv_bits: int = 16

    def __post_init__(self) -> None:
        positive("params", self.params)
        for name in ("layers", "hidden", "heads", "kv_heads", "weight_bits", "kv_bits"):
            integer(name, getattr(self, name))
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if self.heads % self.kv_heads:
            raise ValueError("heads must be divisible by kv_heads")

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def weight_bytes(self) -> float:
        """Bytes the full set of weights occupies at the configured precision."""
        return self.params * self.weight_bits / 8

    @property
    def kv_bytes_per_token(self) -> float:
        """Bytes of K and V cache written for one token across all layers."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.kv_bits / 8

    def with_bits(self, weight_bits: int | None = None, kv_bits: int | None = None) -> "ModelSpec":
        return replace(
            self,
            weight_bits=weight_bits if weight_bits is not None else self.weight_bits,
            kv_bits=kv_bits if kv_bits is not None else self.kv_bits,
        )


MODELS: dict[str, ModelSpec] = {
    # Llama-3-style shapes. Parameter counts are the public totals.
    "llama-8b": ModelSpec("Llama-3 8B", 8.03e9, layers=32, hidden=4096, heads=32, kv_heads=8),
    "llama-70b": ModelSpec("Llama-3 70B", 70.6e9, layers=80, hidden=8192, heads=64, kv_heads=8),
    "llama-405b": ModelSpec("Llama-3.1 405B", 405e9, layers=126, hidden=16384, heads=128, kv_heads=8),
    # Round "textbook" model used for back-of-envelope figures: 70B params, 16-bit -> 140 GB.
    "dense-70b": ModelSpec("Generic dense 70B", 70e9, layers=80, hidden=8192, heads=64, kv_heads=8),
    "mistral-7b": ModelSpec("Mistral 7B", 7.24e9, layers=32, hidden=4096, heads=32, kv_heads=8),
}


def get_model(key: str) -> ModelSpec:
    try:
        return MODELS[key.lower()]
    except KeyError as exc:
        raise KeyError(f"unknown model '{key}'; choose from {sorted(MODELS)}") from exc
