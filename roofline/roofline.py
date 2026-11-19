"""The roofline arithmetic for LLM inference.

A kernel's time on a GPU is bounded below by two independent costs:

    t_memory  = bytes_moved / bandwidth
    t_compute = flops / peak_flops

and the hardware overlaps them, so the floor is ``max(t_memory, t_compute)``.
Which one wins is decided by the kernel's *arithmetic intensity*
(flops / bytes) compared with the GPU's break-even ratio
(peak_flops / bandwidth).

For a transformer that is generating text, the two phases sit at opposite
ends of that scale:

* **Decode** produces one token per sequence per step. Every weight is read
  from HBM once and used for roughly two operations per sequence in the
  batch (a multiply and an add). With a batch of one, that is about 2 FLOPs
  per 2-byte weight, i.e. 1 op/byte, hundreds of times below break-even.
  The step is memory-bound and its duration is almost exactly
  ``weight_bytes / bandwidth``.
* **Prefill** processes a whole prompt at once. The same weights are reused
  across every prompt token, so intensity scales with prompt length and the
  phase can become compute-bound for sufficiently long prompts.

Everything here is a floor, not a prediction: real kernels add launch
overhead, imperfect overlap, and achieve less than peak on both axes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import GPU
from .model import ModelSpec
from .validation import integer, positive


@dataclass(frozen=True)
class StepEstimate:
    phase: str
    batch: int
    tokens_processed: int  # tokens pushed through the model in this step
    bytes_moved: float
    flops: float
    t_memory: float
    t_compute: float

    def __post_init__(self) -> None:
        integer("batch", self.batch)
        integer("tokens_processed", self.tokens_processed)
        for name in ("bytes_moved", "flops", "t_memory", "t_compute"):
            positive(name, getattr(self, name))

    @property
    def intensity(self) -> float:
        return self.flops / self.bytes_moved

    @property
    def t_floor(self) -> float:
        return max(self.t_memory, self.t_compute)

    @property
    def regime(self) -> str:
        return "memory-bound" if self.t_memory >= self.t_compute else "compute-bound"

    @property
    def tokens_per_second(self) -> float:
        """Aggregate throughput across the batch."""
        return self.tokens_processed / self.t_floor

    @property
    def per_sequence_tokens_per_second(self) -> float:
        return self.tokens_per_second / self.batch

    @property
    def utilisation(self) -> float:
        """Fraction of peak FLOPs the step can use at best (1.0 when compute-bound)."""
        return self.t_compute / self.t_floor


def decode_step(model: ModelSpec, gpu: GPU, batch: int = 1, context: int = 0) -> StepEstimate:
    """One autoregressive decode step for ``batch`` sequences.

    Bytes: all weights once (shared across the batch) plus each sequence's
    KV cache for ``context`` previous tokens. FLOPs: 2 per weight per
    sequence (matmul) plus the attention reads over the cache, which cost
    ``heads / kv_heads`` operations per cached byte at 16-bit precision.
    """
    integer("batch", batch)
    integer("context", context, minimum=0)
    kv_bytes = batch * context * model.kv_bytes_per_token
    bytes_moved = model.weight_bytes + kv_bytes
    # Attention FLOPs: for each layer, each query head does a dot product with
    # `context` keys (2*head_dim ops) and a weighted sum over values (2*head_dim).
    attn_flops = batch * context * model.layers * model.heads * 4 * model.head_dim
    flops = 2 * model.params * batch + attn_flops
    return StepEstimate(
        phase="decode",
        batch=batch,
        tokens_processed=batch,
        bytes_moved=bytes_moved,
        flops=flops,
        t_memory=bytes_moved / gpu.bandwidth,
        t_compute=flops / gpu.peak_flops,
    )


def prefill(model: ModelSpec, gpu: GPU, prompt_tokens: int, batch: int = 1) -> StepEstimate:
    """Process ``prompt_tokens`` for each of ``batch`` prompts in one pass.

    Weights are read once; every prompt token reuses them. Attention is
    quadratic in prompt length. This optimistic traffic floor includes only
    weights and KV writes; it omits activation traffic and finite-SRAM tile
    re-reads, so it is not a prediction of real FlashAttention traffic.
    """
    integer("prompt_tokens", prompt_tokens)
    integer("batch", batch)
    total_tokens = batch * prompt_tokens
    kv_written = total_tokens * model.kv_bytes_per_token
    bytes_moved = model.weight_bytes + kv_written
    # Causal attention: on average each token attends to half the prompt.
    attn_flops = batch * model.layers * model.heads * 4 * model.head_dim * (prompt_tokens**2) / 2
    flops = 2 * model.params * total_tokens + attn_flops
    return StepEstimate(
        phase="prefill",
        batch=batch,
        tokens_processed=total_tokens,
        bytes_moved=bytes_moved,
        flops=flops,
        t_memory=bytes_moved / gpu.bandwidth,
        t_compute=flops / gpu.peak_flops,
    )


def break_even_batch(model: ModelSpec, gpu: GPU, context: int = 0, max_batch: int = 1 << 16) -> int | None:
    """Smallest decode batch at which the step becomes compute-bound.

    Returns ``None`` when no batch up to ``max_batch`` gets there. That is the
    normal outcome once the KV cache is large: each sequence adds its own
    cache bytes, and attention does only a few operations per cached byte
    (``4 * heads / (2 * kv_heads * bytes)``, about 8 ops/byte for an 8:1
    grouped-query model at 16-bit), so intensity saturates far below the
    break-even ratio no matter how many sequences share the weights.
    """
    integer("context", context, minimum=0)
    integer("max_batch", max_batch)
    batch = 1
    while decode_step(model, gpu, batch, context).regime == "memory-bound":
        if batch == max_batch:
            return None
        batch = min(batch * 2, max_batch)
    # Refine downward from the power of two.
    lo, hi = batch // 2, batch
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if decode_step(model, gpu, mid, context).regime == "memory-bound":
            lo = mid
        else:
            hi = mid
    return hi


def fits_in_memory(model: ModelSpec, gpu: GPU, batch: int, context: int) -> bool:
    integer("batch", batch)
    integer("context", context, minimum=0)
    return model.weight_bytes + batch * context * model.kv_bytes_per_token <= gpu.memory_bytes
