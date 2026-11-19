"""HBM traffic of attention: materialised scores versus a tiled kernel.

A textbook attention implementation computes the full ``S = Q Kᵀ`` score
matrix (``n × n`` per head), writes it to HBM, reads it back for the softmax,
writes the probabilities ``P``, and reads them again to multiply by ``V``.
For a long sequence those intermediate tables are far larger than Q, K, V
and O themselves.

A tiled kernel (the approach FlashAttention takes) streams blocks of K and V
through on-chip SRAM, keeps the running softmax statistics in registers, and
never writes S or P to HBM. The arithmetic is unchanged; only the bytes move.

The tiled branch below is an optimistic one-pass Q/K/V/O traffic floor.
It omits tile re-reads imposed by finite SRAM and does not predict actual
FlashAttention HBM traffic or speedups.
"""

from __future__ import annotations

from dataclasses import dataclass

from .validation import integer, positive


@dataclass(frozen=True)
class AttentionTraffic:
    seq_len: int
    heads: int
    head_dim: int
    io_bytes: float  # Q, K, V read + O write
    intermediate_bytes: float  # S and P written and read back (0 when tiled)
    flops: float

    @property
    def total_bytes(self) -> float:
        return self.io_bytes + self.intermediate_bytes

    @property
    def intensity(self) -> float:
        return self.flops / self.total_bytes


def attention_traffic(
    seq_len: int,
    heads: int,
    head_dim: int,
    *,
    tiled: bool,
    bytes_per_element: int = 2,
    batch: int = 1,
) -> AttentionTraffic:
    """Bytes and FLOPs for one attention layer over a full sequence.

    FLOPs: ``QKᵀ`` is ``2·n²·d`` per head and ``PV`` is another ``2·n²·d``.
    """
    for name, value in (("seq_len", seq_len), ("heads", heads), ("head_dim", head_dim),
                        ("bytes_per_element", bytes_per_element), ("batch", batch)):
        integer(name, value)
    if not isinstance(tiled, bool):
        raise ValueError("tiled must be a boolean")
    n, h, d = seq_len, heads, head_dim
    io = batch * 4 * n * h * d * bytes_per_element  # Q, K, V in; O out
    if tiled:
        intermediate = 0.0
    else:
        # S written, S read, P written, P read: four passes over an n×n table per head.
        intermediate = batch * 4 * (n * n) * h * bytes_per_element
    flops = batch * 4 * n * n * h * d
    return AttentionTraffic(n, h, d, io, intermediate, flops)


def compare(seq_len: int, heads: int, head_dim: int, bandwidth: float, **kw) -> dict:
    positive("bandwidth", bandwidth)
    naive = attention_traffic(seq_len, heads, head_dim, tiled=False, **kw)
    tiled = attention_traffic(seq_len, heads, head_dim, tiled=True, **kw)
    return {
        "seq_len": seq_len,
        "naive_bytes": naive.total_bytes,
        "tiled_bytes": tiled.total_bytes,
        "bytes_ratio": naive.total_bytes / tiled.total_bytes,
        "naive_memory_time": naive.total_bytes / bandwidth,
        "tiled_memory_time": tiled.total_bytes / bandwidth,
        "flops": naive.flops,
        "naive_intensity": naive.intensity,
        "tiled_intensity": tiled.intensity,
    }
