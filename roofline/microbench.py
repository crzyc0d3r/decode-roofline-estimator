"""A CPU microbenchmark that shows the same ratio at work.

The roofline argument is not GPU-specific: any processor has a peak
arithmetic rate and a peak memory rate, and a kernel that does little work
per byte cannot approach the former. Multiplying a large matrix by a single
vector (what one decode step with batch size 1 does, layer by layer) touches
every weight once for two operations. Multiplying the same matrix by a block
of ``b`` vectors (batch size ``b``) reuses each weight ``b`` times.

Running this with NumPy on an ordinary CPU can show higher achieved GFLOP/s
as the batch dimension grows. Cache effects, BLAS threading and matrix size
affect the result. Reported weight GB/s assumes one pass over the weights;
it is not a measurement of physical memory-bus traffic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .validation import integer


@dataclass(frozen=True)
class BenchResult:
    batch: int
    seconds: float
    gflops: float
    weight_gbps: float  # effective weight-streaming rate, assuming one pass over W
    intensity: float  # flops per weight byte


def _time(fn, repeats: int) -> float:
    fn()  # warm-up
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def run(n: int = 4096, batches=(1, 2, 4, 8, 16, 32, 64, 128), repeats: int = 3, dtype=np.float32):
    """Multiply an ``n×n`` weight matrix by ``n×b`` activations for each ``b``."""
    integer("n", n)
    integer("repeats", repeats)
    batches = tuple(batches)
    if not batches:
        raise ValueError("batches must contain at least one positive integer")
    for b in batches:
        integer("batch", b)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be float32 or float64")
    rng = np.random.default_rng(0)
    w = rng.standard_normal((n, n), dtype=dtype)
    results = []
    for b in batches:
        x = rng.standard_normal((n, b), dtype=dtype)
        out = np.empty((n, b), dtype=dtype)
        secs = _time(lambda: np.matmul(w, x, out=out), repeats)
        flops = 2.0 * n * n * b
        weight_bytes = w.nbytes
        results.append(
            BenchResult(
                batch=b,
                seconds=secs,
                gflops=flops / secs / 1e9,
                weight_gbps=weight_bytes / secs / 1e9,
                intensity=flops / weight_bytes,
            )
        )
    return results


def format_table(results) -> str:
    lines = [f"{'batch':>6} {'ms':>9} {'GFLOP/s':>10} {'weight GB/s':>12} {'ops/byte':>9}"]
    for r in results:
        lines.append(
            f"{r.batch:>6} {r.seconds * 1e3:>9.2f} {r.gflops:>10.1f} {r.weight_gbps:>12.1f} {r.intensity:>9.1f}"
        )
    return "\n".join(lines)
