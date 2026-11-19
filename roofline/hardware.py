"""GPU hardware presets and the one number that follows from them.

Every accelerator has two headline figures: how many floating-point
operations it can do per second and how many bytes per second it can pull out
of its main memory (HBM). Their ratio is the *break-even arithmetic
intensity*: the number of operations a kernel must perform per byte it loads
before the compute units, rather than the memory system, become the limit.

Figures below are public spec-sheet numbers (dense, non-sparse tensor-core
throughput at 16-bit precision). They are inputs to an estimate, not
measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

from .validation import positive


@dataclass(frozen=True)
class GPU:
    name: str
    peak_flops: float  # dense BF16/FP16 tensor-core FLOP/s
    bandwidth: float  # HBM bytes per second
    memory_bytes: float  # HBM capacity in bytes

    def __post_init__(self) -> None:
        for name in ("peak_flops", "bandwidth", "memory_bytes"):
            positive(name, getattr(self, name))

    @property
    def break_even_intensity(self) -> float:
        """Operations per byte at which compute time equals memory time."""
        return self.peak_flops / self.bandwidth

    def describe(self) -> str:
        return (
            f"{self.name}: {self.peak_flops / 1e12:.0f} TFLOPS, "
            f"{self.bandwidth / 1e12:.2f} TB/s, {self.memory_bytes / 2**30:.0f} GiB HBM, "
            f"break-even {self.break_even_intensity:.0f} ops/byte"
        )


TB = 1e12
GB = 1e9

GPUS: dict[str, GPU] = {
    "h100": GPU("NVIDIA H100 SXM5", 989 * TB, 3.35 * TB, 80 * GB),
    "h200": GPU("NVIDIA H200 SXM", 989 * TB, 4.8 * TB, 141 * GB),
    "a100": GPU("NVIDIA A100 SXM 80GB", 312 * TB, 2.039 * TB, 80 * GB),
    "l40s": GPU("NVIDIA L40S", 362 * TB, 0.864 * TB, 48 * GB),
    "rtx4090": GPU("NVIDIA RTX 4090", 165 * TB, 1.008 * TB, 24 * GB),
    "mi300x": GPU("AMD MI300X", 1307 * TB, 5.3 * TB, 192 * GB),
}


def get_gpu(key: str) -> GPU:
    try:
        return GPUS[key.lower()]
    except KeyError as exc:
        raise KeyError(f"unknown GPU '{key}'; choose from {sorted(GPUS)}") from exc
