"""Plain-text tables for the CLI."""

from __future__ import annotations

from .attention import compare as attention_compare
from .hardware import GPU
from .model import ModelSpec
from .roofline import StepEstimate, break_even_batch, decode_step, fits_in_memory, prefill


def fmt_bytes(b: float) -> str:
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if b >= scale:
            return f"{b / scale:.2f} {unit}"
    return f"{b:.0f} B"


def fmt_time(s: float) -> str:
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.2f} ms"
    return f"{s * 1e6:.1f} µs"


def step_report(est: StepEstimate, model: ModelSpec, gpu: GPU) -> str:
    lines = [
        f"{est.phase} | {model.name} ({model.weight_bits}-bit weights, {model.kv_bits}-bit KV) on {gpu.name}",
        f"  batch {est.batch}, tokens this step {est.tokens_processed}",
        f"  bytes moved      {fmt_bytes(est.bytes_moved):>12}   -> memory time  {fmt_time(est.t_memory)}",
        f"  FLOPs            {est.flops / 1e12:>9.2f} T   -> compute time {fmt_time(est.t_compute)}",
        f"  intensity        {est.intensity:>9.1f} ops/byte  (break-even {gpu.break_even_intensity:.0f})",
        f"  regime           {est.regime}; compute utilisation at best {est.utilisation * 100:.1f}%",
        f"  floor            {fmt_time(est.t_floor)} per step",
    ]
    if est.phase == "decode":
        lines.append(
            f"  throughput       {est.per_sequence_tokens_per_second:.1f} tok/s per sequence, "
            f"{est.tokens_per_second:.0f} tok/s aggregate"
        )
    else:
        lines.append(f"  throughput       {est.tokens_per_second / 1e3:.1f} K prompt tokens/s")
    return "\n".join(lines)


def batch_sweep(model: ModelSpec, gpu: GPU, context: int, batches) -> str:
    be = break_even_batch(model, gpu, context)
    flip = (
        f"compute-bound from batch {be}"
        if be is not None
        else "no compute-bound batch found through 65536 (KV traffic grows with batch)"
    )
    head = (
        f"decode batch sweep | {model.name} on {gpu.name}, context {context} tokens; {flip}\n"
        f"{'batch':>6} {'bytes':>11} {'ops/byte':>9} {'floor':>10} {'tok/s seq':>10} {'tok/s all':>10} {'regime':>14} {'fits':>5}"
    )
    rows = [head]
    for b in batches:
        e = decode_step(model, gpu, b, context)
        rows.append(
            f"{b:>6} {fmt_bytes(e.bytes_moved):>11} {e.intensity:>9.1f} {fmt_time(e.t_floor):>10} "
            f"{e.per_sequence_tokens_per_second:>10.1f} {e.tokens_per_second:>10.0f} {e.regime:>14} "
            f"{'yes' if fits_in_memory(model, gpu, b, context) else 'no':>5}"
        )
    return "\n".join(rows)


def quant_sweep(model: ModelSpec, gpu: GPU, batch: int, context: int, bit_widths=(16, 8, 4)) -> str:
    rows = [
        f"weight precision sweep | {model.name} on {gpu.name}, batch {batch}, context {context}",
        f"{'bits':>5} {'weights':>10} {'bytes/step':>11} {'floor':>10} {'tok/s seq':>10} {'regime':>14}",
    ]
    for bits in bit_widths:
        m = model.with_bits(weight_bits=bits)
        e = decode_step(m, gpu, batch, context)
        rows.append(
            f"{bits:>5} {fmt_bytes(m.weight_bytes):>10} {fmt_bytes(e.bytes_moved):>11} {fmt_time(e.t_floor):>10} "
            f"{e.per_sequence_tokens_per_second:>10.1f} {e.regime:>14}"
        )
    return "\n".join(rows)


def context_sweep(model: ModelSpec, gpu: GPU, batch: int, contexts) -> str:
    rows = [
        f"context sweep | {model.name} on {gpu.name}, batch {batch} "
        f"(KV cache {fmt_bytes(model.kv_bytes_per_token)}/token)",
        f"{'context':>8} {'KV bytes':>10} {'bytes/step':>11} {'floor':>10} {'tok/s seq':>10} {'fits':>5}",
    ]
    for c in contexts:
        e = decode_step(model, gpu, batch, c)
        rows.append(
            f"{c:>8} {fmt_bytes(batch * c * model.kv_bytes_per_token):>10} {fmt_bytes(e.bytes_moved):>11} "
            f"{fmt_time(e.t_floor):>10} {e.per_sequence_tokens_per_second:>10.1f} "
            f"{'yes' if fits_in_memory(model, gpu, batch, c) else 'no':>5}"
        )
    return "\n".join(rows)


def attention_report(model: ModelSpec, gpu: GPU, seq_lens) -> str:
    rows = [
        f"attention HBM traffic floor per layer | {model.heads} heads x {model.head_dim} dims, 16-bit, on {gpu.name}",
        "Tiled column is an ideal one-pass Q/K/V/O lower bound; finite-SRAM re-reads are omitted.",
        f"{'seq':>7} {'naive bytes':>12} {'tiled bytes':>12} {'ratio':>7} {'naive t_mem':>12} {'tiled t_mem':>12} {'naive ops/B':>11} {'tiled ops/B':>11}",
    ]
    for n in seq_lens:
        c = attention_compare(n, model.heads, model.head_dim, gpu.bandwidth)
        rows.append(
            f"{n:>7} {fmt_bytes(c['naive_bytes']):>12} {fmt_bytes(c['tiled_bytes']):>12} {c['bytes_ratio']:>7.1f} "
            f"{fmt_time(c['naive_memory_time']):>12} {fmt_time(c['tiled_memory_time']):>12} "
            f"{c['naive_intensity']:>11.1f} {c['tiled_intensity']:>11.1f}"
        )
    return "\n".join(rows)


def prefill_report(model: ModelSpec, gpu: GPU, prompt_tokens: int, batch: int) -> str:
    return step_report(prefill(model, gpu, prompt_tokens, batch), model, gpu)
