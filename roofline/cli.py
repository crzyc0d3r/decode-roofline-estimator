"""Command-line entry point: ``python -m roofline <command>``."""

from __future__ import annotations

import argparse
import json
import sys

from . import report
from .hardware import GPUS, get_gpu
from .model import MODELS, get_model
from .roofline import decode_step, prefill


def _ints(text: str) -> list[int]:
    try:
        parts = text.split(",")
        if not parts or any(not x.strip() for x in parts):
            raise ValueError
        return [int(x) for x in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a nonempty comma-separated list of integers") from exc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roofline", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hardware", help="list GPU presets and their break-even ops/byte")
    sub.add_parser("models", help="list model presets")

    def common(sp):
        sp.add_argument("--gpu", default="h100", help=f"one of {sorted(GPUS)}")
        sp.add_argument("--model", default="dense-70b", help=f"one of {sorted(MODELS)}")
        sp.add_argument("--bits", type=int, default=16, help="weight precision in bits")
        sp.add_argument("--kv-bits", type=int, default=16, help="KV cache precision in bits")
        sp.add_argument("--json", action="store_true", help="emit JSON instead of a table")

    d = sub.add_parser("decode", help="one decode step: bytes, FLOPs, floor, tok/s")
    common(d)
    d.add_argument("--batch", type=int, default=1)
    d.add_argument("--context", type=int, default=0, help="tokens already in the KV cache")

    pf = sub.add_parser("prefill", help="prompt processing: shows the compute-bound side")
    common(pf)
    pf.add_argument("--tokens", type=int, default=2048)
    pf.add_argument("--batch", type=int, default=1)

    bs = sub.add_parser("sweep-batch", help="how batching raises intensity and throughput")
    common(bs)
    bs.add_argument("--context", type=int, default=2048)
    bs.add_argument("--batches", type=_ints, default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])

    qs = sub.add_parser("sweep-quant", help="how fewer bytes per weight raise tok/s")
    common(qs)
    qs.add_argument("--batch", type=int, default=1)
    qs.add_argument("--context", type=int, default=0)

    cs = sub.add_parser("sweep-context", help="how KV cache reads grow with context")
    common(cs)
    cs.add_argument("--batch", type=int, default=1)
    cs.add_argument("--contexts", type=_ints, default=[0, 1024, 4096, 16384, 65536, 131072])

    at = sub.add_parser("attention", help="naive vs tiled attention HBM traffic")
    common(at)
    at.add_argument("--seq-lens", type=_ints, default=[512, 2048, 8192, 32768])

    b = sub.add_parser("bench", help="NumPy matvec vs matmul on this machine")
    b.add_argument("--n", type=int, default=4096)
    b.add_argument("--batches", type=_ints, default=[1, 2, 4, 8, 16, 32, 64, 128])
    b.add_argument("--repeats", type=int, default=3)
    return p


def _model_from(args):
    return get_model(args.model).with_bits(weight_bits=args.bits, kv_bits=args.kv_bits)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, KeyError, OverflowError) as exc:
        parser.error(str(exc))


def _run(args) -> int:
    if args.cmd == "hardware":
        for key, gpu in GPUS.items():
            print(f"{key:<8} {gpu.describe()}")
        return 0
    if args.cmd == "models":
        for key, m in MODELS.items():
            print(
                f"{key:<12} {m.name:<18} {m.params / 1e9:>6.1f}B params, {m.layers} layers, "
                f"{m.heads} heads / {m.kv_heads} KV heads, KV {m.kv_bytes_per_token / 1e3:.0f} KB/token at 16-bit"
            )
        return 0
    if args.cmd == "bench":
        from . import microbench

        print(f"NumPy {microbench.np.__version__}, W is {args.n}x{args.n} float32 ({args.n * args.n * 4 / 1e6:.0f} MB)")
        print(microbench.format_table(microbench.run(args.n, args.batches, args.repeats)))
        print("\nReported weight GB/s assumes one pass over the weights; CPU caches and BLAS affect timings.")
        return 0

    gpu, model = get_gpu(args.gpu), _model_from(args)
    if args.cmd == "decode":
        est = decode_step(model, gpu, args.batch, args.context)
        if args.json:
            print(json.dumps({**est.__dict__, "intensity": est.intensity, "t_floor": est.t_floor,
                              "regime": est.regime, "tokens_per_second": est.tokens_per_second}, indent=2))
        else:
            print(report.step_report(est, model, gpu))
    elif args.cmd == "prefill":
        est = prefill(model, gpu, args.tokens, args.batch)
        if args.json:
            print(json.dumps({**est.__dict__, "intensity": est.intensity, "t_floor": est.t_floor,
                              "regime": est.regime, "tokens_per_second": est.tokens_per_second}, indent=2))
        else:
            print(report.step_report(est, model, gpu))
    elif args.cmd == "sweep-batch":
        print(report.batch_sweep(model, gpu, args.context, args.batches))
    elif args.cmd == "sweep-quant":
        print(report.quant_sweep(model, gpu, args.batch, args.context))
    elif args.cmd == "sweep-context":
        print(report.context_sweep(model, gpu, args.batch, args.contexts))
    elif args.cmd == "attention":
        print(report.attention_report(model, gpu, args.seq_lens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
