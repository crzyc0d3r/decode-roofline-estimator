# decode-roofline-estimator

A small, dependency-light roofline calculator for LLM inference. It answers one question with arithmetic rather than folklore: **for a given model, precision, batch size, context length and GPU, is token generation limited by memory bandwidth or by compute, and what is the best-case token rate?**

The whole model fits in a sentence. A GPU can perform calculations faster than it can load the data those calculations need. Every decode step streams the entire set of weights out of HBM and does about two operations (a multiply and an add) with each one per sequence in the batch. At 16-bit precision that is 2 FLOPs per 2 bytes, i.e. **1 operation per byte**, while an H100 needs roughly **295 operations per byte** before its compute units become the bottleneck (989 TFLOPS / 3.35 TB/s). So a single sequence uses well under 1% of the chip's arithmetic, and its token rate is simply `bandwidth / weight_bytes`: a 70B model at 16 bits (140 GB) cannot beat about **42 ms per token, or 24 tokens/s**, on one H100 no matter how the kernels are written. Halve the bytes per weight and that floor halves too.

Every optimisation people reach for moves the same ratio:

| Technique | What it changes | Shown by |
| --- | --- | --- |
| Batching | more operations per weight byte (weights are shared across sequences) | `sweep-batch`, `bench` |
| Quantization | fewer bytes per weight | `sweep-quant` |
| Tiled attention (FlashAttention) | fewer intermediate bytes written to and read back from HBM | `attention` |
| Faster HBM (H100 → H200) | lower break-even ratio and a higher token-rate ceiling | `hardware`, `--gpu h200` |
| Long context | more KV-cache bytes per step, pulling the step back toward memory-bound | `sweep-context`, `sweep-batch --context` |

The numbers are **floors derived from spec sheets, not measurements**. Real kernels add launch overhead and imperfect overlap and reach less than peak on both axes, so treat the output as "you cannot do better than this" and as a way to see which lever is worth pulling.

## Install and run

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python -m pytest -q                                  # arithmetic, validation and CLI regressions

python -m roofline hardware                          # GPU presets and their break-even ops/byte
python -m roofline decode                            # 70B @ 16-bit, batch 1, on H100 -> ~42 ms, 24 tok/s
python -m roofline decode --gpu h200 --model llama-70b --bits 8 --batch 8 --context 4096
python -m roofline prefill --model llama-70b --tokens 2048   # the compute-bound phase
python -m roofline sweep-batch --model llama-8b --context 2048
python -m roofline sweep-quant --model llama-70b
python -m roofline sweep-context --model llama-70b --batch 16
python -m roofline attention --seq-lens 2048,8192,32768
python -m roofline bench                             # NumPy matvec vs matmul on your own CPU
```

Add `--json` to `decode` or `prefill` for machine-readable output.

### Example output

```
decode | Generic dense 70B (16-bit weights, 16-bit KV) on NVIDIA H100 SXM5
  batch 1, tokens this step 1
  bytes moved         140.00 GB   -> memory time  41.79 ms
  FLOPs                 0.14 T   -> compute time 141.6 µs
  intensity              1.0 ops/byte  (break-even 295)
  regime           memory-bound; compute utilisation at best 0.3%
  floor            41.79 ms per step
  throughput       23.9 tok/s per sequence, 24 tok/s aggregate
```

```
weight precision sweep | Generic dense 70B on NVIDIA H100 SXM5, batch 1, context 0
 bits    weights  bytes/step      floor  tok/s seq         regime
   16  140.00 GB   140.00 GB   41.79 ms       23.9   memory-bound
    8   70.00 GB    70.00 GB   20.90 ms       47.9   memory-bound
    4   35.00 GB    35.00 GB   10.45 ms       95.7   memory-bound
```

```
attention HBM traffic floor per layer | 64 heads x 128 dims, 16-bit, on NVIDIA H100 SXM5
Tiled column is an ideal one-pass Q/K/V/O lower bound; finite-SRAM re-reads are omitted.
    seq  naive bytes  tiled bytes   ratio  naive t_mem  tiled t_mem naive ops/B tiled ops/B
   2048      2.28 GB    134.22 MB    17.0     681.1 µs      40.1 µs        60.2      1024.0
   8192     34.90 GB    536.87 MB    65.0     10.42 ms     160.3 µs        63.0      4096.0
```

The `bench` command runs a related experiment on your CPU with NumPy: an `n×n` float32 matrix multiplied by `n×b` activations for growing `b`. Reported weight GB/s assumes one pass over the weights. Real CPU caching, BLAS threading and the matrix size affect the measurements; GFLOP/s need not increase monotonically.

## How the estimate is built

```mermaid
flowchart LR
    subgraph inputs
        G[GPU preset<br/>peak FLOP/s, HBM bandwidth, capacity] 
        M[Model preset<br/>params, layers, heads, KV heads, bits]
        W[Workload<br/>phase, batch, context / prompt tokens]
    end
    G --> BE[break-even ratio<br/>peak / bandwidth]
    M --> B[bytes moved<br/>weights + KV cache]
    M --> F[FLOPs<br/>2 per weight per token + attention]
    W --> B
    W --> F
    B --> TM[t_memory = bytes / bandwidth]
    F --> TC[t_compute = FLOPs / peak]
    TM --> MAX[floor = max t_memory, t_compute]
    TC --> MAX
    BE --> R[regime: intensity vs break-even]
    F --> R
    B --> R
    MAX --> OUT[tok/s per sequence and aggregate<br/>utilisation, fits-in-HBM]
    R --> OUT
```

Decode bytes are `weight_bytes + batch × context × kv_bytes_per_token`; decode FLOPs are `2 × params × batch` plus the attention reads over the cache (`4 × head_dim` per query head per cached token). Prefill reuses weights across prompt tokens, so sufficiently long prompts can reach the compute-bound side. Its optimistic bytes omit activation traffic and tile re-reads. The attention comparison counts four HBM passes over the materialised `n×n` score/probability tables versus an ideal single pass over Q/K/V/O. Real tiled attention must re-read tiles when SRAM is finite. The tiled column and byte ratio are lower-bound illustrations, not measured FlashAttention traffic or speedups.

Each extra sequence brings its own KV-cache bytes. At sufficiently long contexts, those reads can keep decode memory-bound throughout the batch sweep. Attention itself does about 8 operations per cached byte for an 8:1 grouped-query model at 16 bits. Short contexts can still cross the compute threshold: the 70B preset at context 1 on H100 crosses at batch 296, while context 4096 does not cross within the default search limit of 65536. The reported limit is a bounded search, not a proof about every possible batch size.

## Code map

| File | Responsibility |
| --- | --- |
| `roofline/hardware.py` | `GPU` dataclass (peak FLOP/s, bandwidth, HBM) and presets: H100, H200, A100, L40S, RTX 4090, MI300X. Computes the break-even ops/byte. |
| `roofline/__init__.py` | Public imports for the model, GPU presets and arithmetic functions. |
| `roofline/validation.py` | Shared finite-positive-number and integer input checks used by the models, calculators and benchmark. |
| `roofline/model.py` | `ModelSpec` (params, layers, heads, KV heads, weight and KV bits) with Llama-3-style presets; derives weight bytes and KV-cache bytes per token. |
| `roofline/roofline.py` | The arithmetic: `decode_step`, `prefill`, `StepEstimate` (bytes, FLOPs, both times, intensity, regime, floor, tok/s), `break_even_batch`, `fits_in_memory`. |
| `roofline/attention.py` | Materialised-score traffic versus an ideal tiled traffic lower bound, with equal arithmetic. |
| `roofline/microbench.py` | NumPy matvec-vs-matmul benchmark showing achieved GFLOP/s rising with the batch dimension on your own CPU. |
| `roofline/report.py` | Text tables for single steps and for the batch, precision, context and attention sweeps. |
| `roofline/cli.py`, `roofline/__main__.py` | `python -m roofline <command>` argument parsing and dispatch. |
| `tests/test_roofline.py` | Checks the headline figures (295 and 206 ops/byte, ~42 ms and 24 tok/s, 2× from 8-bit), the regime flips, attention byte ratios and every CLI command. |

## Presets and assumptions

GPU figures are dense (non-sparse) 16-bit tensor-core throughput and HBM bandwidth from public spec sheets. The same 16-bit compute peak is used for all weight precisions: quantization changes stored bytes here, not assumed kernel throughput. Model presets use public parameter totals and Llama-3 layer shapes; `dense-70b` is a round 70B / 80-layer model so the textbook figures (140 GB at 16 bits) come out exactly. Add your own by extending the dictionaries in `hardware.py` and `model.py`. The `fits` column only checks weights plus KV cache against a single GPU's HBM; a 70B model at 16 bits does not fit on one 80 GB card and would be split across GPUs in practice, which changes the bandwidth available but not the per-byte argument. The headline one-H100 calculation is therefore a bandwidth illustration, not a runnable 70B deployment on that card.

Inputs reject zero/negative precision, nonfinite hardware figures, invalid model head shapes, negative contexts, nonpositive batch sizes and empty sweep lists. Contexts count cached tokens and must be nonnegative integers. The CPU benchmark accepts float32 or float64 and positive dimensions/repeat counts.

## Related reading

- [H100 architecture resources](https://resources.nvidia.com/en-us-hopper-architecture), [H100 specifications](https://www.nvidia.com/en-us/data-center/h100/) and [H200 specifications](https://www.nvidia.com/en-us/data-center/h200/) — primary references for the headline GPU presets; dense compute is used rather than the higher sparse-throughput figure.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) — a tiled, IO-aware attention implementation; the `attention` command only illustrates the avoided intermediate matrices.
- [Roofline model](https://en.wikipedia.org/wiki/Roofline_model) — the general performance model this applies to transformer inference.
- [vLLM](https://github.com/vllm-project/vllm) — a serving engine whose continuous batching is the practical form of the `sweep-batch` result.
