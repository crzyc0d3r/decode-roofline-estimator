import math

import pytest

from roofline import attention_traffic, break_even_batch, decode_step, get_gpu, get_model, prefill
from roofline.cli import main


def test_break_even_ratios_match_spec_sheet_arithmetic():
    assert get_gpu("h100").break_even_intensity == pytest.approx(295, abs=1)
    assert get_gpu("h200").break_even_intensity == pytest.approx(206, abs=1)


def test_70b_fp16_single_sequence_floor():
    gpu, model = get_gpu("h100"), get_model("dense-70b")
    est = decode_step(model, gpu, batch=1)
    assert model.weight_bytes == pytest.approx(140e9)
    assert est.t_floor == pytest.approx(0.0418, rel=0.01)  # ~42 ms per token
    assert est.per_sequence_tokens_per_second == pytest.approx(24, abs=0.5)
    assert est.regime == "memory-bound"
    # about two operations per two-byte weight
    assert est.intensity == pytest.approx(1.0, rel=0.01)


def test_8bit_weights_double_the_token_rate():
    gpu = get_gpu("h100")
    fp16 = decode_step(get_model("dense-70b"), gpu)
    int8 = decode_step(get_model("dense-70b").with_bits(weight_bits=8), gpu)
    assert int8.per_sequence_tokens_per_second == pytest.approx(2 * fp16.per_sequence_tokens_per_second, rel=0.01)
    assert int8.per_sequence_tokens_per_second == pytest.approx(48, abs=1)


def test_batching_raises_intensity_without_raising_bytes():
    gpu, model = get_gpu("h100"), get_model("llama-8b")
    one, many = decode_step(model, gpu, 1), decode_step(model, gpu, 64)
    assert many.bytes_moved == one.bytes_moved  # no KV cache at context 0
    assert many.intensity == pytest.approx(64 * one.intensity)
    assert many.tokens_per_second > 50 * one.tokens_per_second


def test_break_even_batch_is_where_regime_flips():
    gpu, model = get_gpu("h100"), get_model("llama-8b")
    b = break_even_batch(model, gpu)
    assert decode_step(model, gpu, b - 1).regime == "memory-bound"
    assert decode_step(model, gpu, b).regime == "compute-bound"
    assert 250 <= b <= 320  # ~ break-even ratio / (2 ops per 2 bytes)


def test_long_context_decode_never_reaches_compute_bound():
    gpu, model = get_gpu("h100"), get_model("llama-70b")
    assert break_even_batch(model, gpu, context=0) is not None
    assert break_even_batch(model, gpu, context=4096) is None
    # intensity saturates near attention's ops-per-cached-byte ratio
    big = decode_step(model, gpu, 4096, 4096)
    assert big.intensity < gpu.break_even_intensity


def test_kv_cache_reads_grow_with_context():
    gpu, model = get_gpu("h100"), get_model("llama-70b")
    short, long = decode_step(model, gpu, 1, 1024), decode_step(model, gpu, 1, 65536)
    assert long.bytes_moved > short.bytes_moved
    assert long.t_floor > short.t_floor
    assert model.kv_bytes_per_token == 2 * 80 * 8 * 128 * 2


def test_prefill_is_compute_bound():
    gpu, model = get_gpu("h100"), get_model("llama-70b")
    est = prefill(model, gpu, prompt_tokens=2048)
    assert est.regime == "compute-bound"
    assert est.intensity > gpu.break_even_intensity
    assert est.utilisation == 1.0


def test_tiled_attention_moves_fewer_bytes_for_same_flops():
    naive = attention_traffic(8192, 64, 128, tiled=False)
    tiled = attention_traffic(8192, 64, 128, tiled=True)
    assert naive.flops == tiled.flops
    assert tiled.total_bytes < naive.total_bytes
    assert naive.total_bytes / tiled.total_bytes == pytest.approx(1 + 8192 / 128)
    assert tiled.intensity > naive.intensity


def test_bad_inputs_raise():
    with pytest.raises(KeyError):
        get_gpu("tpu-v9")
    with pytest.raises(ValueError):
        decode_step(get_model("llama-8b"), get_gpu("h100"), batch=0)


@pytest.mark.parametrize(
    "argv",
    [
        ["hardware"],
        ["models"],
        ["decode", "--gpu", "h200", "--model", "llama-70b", "--batch", "8", "--context", "4096"],
        ["decode", "--json"],
        ["prefill", "--tokens", "512"],
        ["prefill", "--tokens", "512", "--json"],
        ["sweep-batch", "--batches", "1,8,64"],
        ["sweep-quant"],
        ["sweep-context", "--contexts", "0,4096"],
        ["attention", "--seq-lens", "1024,4096"],
        ["bench", "--n", "256", "--batches", "1,4", "--repeats", "1"],
    ],
)
def test_cli_commands_run(argv, capsys):
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert out.strip()
    assert not any(math.isnan(float(tok)) for tok in out.split() if tok.replace(".", "", 1).isdigit())


def test_short_context_still_crosses_and_non_power_of_two_search_bound_is_respected():
    model, gpu = get_model("llama-70b"), get_gpu("h100")
    assert break_even_batch(model, gpu, context=1, max_batch=300) == 296
    assert break_even_batch(model, gpu, context=1, max_batch=295) is None


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True])
def test_hardware_and_parameter_counts_reject_nonpositive_or_nonfinite_values(bad):
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(get_gpu("h100"), bandwidth=bad)
    with pytest.raises(ValueError):
        replace(get_model("llama-8b"), params=bad)


@pytest.mark.parametrize("changes", [
    {"weight_bits": 0}, {"kv_bits": -1}, {"layers": 1.5}, {"hidden": 4097},
    {"kv_heads": 3}, {"heads": 0}, {"weight_bits": float("inf")},
])
def test_invalid_model_dimensions_and_precision_reject(changes):
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(get_model("llama-8b"), **changes)


@pytest.mark.parametrize("bad", [-1, 1.5, float("nan"), float("inf"), True])
def test_invalid_context_rejects_in_every_calculator(bad):
    from roofline import fits_in_memory

    model, gpu = get_model("llama-8b"), get_gpu("h100")
    for calculate in (
        lambda: decode_step(model, gpu, context=bad),
        lambda: break_even_batch(model, gpu, context=bad),
        lambda: fits_in_memory(model, gpu, 1, bad),
    ):
        with pytest.raises(ValueError):
            calculate()


@pytest.mark.parametrize("bad", [0, -1, 1.5, float("nan"), float("inf"), True])
def test_nonpositive_or_noninteger_batches_reject_in_both_phases(bad):
    model, gpu = get_model("llama-8b"), get_gpu("h100")
    for calculate in (
        lambda: decode_step(model, gpu, batch=bad),
        lambda: prefill(model, gpu, 16, batch=bad),
        lambda: prefill(model, gpu, bad),
        lambda: break_even_batch(model, gpu, max_batch=bad),
    ):
        with pytest.raises(ValueError):
            calculate()


def test_attention_and_benchmark_validate_before_allocating():
    from roofline.attention import compare
    from roofline.microbench import run

    for calculate in (
        lambda: attention_traffic(0, 4, 8, tiled=True),
        lambda: attention_traffic(16, -1, 8, tiled=False),
        lambda: attention_traffic(16, 4, 8, tiled=True, bytes_per_element=0),
        lambda: compare(16, 4, 8, float("nan")),
        lambda: run(n=-1), lambda: run(repeats=0), lambda: run(batches=[]),
        lambda: run(batches=[1, -2]), lambda: run(dtype="int8"),
    ):
        with pytest.raises(ValueError):
            calculate()


@pytest.mark.parametrize("argv", [
    ["decode", "--context", "-1"], ["decode", "--bits", "0"],
    ["decode", "--gpu", "missing"], ["prefill", "--batch", "0"],
    ["attention", "--seq-lens", "0"], ["bench", "--repeats", "0"],
    ["sweep-batch", "--batches", ""], ["sweep-batch", "--batches", "1,,2"],
    ["sweep-context", "--contexts", "-1"],
])
def test_cli_invalid_inputs_are_usage_errors(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "error:" in error
    assert "Traceback" not in error
