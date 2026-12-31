# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for Turing (sm_75) SignFWHT128, Unbiased-IP
symmetric odd-grid quantizers, bit-exact hardware bitplane codecs, and
32K-1M GQA KV-cache VRAM/bandwidth regime planner.
"""

from __future__ import annotations

import ast
import fcntl
import io
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

import analyzers
from analyzers.sm75_unbiased_kv_codec import (
    ALL_PLANNER_KV_FORMATS,
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    DEFAULT_CONTEXT_LENGTHS,
    DEFAULT_SIGN_SEED,
    FP16_BYTES_PER_KV_128,
    HEAD_DIM_128,
    KV_CODEC_LAYOUTS,
    LLAMA3_8B_T4_CONFIG,
    LLAMA3_8B_W4A16_WEIGHT_BUDGET_NOTE,
    QUANTIZED_KV_FORMATS,
    SUPPORTED_QUANT_BITS,
    TESLA_T4_COPY_TO_PEAK_BW_RATIO,
    TESLA_T4_MEASURED_COPY_BW_GB_S,
    TESLA_T4_PEAK_DRAM_BW_GB_S,
    TESLA_T4_REPORTED_VRAM_MIB,
    TESLA_T4_USABLE_VRAM_MIB,
    KvCodecFormat,
    ModelKvConfig,
    ScaleMode,
    SignFWHT128,
    _safe_write_stdout,
    build_kv_regime_plan,
    codec_bytes_per_kv_head,
    codes_to_odd_levels,
    decode_kv_pair,
    encode_kv_pair,
    evaluate_needle_softmax_accuracy,
    fwht128_normalized,
    get_codec_layout,
    main,
    odd_levels_to_codes,
    pack_kv_bytes,
    pack_kv_words,
    plan_kv_regime_row,
    quantize_symmetric_odd,
    rademacher_signs_128,
    run_codec_selftest,
    solve_quantization_scales,
    symmetric_odd_grid,
    unpack_kv_bytes,
    unpack_kv_words,
    vector_dot,
    vector_kurtosis,
    vector_l2_norm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYZER_SCRIPT = REPO_ROOT / "analyzers" / "sm75_unbiased_kv_codec.py"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token!r}")


def _make_deterministic_vector(
    seed_offset: int, dim: int = HEAD_DIM_128
) -> tuple[float, ...]:
    return tuple(
        math.sin((i + 1) * (seed_offset + 1.37))
        + 0.45 * math.cos((i + 3) * (seed_offset * 0.73 + 2.11))
        for i in range(dim)
    )


# ---------------------------------------------------------------------------
# 1. SignFWHT128 Orthogonality, Involution, Norm & Kurtosis Reduction
# ---------------------------------------------------------------------------
def test_rademacher_signs_128_deterministic_and_balanced() -> None:
    s1 = rademacher_signs_128(42)
    s2 = rademacher_signs_128(42)
    s3 = rademacher_signs_128(43)
    assert len(s1) == HEAD_DIM_128
    assert s1 == s2
    assert s1 != s3
    assert set(s1) == {-1, 1}
    pos_count = sum(1 for v in s1 if v == 1)
    assert 40 <= pos_count <= 88


def test_bare_fwht128_involution_and_dc_concentration_positive_control() -> None:
    ones = [1.0] * HEAD_DIM_128
    transformed = fwht128_normalized(ones)
    # Positive control: unrandomized FWHT concentrates DC into coordinate 0 (kurtosis 128).
    assert math.isclose(transformed[0], math.sqrt(128.0), rel_tol=1e-13, abs_tol=1e-13)
    assert all(abs(v) < 1e-13 for v in transformed[1:])
    assert math.isclose(vector_kurtosis(transformed), 128.0, rel_tol=1e-12)
    # Bare normalized FWHT is itself an involution.
    roundtrip = fwht128_normalized(transformed)
    assert max(abs(a - b) for a, b in zip(ones, roundtrip)) < 1e-13


@pytest.mark.parametrize("seed", [0, 42, 1337, (1 << 64) - 1])
def test_sign_fwht128_exhaustive_orthogonality_and_involution(seed: int) -> None:
    tf = SignFWHT128(seed=seed)
    assert tf.seed == seed
    assert tf.dimension == HEAD_DIM_128
    report = tf.verify_properties(tol=1e-12)
    assert report.all_passed is True
    assert report.basis_vectors_checked == HEAD_DIM_128
    assert report.max_involution_abs_err < 1e-13
    assert report.max_inverse_abs_err < 1e-13
    assert report.max_orthogonality_err < 1e-13
    assert report.max_norm_rel_err < 1e-13
    assert math.isclose(report.spike_kurtosis_before, 128.0, rel_tol=1e-12)
    assert math.isclose(report.spike_kurtosis_after, 1.0, rel_tol=1e-12)
    assert report.outlier_kurtosis_after < report.outlier_kurtosis_before * 0.2


def test_sign_fwht128_preserves_inner_product_symmetry_and_l2_norm() -> None:
    tf = SignFWHT128(seed=42)
    a = _make_deterministic_vector(1)
    b = _make_deterministic_vector(2)
    qa = tf.forward(a)
    qb = tf.forward(b)

    assert math.isclose(vector_l2_norm(qa), vector_l2_norm(a), rel_tol=1e-13)
    assert math.isclose(vector_l2_norm(qb), vector_l2_norm(b), rel_tol=1e-13)
    assert math.isclose(vector_dot(qa, qb), vector_dot(a, b), rel_tol=1e-13)
    # Symmetry: Q = Q^T => <Q a, b> == <a, Q b>.
    assert math.isclose(vector_dot(qa, b), vector_dot(a, qb), rel_tol=1e-13)
    # Involution & inverse.
    assert max(abs(x - y) for x, y in zip(a, tf.forward(qa))) < 1e-13
    assert max(abs(x - y) for x, y in zip(b, tf.inverse(qb))) < 1e-13


@pytest.mark.parametrize("spike_idx", [0, 1, 17, 63, 127])
def test_sign_fwht128_spike_kurtosis_collapses_from_128_to_1(spike_idx: int) -> None:
    tf = SignFWHT128(seed=42)
    spike = [0.0] * HEAD_DIM_128
    spike[spike_idx] = -9.5
    rotated = tf.forward(spike)
    expected_mag = 9.5 / math.sqrt(128.0)
    assert all(
        math.isclose(abs(v), expected_mag, rel_tol=1e-13, abs_tol=1e-13)
        for v in rotated
    )
    assert math.isclose(vector_kurtosis(spike), 128.0, rel_tol=1e-12)
    assert math.isclose(vector_kurtosis(rotated), 1.0, rel_tol=1e-12)


def test_sign_fwht128_prevents_dc_concentration_and_smooths_outliers() -> None:
    tf = SignFWHT128(seed=42)
    ones = [1.0] * HEAD_DIM_128
    rot_ones = tf.forward(ones)
    # Unlike bare FWHT (kurtosis 128), SignFWHT128 keeps DC kurtosis near Gaussian (~3).
    assert vector_kurtosis(rot_ones) < 6.0
    assert math.isclose(vector_l2_norm(rot_ones), math.sqrt(128.0), rel_tol=1e-13)

    # Multi-channel outlier vector mimics LLM attention sink / RoPE outlier dims.
    outlier = [0.1 * ((i % 5) - 2) for i in range(HEAD_DIM_128)]
    outlier[0] = 35.0
    outlier[64] = -28.0
    k_before = vector_kurtosis(outlier)
    k_after = vector_kurtosis(tf.forward(outlier))
    assert k_before > 50.0
    assert k_after < 6.0


def test_sign_fwht128_explicit_custom_signs() -> None:
    custom_signs = tuple(1 if (i % 3 == 0) else -1 for i in range(HEAD_DIM_128))
    tf = SignFWHT128(signs=custom_signs)
    assert tf.seed is None
    assert tf.signs == custom_signs
    vec = _make_deterministic_vector(9)
    rot = tf.forward(vec)
    assert math.isclose(vector_l2_norm(rot), vector_l2_norm(vec), rel_tol=1e-13)
    assert max(abs(x - y) for x, y in zip(vec, tf.forward(rot))) < 1e-13
    assert max(abs(x - y) for x, y in zip(vec, tf.inverse(rot))) < 1e-13


# ---------------------------------------------------------------------------
# 2. Symmetric Odd Grids, L2-MMSE vs Unbiased-IP & Needle Softmax L1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("bits", "expected_first", "expected_last", "expected_len"),
    [
        (1, -1, 1, 2),
        (2, -3, 3, 4),
        (3, -7, 7, 8),
        (4, -15, 15, 16),
        (6, -63, 63, 64),
    ],
)
def test_symmetric_odd_grids_exact(
    bits: int,
    expected_first: int,
    expected_last: int,
    expected_len: int,
) -> None:
    grid = symmetric_odd_grid(bits)
    assert len(grid) == expected_len
    assert grid[0] == expected_first
    assert grid[-1] == expected_last
    assert all((lvl & 1) == 1 for lvl in grid)
    assert all(grid[i] == -grid[-1 - i] for i in range(expected_len))
    # Exact bijection between unsigned codes and symmetric odd levels.
    codes = tuple(range(expected_len))
    assert codes_to_odd_levels(codes, bits) == grid
    assert odd_levels_to_codes(grid, bits) == codes


def test_symmetric_odd_grid_exact_literals_1_2_3_bit() -> None:
    assert symmetric_odd_grid(1) == (-1, 1)
    assert symmetric_odd_grid(2) == (-3, -1, 1, 3)
    assert symmetric_odd_grid(3) == (-7, -5, -3, -1, 1, 3, 5, 7)


@pytest.mark.parametrize("bits", SUPPORTED_QUANT_BITS)
def test_unbiased_ip_exact_identity_all_bitwidths(bits: int) -> None:
    tf = SignFWHT128(seed=42)
    x = tf.forward(_make_deterministic_vector(5))
    qv = quantize_symmetric_odd(x, bits)
    sol = qv.scales

    x_norm_sq = vector_dot(x, x)
    q_ip = qv.dequantize(ScaleMode.UNBIASED_IP)
    q_l2 = qv.dequantize(ScaleMode.L2_MMSE)

    # Core theorem: <q_ip, x> == ||x||_2^2 to floating-point precision.
    assert math.isclose(vector_dot(q_ip, x), x_norm_sq, rel_tol=1e-13, abs_tol=1e-13)
    assert sol.ip_self_ip_rel_err < 1e-13

    # L2-MMSE shrinks self inner product by exact cos^2(theta) <= 1.
    assert math.isclose(
        vector_dot(q_l2, x),
        sol.cos_sq_theta * x_norm_sq,
        rel_tol=1e-13,
        abs_tol=1e-13,
    )
    assert sol.l2_self_ip_rel_bias <= 1e-14
    assert math.isclose(
        sol.l2_self_ip_rel_bias, sol.cos_sq_theta - 1.0, rel_tol=1e-12, abs_tol=1e-14
    )
    assert sol.s_ip >= sol.s_l2
    assert math.isclose(
        sol.scale_ratio_ip_over_l2, 1.0 / sol.cos_sq_theta, rel_tol=1e-12
    )
    # L2-MMSE has <= MSE than Unbiased-IP (optimal for L2 error, biased for IP).
    assert sol.l2_mse <= sol.ip_mse + 1e-15


@pytest.mark.parametrize(
    "vec",
    [
        tuple([1e-5] * 64 + [-2e-5] * 64),
        tuple([1e4] + [-3.0] * 127),
        tuple([-float(i + 1) for i in range(128)]),
        tuple([0.0] * 127 + [7.25]),
        tuple(((-1.0) ** i) * (i + 0.5) for i in range(128)),
    ],
)
def test_unbiased_ip_exact_identity_diverse_vectors(vec: tuple[float, ...]) -> None:
    x_norm_sq = vector_dot(vec, vec)
    for bits in SUPPORTED_QUANT_BITS:
        qv = quantize_symmetric_odd(vec, bits)
        q_ip = qv.dequantize(ScaleMode.UNBIASED_IP)
        assert math.isclose(vector_dot(q_ip, vec), x_norm_sq, rel_tol=1e-12)
        assert qv.scales.ip_self_ip_rel_err < 1e-12


def test_l2_mmse_scale_is_true_l2_minimizer_positive_control() -> None:
    x = _make_deterministic_vector(11)
    qv = quantize_symmetric_odd(x, 2)
    u = [float(lvl) for lvl in qv.levels]
    s_opt = qv.scales.s_l2
    mse_opt = math.fsum((xi - s_opt * ui) ** 2 for xi, ui in zip(x, u)) / len(x)
    for delta in (-1e-3, 1e-3, -1e-2, 1e-2):
        s_pert = s_opt + delta
        mse_pert = math.fsum((xi - s_pert * ui) ** 2 for xi, ui in zip(x, u)) / len(x)
        assert mse_pert > mse_opt


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
def test_refine_steps_monotonically_improves_cosine_and_keeps_ip_exact(
    bits: int,
) -> None:
    tf = SignFWHT128(seed=42)
    x = tf.forward(_make_deterministic_vector(19))
    base = quantize_symmetric_odd(x, bits, refine_steps=0)
    refined = quantize_symmetric_odd(x, bits, refine_steps=4)
    assert refined.scales.cos_sq_theta >= base.scales.cos_sq_theta - 1e-14
    assert refined.scales.l2_mse <= base.scales.l2_mse + 1e-14
    assert refined.scales.ip_self_ip_rel_err < 1e-13


@pytest.mark.parametrize("bits", SUPPORTED_QUANT_BITS)
def test_needle_softmax_unbiased_ip_improves_l1_over_l2_mmse(bits: int) -> None:
    res = evaluate_needle_softmax_accuracy(bits, seed=42)
    assert res.bits == bits
    assert res.rotated is True
    # Unbiased-IP reproduces the exact needle logit (zero shrinkage).
    assert math.isclose(
        res.ip_needle_logit, res.ref_needle_logit, rel_tol=1e-12, abs_tol=1e-12
    )
    # L2-MMSE shrinks the needle logit strictly below reference.
    assert res.l2_needle_logit < res.ref_needle_logit
    # Unbiased-IP strictly reduces softmax L1 error relative to L2-MMSE.
    assert res.ip_improves_l1 is True
    assert res.ip_softmax_l1_error < res.l2_softmax_l1_error
    assert res.l1_error_reduction_ratio is not None
    assert res.l1_error_reduction_ratio > 1.0
    assert abs(res.ip_needle_prob - res.ref_needle_prob) < abs(
        res.l2_needle_prob - res.ref_needle_prob
    )


def test_needle_softmax_large_gains_at_1bit_and_2bit() -> None:
    r1 = evaluate_needle_softmax_accuracy(1, seed=42)
    r2 = evaluate_needle_softmax_accuracy(2, seed=42)
    assert (
        r1.l1_error_reduction_ratio is not None and r1.l1_error_reduction_ratio > 10.0
    )
    assert r2.l1_error_reduction_ratio is not None and r2.l1_error_reduction_ratio > 5.0
    # Unrotated control still eliminates needle logit bias.
    r2_unrot = evaluate_needle_softmax_accuracy(2, seed=42, rotate=False)
    assert math.isclose(
        r2_unrot.ip_needle_logit, r2_unrot.ref_needle_logit, rel_tol=1e-12
    )
    assert r2_unrot.ip_improves_l1 is True


# ---------------------------------------------------------------------------
# 3. Bit-Exact SM75 Hardware-Layout Pack / Unpack Codecs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("fmt", "expected_bytes", "expected_words", "k_planes", "v_planes", "scale_dtype"),
    [
        (KvCodecFormat.FP16, 512, 128, (16,), (16,), "none"),
        (KvCodecFormat.K4V6, 168, 42, (4,), (4, 2), "fp32_float2"),
        (KvCodecFormat.K4V4, 132, 33, (4,), (4,), "fp16_half2"),
        (KvCodecFormat.K2V3, 84, 21, (2,), (2, 1), "fp16_half2"),
        (KvCodecFormat.K3V2, 84, 21, (2, 1), (2,), "fp16_half2"),
        (KvCodecFormat.K2V2, 68, 17, (2,), (2,), "fp16_half2"),
        (KvCodecFormat.K1V1, 36, 9, (1,), (1,), "fp16_half2"),
    ],
)
def test_codec_layout_exact_bytes_words_and_bitplanes(
    fmt: KvCodecFormat,
    expected_bytes: int,
    expected_words: int,
    k_planes: tuple[int, ...],
    v_planes: tuple[int, ...],
    scale_dtype: str,
) -> None:
    spec = get_codec_layout(fmt)
    assert KV_CODEC_LAYOUTS[fmt] is spec
    assert spec.bytes_per_kv == expected_bytes
    assert spec.total_words == expected_words
    assert spec.total_words * 4 == expected_bytes
    assert spec.k_plane_bits == k_planes
    assert spec.v_plane_bits == v_planes
    assert spec.scale_dtype == scale_dtype
    assert spec.zero_shuffle_bitplanes is True
    assert codec_bytes_per_kv_head(fmt, HEAD_DIM_128) == expected_bytes
    assert math.isclose(
        spec.compression_vs_fp16_x,
        FP16_BYTES_PER_KV_128 / expected_bytes,
        rel_tol=1e-14,
    )


@pytest.mark.parametrize("fmt", QUANTIZED_KV_FORMATS)
def test_pack_unpack_lossless_roundtrip_all_formats(fmt: KvCodecFormat) -> None:
    spec = get_codec_layout(fmt)
    k_max = (1 << spec.k_bits) - 1
    v_max = (1 << spec.v_bits) - 1
    patterns: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
        (tuple([0] * HEAD_DIM_128), tuple([0] * HEAD_DIM_128)),
        (tuple([k_max] * HEAD_DIM_128), tuple([v_max] * HEAD_DIM_128)),
        (
            tuple(i % (k_max + 1) for i in range(HEAD_DIM_128)),
            tuple((i * 5 + 3) % (v_max + 1) for i in range(HEAD_DIM_128)),
        ),
        (
            tuple((k_max - (i % (k_max + 1))) for i in range(HEAD_DIM_128)),
            tuple((v_max - ((i * 3) % (v_max + 1))) for i in range(HEAD_DIM_128)),
        ),
    )
    k_scale = 0.625
    v_scale = 2.75
    for k_codes, v_codes in patterns:
        words = pack_kv_words(fmt, k_codes, v_codes, k_scale, v_scale)
        assert len(words) == spec.total_words
        assert all(0 <= w <= 0xFFFFFFFF for w in words)

        rec_w = unpack_kv_words(fmt, words)
        assert rec_w.fmt == fmt
        assert rec_w.k_codes == k_codes
        assert rec_w.v_codes == v_codes
        assert rec_w.k_levels == codes_to_odd_levels(k_codes, spec.k_bits)
        assert rec_w.v_levels == codes_to_odd_levels(v_codes, spec.v_bits)
        assert rec_w.k_scale == k_scale
        assert rec_w.v_scale == v_scale

        raw = pack_kv_bytes(fmt, k_codes, v_codes, k_scale, v_scale)
        assert len(raw) == spec.bytes_per_kv
        rec_b = unpack_kv_bytes(fmt, raw)
        assert rec_b == rec_w
        # Accept bytearray and memoryview identically.
        assert unpack_kv_bytes(fmt, bytearray(raw)) == rec_w
        assert unpack_kv_bytes(fmt, memoryview(raw)) == rec_w


def test_k4v6_zero_shuffle_4plus2_exact_uint32_word_layout() -> None:
    k_codes = tuple((i & 0xF) for i in range(HEAD_DIM_128))
    v_codes = tuple((i & 0x3F) for i in range(HEAD_DIM_128))
    k_scale = 0.12345678
    v_scale = 3.87654321
    words = pack_kv_words(KvCodecFormat.K4V6, k_codes, v_codes, k_scale, v_scale)
    assert len(words) == 42
    # Word 0 packs k_codes[0..7] = 0,1,2,3,4,5,6,7 as 4-bit nibbles.
    assert words[0] == 0x76543210
    # Word 16 packs V high-4 bits of v_codes[0..7] = (0..7)>>2 = 0,0,0,0,1,1,1,1.
    assert words[16] == 0x11110000
    # Word 32 packs V low-2 bits of v_codes[0..15] = (0..15)&3 repeating (0,1,2,3)x4.
    expected_lo2_word0 = 0
    for slot in range(16):
        expected_lo2_word0 |= (slot & 0x3) << (slot * 2)
    assert words[32] == expected_lo2_word0
    # Words 40 and 41 store exact IEEE-754 binary32 scales.
    assert words[40] == struct.unpack("<I", struct.pack("<f", k_scale))[0]
    assert words[41] == struct.unpack("<I", struct.pack("<f", v_scale))[0]

    rec = unpack_kv_words(KvCodecFormat.K4V6, words)
    assert rec.k_codes == k_codes
    assert rec.v_codes == v_codes
    assert math.isclose(rec.k_scale, k_scale, rel_tol=1e-7)
    assert math.isclose(rec.v_scale, v_scale, rel_tol=1e-7)


def test_k2v3_zero_shuffle_2plus1_exact_uint32_word_layout() -> None:
    k_codes = tuple((i & 0x3) for i in range(HEAD_DIM_128))
    v_codes = tuple((i & 0x7) for i in range(HEAD_DIM_128))
    k_scale = 0.5
    v_scale = 1.25
    words = pack_kv_words(KvCodecFormat.K2V3, k_codes, v_codes, k_scale, v_scale)
    assert len(words) == 21
    # Words 0..7: K 2-bit plane; word 0 packs (0,1,2,3)x4 = 0xE4E4E4E4.
    assert words[0] == 0xE4E4E4E4
    # Words 8..15: V hi2 = (i&7)>>1 for i=0..15 -> (0,0,1,1,2,2,3,3)x2.
    expected_v_hi2_w0 = 0
    for slot in range(16):
        expected_v_hi2_w0 |= ((slot & 0x7) >> 1) << (slot * 2)
    assert words[8] == expected_v_hi2_w0
    # Words 16..19: V lo1 = i&1 for i=0..31 -> alternating 0,1 = 0xAAAAAAAA.
    assert words[16] == 0xAAAAAAAA
    # Word 20: half2(k_scale=0.5 -> 0x3800, v_scale=1.25 -> 0x3D00).
    assert words[20] == (0x3800 | (0x3D00 << 16))

    rec = unpack_kv_words(KvCodecFormat.K2V3, words)
    assert rec.k_codes == k_codes
    assert rec.v_codes == v_codes
    assert rec.k_scale == 0.5
    assert rec.v_scale == 1.25


def test_k4v4_k2v2_k1v1_exact_uint32_word_boundaries() -> None:
    k1 = tuple(i & 1 for i in range(HEAD_DIM_128))
    v1 = tuple((i + 1) & 1 for i in range(HEAD_DIM_128))
    w1 = pack_kv_words(KvCodecFormat.K1V1, k1, v1, 1.0, 2.0)
    assert len(w1) == 9
    assert w1[0] == 0xAAAAAAAA
    assert w1[4] == 0x55555555
    assert w1[8] == (0x3C00 | (0x4000 << 16))

    k2 = tuple([3] * HEAD_DIM_128)
    v2 = tuple([0] * HEAD_DIM_128)
    w2 = pack_kv_words(KvCodecFormat.K2V2, k2, v2, 0.25, 4.0)
    assert len(w2) == 17
    assert all(w == 0xFFFFFFFF for w in w2[:8])
    assert all(w == 0x00000000 for w in w2[8:16])
    assert w2[16] == (0x3400 | (0x4400 << 16))

    k4 = tuple([0xA] * HEAD_DIM_128)
    v4 = tuple([0x5] * HEAD_DIM_128)
    w4 = pack_kv_words(KvCodecFormat.K4V4, k4, v4, 0.5, 0.5)
    assert len(w4) == 33
    assert all(w == 0xAAAAAAAA for w in w4[:16])
    assert all(w == 0x55555555 for w in w4[16:32])
    assert w4[32] == (0x3800 | (0x3800 << 16))


@pytest.mark.parametrize("fmt", QUANTIZED_KV_FORMATS)
def test_encode_decode_kv_pair_end_to_end_preserves_self_ip(fmt: KvCodecFormat) -> None:
    tf = SignFWHT128(seed=42)
    k = _make_deterministic_vector(3)
    v = _make_deterministic_vector(4)
    payload = encode_kv_pair(k, v, fmt, transform=tf, scale_mode=ScaleMode.UNBIASED_IP)
    assert len(payload) == get_codec_layout(fmt).bytes_per_kv

    k_hat, v_hat = decode_kv_pair(payload, fmt, transform=tf)
    # Because SignFWHT128 is orthogonal, <k_hat, k> == ||k||_2^2 up to stored scale precision.
    tol = 1e-6 if fmt == KvCodecFormat.K4V6 else 1e-3
    assert math.isclose(vector_dot(k_hat, k), vector_dot(k, k), rel_tol=tol)
    if fmt == KvCodecFormat.K3V2:
        # K3V2 values default to L2-MMSE, which shrinks self inner product.
        assert vector_dot(v_hat, v) < vector_dot(v, v) * (1.0 - tol)
    else:
        assert math.isclose(vector_dot(v_hat, v), vector_dot(v, v), rel_tol=tol)


# ---------------------------------------------------------------------------
# 4. Exact GQA KV-Cache VRAM & Bandwidth Regime Planner
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("fmt", "expected_bpt"),
    [
        (KvCodecFormat.FP16, 131_072),
        (KvCodecFormat.K4V6, 43_008),
        (KvCodecFormat.K4V4, 33_792),
        (KvCodecFormat.K2V3, 21_504),
        (KvCodecFormat.K3V2, 21_504),
        (KvCodecFormat.K2V2, 17_408),
        (KvCodecFormat.K1V1, 9_216),
    ],
)
def test_llama3_8b_bytes_per_token_exact(fmt: KvCodecFormat, expected_bpt: int) -> None:
    row = plan_kv_regime_row(LLAMA3_8B_T4_CONFIG, fmt, 32_768)
    assert row.bytes_per_token == expected_bpt
    assert row.kv_bytes == 32_768 * expected_bpt


def test_llama3_8b_full_vram_and_bandwidth_plan_32k_to_1m() -> None:
    plan = build_kv_regime_plan(LLAMA3_8B_T4_CONFIG)
    assert plan.schema_version == "boylenet.turing.sm75_unbiased_kv_codec_planner.v1"
    assert plan.provenance == "analytical_sm75_model"
    assert plan.context_lengths == DEFAULT_CONTEXT_LENGTHS
    assert plan.formats == ALL_PLANNER_KV_FORMATS
    assert len(plan.rows) == 7 * 6

    by_key = {(r.fmt, r.context_length): r for r in plan.rows}

    # Exact spot-checks across 32K..1M on Llama-3-8B (32L, 8 KV heads, D=128, 5120 MiB static)
    # judged against usable Tesla T4 VRAM (15,095.1 MiB) and exposing reported (15,360.0 MiB).
    assert plan.config.vram_mib == TESLA_T4_USABLE_VRAM_MIB
    assert "embed_tokens" in plan.config.weight_budget_note
    assert "lm_head" in plan.config.weight_budget_note
    assert "5,540 MiB" in plan.config.weight_budget_note
    assert any("embed_tokens" in note and "5,540 MiB" in note for note in plan.notes)

    r_fp16_32k = by_key[(KvCodecFormat.FP16, 32_768)]
    assert r_fp16_32k.kv_gib == 4.0
    assert r_fp16_32k.total_mib == 9_216.0
    assert math.isclose(
        r_fp16_32k.vram_pct,
        (9_216.0 / TESLA_T4_USABLE_VRAM_MIB) * 100.0,
        rel_tol=1e-12,
    )
    assert math.isclose(
        r_fp16_32k.vram_pct_of_usable_t4, r_fp16_32k.vram_pct, rel_tol=1e-12
    )
    assert math.isclose(r_fp16_32k.vram_pct_of_reported_t4, 60.0, rel_tol=1e-12)
    assert r_fp16_32k.fits_16gb_t4 is True
    assert r_fp16_32k.fits_reported_16gb_t4 is True

    r_fp16_64k = by_key[(KvCodecFormat.FP16, 65_536)]
    assert r_fp16_64k.kv_gib == 8.0
    assert r_fp16_64k.total_mib == 13_312.0
    assert r_fp16_64k.fits_16gb_t4 is True
    assert r_fp16_64k.fits_reported_16gb_t4 is True

    r_fp16_128k = by_key[(KvCodecFormat.FP16, 131_072)]
    assert r_fp16_128k.kv_gib == 16.0
    assert r_fp16_128k.fits_16gb_t4 is False
    assert r_fp16_128k.fits_reported_16gb_t4 is False

    r_k4v6_128k = by_key[(KvCodecFormat.K4V6, 131_072)]
    assert r_k4v6_128k.kv_gib == 5.25
    assert r_k4v6_128k.total_mib == 10_496.0
    assert r_k4v6_128k.fits_16gb_t4 is True
    assert by_key[(KvCodecFormat.K4V6, 262_144)].fits_16gb_t4 is False

    r_k4v4_256k = by_key[(KvCodecFormat.K4V4, 262_144)]
    assert r_k4v4_256k.kv_gib == 8.25
    assert r_k4v4_256k.total_mib == 13_568.0
    assert r_k4v4_256k.fits_16gb_t4 is True
    assert by_key[(KvCodecFormat.K4V4, 524_288)].fits_16gb_t4 is False

    r_k2v3_256k = by_key[(KvCodecFormat.K2V3, 262_144)]
    assert r_k2v3_256k.kv_gib == 5.25
    assert r_k2v3_256k.fits_16gb_t4 is True
    assert by_key[(KvCodecFormat.K2V3, 524_288)].kv_gib == 10.5
    assert by_key[(KvCodecFormat.K2V3, 524_288)].fits_16gb_t4 is False

    r_k2v2_512k = by_key[(KvCodecFormat.K2V2, 524_288)]
    assert r_k2v2_512k.kv_gib == 8.5
    assert r_k2v2_512k.total_mib == 13_824.0
    assert math.isclose(
        r_k2v2_512k.vram_pct,
        (13_824.0 / TESLA_T4_USABLE_VRAM_MIB) * 100.0,
        rel_tol=1e-12,
    )
    assert math.isclose(r_k2v2_512k.vram_pct_of_reported_t4, 90.0, rel_tol=1e-12)
    assert math.isclose(
        r_k2v2_512k.headroom_mib, TESLA_T4_USABLE_VRAM_MIB - 13_824.0, rel_tol=1e-12
    )
    assert r_k2v2_512k.fits_16gb_t4 is True
    assert r_k2v2_512k.fits_reported_16gb_t4 is True
    assert by_key[(KvCodecFormat.K2V2, 1_048_576)].fits_16gb_t4 is False

    r_k1v1_1m = by_key[(KvCodecFormat.K1V1, 1_048_576)]
    assert r_k1v1_1m.kv_gib == 9.0
    assert r_k1v1_1m.total_mib == 14_336.0
    assert math.isclose(
        r_k1v1_1m.vram_pct_of_usable_t4,
        (14_336.0 / TESLA_T4_USABLE_VRAM_MIB) * 100.0,
        rel_tol=1e-12,
    )
    assert math.isclose(
        r_k1v1_1m.vram_pct_of_reported_t4,
        (14_336.0 / TESLA_T4_REPORTED_VRAM_MIB) * 100.0,
        rel_tol=1e-12,
    )
    assert math.isclose(
        r_k1v1_1m.headroom_mib, TESLA_T4_USABLE_VRAM_MIB - 14_336.0, rel_tol=1e-12
    )
    assert r_k1v1_1m.fits_16gb_t4 is True
    assert r_k1v1_1m.fits_reported_16gb_t4 is True

    # Highest-fidelity recommendations per context length.
    assert plan.recommended_by_context == {
        32_768: "fp16",
        65_536: "fp16",
        131_072: "k4v6",
        262_144: "k4v4",
        524_288: "k2v2",
        1_048_576: "k1v1",
    }


def test_planner_tight_weight_budget_enables_k2v3_at_512k() -> None:
    # 15,252 MiB sits between usable (15,095.1 MiB) and reported (15,360.0 MiB) T4 VRAM.
    over_usable_cfg = ModelKvConfig(
        model_name="Llama-3-8B-EXL2-OverUsable",
        weight_budget_mib=4_500.0,
        runtime_overhead_mib=0.0,
    )
    row = plan_kv_regime_row(over_usable_cfg, KvCodecFormat.K2V3, 524_288)
    assert row.kv_mib == 10_752.0
    assert row.total_mib == 15_252.0
    assert row.fits_16gb_t4 is False
    assert row.fits_target_vram is False
    assert row.fits_reported_16gb_t4 is True
    assert row.vram_pct_of_usable_t4 > 100.0
    assert row.vram_pct_of_reported_t4 < 100.0
    assert math.isclose(
        row.headroom_mib, TESLA_T4_USABLE_VRAM_MIB - 15_252.0, rel_tol=1e-12
    )

    # Valid tight budget <= usable 15,095.1 MiB fits K2V3 at 512K cleanly on T4.
    usable_tight_cfg = ModelKvConfig(
        model_name="Llama-3-8B-EXL2-UsableTight",
        weight_budget_mib=4_200.0,
        runtime_overhead_mib=128.0,
    )
    row_usable = plan_kv_regime_row(usable_tight_cfg, KvCodecFormat.K2V3, 524_288)
    assert row_usable.kv_mib == 10_752.0
    assert row_usable.total_mib == 15_080.0
    assert row_usable.fits_16gb_t4 is True
    assert row_usable.fits_target_vram is True
    assert row_usable.fits_reported_16gb_t4 is True
    assert row_usable.vram_pct_of_usable_t4 < 100.0
    assert row_usable.vram_pct_of_reported_t4 < 100.0
    assert math.isclose(
        row_usable.headroom_mib, TESLA_T4_USABLE_VRAM_MIB - 15_080.0, rel_tol=1e-12
    )


def test_planner_bandwidth_ceiling_exact_formula_and_monotonicity() -> None:
    plan = build_kv_regime_plan(LLAMA3_8B_T4_CONFIG)
    by_key = {(r.fmt, r.context_length): r for r in plan.rows}
    weight_bytes = LLAMA3_8B_T4_CONFIG.weight_budget_mib * BYTES_PER_MIB

    for fmt in ALL_PLANNER_KV_FORMATS:
        prev_ceiling = float("inf")
        for ctx in DEFAULT_CONTEXT_LENGTHS:
            r = by_key[(fmt, ctx)]
            expected_kv_bw = (TESLA_T4_PEAK_DRAM_BW_GB_S * 1e9) / r.kv_bytes
            expected_tot_bw = (TESLA_T4_PEAK_DRAM_BW_GB_S * 1e9) / (
                weight_bytes + r.kv_bytes
            )
            assert math.isclose(r.kv_bw_ceiling_tok_s, expected_kv_bw, rel_tol=1e-13)
            assert math.isclose(
                r.total_bw_ceiling_tok_s, expected_tot_bw, rel_tol=1e-13
            )
            assert r.measured_copy_total_bw_ceiling_tok_s < r.total_bw_ceiling_tok_s
            assert r.total_bw_ceiling_tok_s < r.kv_bw_ceiling_tok_s
            assert r.total_bw_ceiling_tok_s < prev_ceiling
            prev_ceiling = r.total_bw_ceiling_tok_s


def test_planner_codec_summaries_exact_max_context_boundary() -> None:
    plan = build_kv_regime_plan(LLAMA3_8B_T4_CONFIG)
    avail_usable_bytes = math.floor(
        (TESLA_T4_USABLE_VRAM_MIB - LLAMA3_8B_T4_CONFIG.static_non_kv_mib)
        * BYTES_PER_MIB
    )
    avail_reported_bytes = math.floor(
        (TESLA_T4_REPORTED_VRAM_MIB - LLAMA3_8B_T4_CONFIG.static_non_kv_mib)
        * BYTES_PER_MIB
    )
    for summary in plan.codec_summaries:
        max_ctx = summary.max_context_tokens_16gb_t4
        assert max_ctx == summary.max_context_tokens_target_vram
        assert max_ctx * summary.bytes_per_token <= avail_usable_bytes
        assert (max_ctx + 1) * summary.bytes_per_token > avail_usable_bytes

        max_ctx_rep = summary.max_context_tokens_reported_16gb_t4
        assert max_ctx_rep >= max_ctx
        assert max_ctx_rep * summary.bytes_per_token <= avail_reported_bytes
        assert (max_ctx_rep + 1) * summary.bytes_per_token > avail_reported_bytes


def test_planner_custom_model_and_gpu_separates_target_vs_t4_fit() -> None:
    custom_cfg = ModelKvConfig(
        model_name="Custom-GQA-28L-D256",
        num_layers=28,
        num_kv_heads=4,
        head_dim=256,
        weight_budget_mib=3_072.0,
        runtime_overhead_mib=512.0,
        vram_mib=24_576.0,
        dram_bw_gb_s=616.0,
        measured_copy_bw_gb_s=520.0,
    )
    # At D=256: K4V4 = (32 + 32 + 1) * 4 = 260 B/kv; K4V6 = (32 + 32 + 16 + 2) * 4 = 328 B/kv.
    assert codec_bytes_per_kv_head(KvCodecFormat.K4V4, 256) == 260
    assert codec_bytes_per_kv_head(KvCodecFormat.K4V6, 256) == 328
    assert codec_bytes_per_kv_head(KvCodecFormat.FP16, 256) == 1_024

    row = plan_kv_regime_row(custom_cfg, KvCodecFormat.K4V4, 524_288)
    expected_kv_bytes = 524_288 * 28 * 4 * 260
    assert row.kv_bytes == expected_kv_bytes
    assert math.isclose(row.kv_gib, expected_kv_bytes / BYTES_PER_GIB, rel_tol=1e-13)
    # 14,560 MiB KV + 3,584 MiB static = 18,144 MiB: fits 24 GiB target, not T4 usable/reported.
    assert row.fits_target_vram is True
    assert row.fits_16gb_t4 is False
    assert row.fits_reported_16gb_t4 is False
    assert row.vram_pct < 100.0
    assert row.vram_pct_of_usable_t4 > 100.0
    assert row.vram_pct_of_reported_t4 > 100.0


# ---------------------------------------------------------------------------
# 5. Fail-Closed Error Paths (Zero / NaN / Inf / Degenerate / Bad Types)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_vec",
    [
        [],
        [1.0] * 127,
        [1.0] * 129,
        [float("nan")] + [1.0] * 127,
        [float("inf")] + [1.0] * 127,
        [float("-inf")] + [1.0] * 127,
        [True] + [1.0] * 127,
    ],
)
def test_sign_fwht128_rejects_invalid_vectors(bad_vec: list[Any]) -> None:
    tf = SignFWHT128(seed=42)
    with pytest.raises(ValueError):
        tf.forward(bad_vec)
    with pytest.raises(ValueError):
        tf.inverse(bad_vec)


def test_sign_fwht128_rejects_invalid_seeds_and_signs() -> None:
    for bad_seed in (-1, 1 << 64, True, 3.14, "42"):
        with pytest.raises(ValueError):
            SignFWHT128(seed=cast(int, bad_seed))
    with pytest.raises(ValueError, match="length 128"):
        SignFWHT128(signs=[1] * 64)
    with pytest.raises(ValueError, match="-1 or \\+1"):
        SignFWHT128(signs=[0] + [1] * 127)
    with pytest.raises(ValueError, match="exact integer"):
        SignFWHT128(signs=[True] + [1] * 127)
    with pytest.raises(TypeError):
        SignFWHT128(seed=42).forward(cast(Any, "not_a_vector"))


@pytest.mark.parametrize(
    ("x", "u", "match"),
    [
        ([0.0] * 8, [1.0] * 8, "Degenerate vector x"),
        ([1.0] * 8, [0.0] * 8, "Degenerate quantizer vector u"),
        ([1.0, -1.0, 1.0, -1.0], [1.0, 1.0, 1.0, 1.0], "Degenerate inner product"),
        ([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0], "Degenerate inner product"),
        ([float("nan"), 1.0], [1.0, 1.0], "finite real"),
        ([float("inf"), 1.0], [1.0, 1.0], "finite real"),
        ([float("-inf"), 1.0], [1.0, 1.0], "finite real"),
        ([1e-200, 0.0], [1.0, 1.0], "Degenerate vector x"),
        ([1e200, 1e200], [1.0, 1.0], "Degenerate vector x"),
        ([1.0, 2.0], [1.0, 2.0, 3.0], "length 2"),
        ([], [], "non-empty"),
    ],
)
def test_solve_quantization_scales_fails_closed_on_degenerate_inputs(
    x: list[float],
    u: list[float],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        solve_quantization_scales(x, u)


@pytest.mark.parametrize(
    ("vec", "bits", "refine_steps"),
    [
        ([0.0] * 128, 2, 0),
        ([float("nan")] * 128, 4, 0),
        ([float("inf")] * 128, 1, 0),
        ([float("-inf")] * 128, 3, 0),
        ([1e-200] * 128, 2, 0),
        ([1.0] * 128, 5, 0),
        ([1.0] * 128, 0, 0),
        ([1.0] * 128, 8, 0),
        ([1.0] * 128, cast(int, True), 0),
        ([1.0] * 128, 2, -1),
        ([], 2, 0),
    ],
)
def test_quantize_symmetric_odd_fails_closed(
    vec: list[float],
    bits: int,
    refine_steps: int,
) -> None:
    with pytest.raises(ValueError):
        quantize_symmetric_odd(vec, bits, refine_steps=refine_steps)


def test_pack_unpack_fails_closed_on_bad_formats_ranges_and_corrupt_scales() -> None:
    zeros = [0] * HEAD_DIM_128
    with pytest.raises(ValueError, match="quantized formats"):
        pack_kv_words(KvCodecFormat.FP16, zeros, zeros, 1.0, 1.0)
    with pytest.raises(ValueError, match="quantized formats"):
        unpack_kv_bytes(KvCodecFormat.FP16, b"\x00" * 512)
    with pytest.raises(TypeError):
        get_codec_layout(cast(Any, "k4v4"))
    with pytest.raises(ValueError, match="length 128"):
        pack_kv_words(KvCodecFormat.K2V2, [0] * 64, zeros, 1.0, 1.0)
    with pytest.raises(ValueError, match="out of range"):
        pack_kv_words(KvCodecFormat.K2V2, [4] + [0] * 127, zeros, 1.0, 1.0)
    with pytest.raises(ValueError, match="out of range"):
        pack_kv_words(KvCodecFormat.K2V3, zeros, [8] + [0] * 127, 1.0, 1.0)
    with pytest.raises(ValueError, match="out of range"):
        pack_kv_words(KvCodecFormat.K4V6, zeros, [64] + [0] * 127, 1.0, 1.0)
    with pytest.raises(ValueError, match="exact integer"):
        pack_kv_words(KvCodecFormat.K1V1, [True] + [0] * 127, zeros, 1.0, 1.0)

    # Scale fail-closed checks: <=0, NaN, Inf, FP16 overflow (>65504), FP16 underflow to 0.
    for bad_scale in (0.0, -0.5, float("nan"), float("inf"), 70_000.0, 1e-12):
        with pytest.raises(ValueError):
            pack_kv_words(KvCodecFormat.K4V4, zeros, zeros, bad_scale, 1.0)
    for bad_f32_scale in (0.0, -1.0, float("nan"), float("inf"), 1e300, 1e-60):
        with pytest.raises(ValueError):
            pack_kv_words(KvCodecFormat.K4V6, zeros, zeros, bad_f32_scale, 1.0)

    # Wrong byte length & wrong word count on unpack.
    with pytest.raises(ValueError, match="exactly 132 bytes"):
        unpack_kv_bytes(KvCodecFormat.K4V4, b"\x00" * 131)
    with pytest.raises(ValueError, match="exactly 42 uint32 words"):
        unpack_kv_words(KvCodecFormat.K4V6, [0] * 41)
    with pytest.raises(TypeError):
        unpack_kv_bytes(KvCodecFormat.K1V1, cast(Any, "not_bytes"))

    # Corrupted FP16 scale words (Inf, NaN, +0.0, negative) fail closed.
    for bad_u16 in (0x7C00, 0x7E00, 0x0000, 0xBC00):
        corrupt_k1v1 = [0] * 8 + [bad_u16 | (0x3C00 << 16)]
        with pytest.raises(ValueError, match="non-finite or non-positive"):
            unpack_kv_words(KvCodecFormat.K1V1, corrupt_k1v1)

    # Corrupted FP32 scale words in K4V6 fail closed.
    for bad_u32 in (0x7F800000, 0x7FC00000, 0x00000000, 0xBF800000):
        corrupt_k4v6 = [0] * 40 + [bad_u32, 0x3F800000]
        with pytest.raises(ValueError, match="non-finite or non-positive"):
            unpack_kv_words(KvCodecFormat.K4V6, corrupt_k4v6)


def test_planner_fails_closed_on_invalid_configs_and_inputs() -> None:
    with pytest.raises(ValueError):
        ModelKvConfig(model_name="   ")
    with pytest.raises(ValueError):
        ModelKvConfig(num_layers=0)
    with pytest.raises(ValueError):
        ModelKvConfig(num_kv_heads=-1)
    with pytest.raises(ValueError):
        ModelKvConfig(head_dim=cast(int, True))
    with pytest.raises(ValueError):
        ModelKvConfig(weight_budget_mib=-1.0)
    with pytest.raises(ValueError):
        ModelKvConfig(vram_mib=float("nan"))
    with pytest.raises(ValueError):
        ModelKvConfig(dram_bw_gb_s=float("inf"))
    with pytest.raises(ValueError, match="divisible by 32"):
        codec_bytes_per_kv_head(KvCodecFormat.K2V3, head_dim=80)
    with pytest.raises(ValueError, match="duplicate"):
        build_kv_regime_plan(context_lengths=(32_768, 32_768))
    with pytest.raises(ValueError, match="non-empty"):
        build_kv_regime_plan(context_lengths=())
    with pytest.raises(ValueError, match="Duplicate format"):
        build_kv_regime_plan(formats=(KvCodecFormat.K4V4, KvCodecFormat.K4V4))
    with pytest.raises(ValueError, match="zero or overflowing"):
        vector_kurtosis([0.0] * 16)


# ---------------------------------------------------------------------------
# 6. Pure-Stdlib, Zero-Assert, Package Exports & Isolated CLI Tests
# ---------------------------------------------------------------------------
def test_analyzer_is_pure_stdlib_and_zero_bare_asserts() -> None:
    source = ANALYZER_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=ANALYZER_SCRIPT.name)
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_nodes == [], (
        f"Analyzer must contain zero bare assert statements, found {len(assert_nodes)}"
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports disallowed in standalone analyzer"
            if node.module:
                top = node.module.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"


def test_analyzers_package_exports_new_symbols() -> None:
    required = (
        "SignFWHT128",
        "KvCodecFormat",
        "ScaleMode",
        "ModelKvConfig",
        "LLAMA3_8B_T4_CONFIG",
        "solve_quantization_scales",
        "quantize_symmetric_odd",
        "pack_kv_words",
        "unpack_kv_words",
        "pack_kv_bytes",
        "unpack_kv_bytes",
        "build_kv_regime_plan",
        "run_codec_selftest",
    )
    for name in required:
        assert name in analyzers.__all__
        assert hasattr(analyzers, name)


def test_run_codec_selftest_api() -> None:
    res = run_codec_selftest(seed=DEFAULT_SIGN_SEED)
    assert res["all_passed"] is True
    assert res["sign_fwht128"]["all_passed"] is True
    assert len(res["quantizers"]) == 5
    assert len(res["needle_softmax"]) == 5
    assert len(res["bitplane_codecs"]) == 6
    assert res["bitplane_codecs"]["k4v4"]["bytes_per_kv"] == 132
    assert res["bitplane_codecs"]["k4v6"]["bytes_per_kv"] == 168
    assert res["bitplane_codecs"]["k2v3"]["bytes_per_kv"] == 84
    assert res["bitplane_codecs"]["k2v2"]["bytes_per_kv"] == 68
    assert res["bitplane_codecs"]["k1v1"]["bytes_per_kv"] == 36


def test_cli_isolated_optimized_selftest_and_plan_json(tmp_path: Path) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    proc_st = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--codec-selftest",
            "--json",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_st.returncode == 0, proc_st.stderr
    st_payload = json.loads(proc_st.stdout, parse_constant=_reject_json_constant)
    assert st_payload["all_passed"] is True
    assert st_payload["sign_fwht128"]["basis_vectors_checked"] == 128

    proc_plan = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--plan",
            "--json",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_plan.returncode == 0, proc_plan.stderr
    plan_payload = json.loads(proc_plan.stdout, parse_constant=_reject_json_constant)
    assert (
        plan_payload["schema_version"]
        == "boylenet.turing.sm75_unbiased_kv_codec_planner.v1"
    )
    assert len(plan_payload["rows"]) == 42
    assert plan_payload["recommended_by_context"]["524288"] == "k2v2"
    assert plan_payload["recommended_by_context"]["1048576"] == "k1v1"

    # Combined mode with custom model parameters.
    proc_both = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--plan",
            "--codec-selftest",
            "--json",
            "--model-name",
            "Custom-7B",
            "--num-layers",
            "28",
            "--num-kv-heads",
            "4",
            "--head-dim",
            "128",
            "--weight-budget-mib",
            "4096",
            "--runtime-overhead-mib",
            "256",
            "--context-lengths",
            "32768,524288",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_both.returncode == 0, proc_both.stderr
    both_payload = json.loads(proc_both.stdout, parse_constant=_reject_json_constant)
    assert both_payload["codec_selftest"]["all_passed"] is True
    assert both_payload["plan"]["config"]["model_name"] == "Custom-7B"
    assert len(both_payload["plan"]["rows"]) == 14


def test_cli_markdown_output_and_fail_closed_arguments(tmp_path: Path) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc_md = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--codec-selftest",
            "--plan",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_md.returncode == 0, proc_md.stderr
    assert "SM75-UNBIASED-KV-CODEC-SELFTEST-PASS" in proc_md.stdout
    assert "Llama-3-8B" in proc_md.stdout

    invalid_arg_sets: tuple[list[str], ...] = (
        [],
        ["--json"],
        ["--plan", "--num-layers", "0"],
        ["--plan", "--vram-mib", "nan"],
        ["--plan", "--dram-bw-gb-s", "-10"],
        ["--plan", "--head-dim", "80"],
        ["--plan", "--context-lengths", "32768,32768"],
        ["--plan", "--context-lengths", "0"],
        ["--plan", "--context-lengths", "not_int"],
        ["--codec-selftest", "--seed", "-1"],
    )
    for bad_args in invalid_arg_sets:
        proc_bad = subprocess.run(
            [sys.executable, "-O", "-I", "-S", str(ANALYZER_SCRIPT), *bad_args],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode != 0, (
            f"CLI must fail closed on args {bad_args}, got rc=0"
        )


def test_cli_handles_broken_pipe_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenPipeStream(io.StringIO):
        def write(self, s: str) -> int:
            raise BrokenPipeError("simulated broken pipe")

    monkeypatch.setattr(sys, "stdout", _BrokenPipeStream())
    rc = main(["--plan", "--json"])
    assert rc == 0


# ---------------------------------------------------------------------------
# 7. R2 Hardening Regressions (Seeds, Overflow, BW Consistency, Nonblock/Full)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 8, 12, 14, 19, 42, 99, 228])
def test_run_codec_selftest_reliable_across_seed_sweep(seed: int) -> None:
    res = run_codec_selftest(seed=seed)
    assert res["all_passed"] is True
    assert res["seed"] == seed
    assert res["sign_fwht128"]["all_passed"] is True
    for bits in SUPPORTED_QUANT_BITS:
        key = f"{bits}bit"
        assert res["quantizers"][key]["ip_self_ip_rel_err"] <= 1e-12
        needle = res["needle_softmax"][key]
        assert abs(needle["ip_needle_logit"] - needle["ref_needle_logit"]) <= 1e-11
        assert needle["l2_needle_logit"] < needle["ref_needle_logit"]
        if bits <= 2:
            assert needle["ip_improves_l1"] is True


@pytest.mark.parametrize("seed", [0, 8, 14, 228])
def test_cli_codec_selftest_succeeds_across_problematic_seeds(
    seed: int, tmp_path: Path
) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--codec-selftest",
            "--json",
            "--seed",
            str(seed),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout, parse_constant=_reject_json_constant)
    assert payload["all_passed"] is True
    assert payload["seed"] == seed


def test_cli_catches_runtime_error_cleanly_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _boom(*, seed: int = DEFAULT_SIGN_SEED) -> dict[str, Any]:
        raise RuntimeError(f"synthetic selftest failure for seed={seed}")

    monkeypatch.setattr("analyzers.sm75_unbiased_kv_codec.run_codec_selftest", _boom)
    rc = main(["--codec-selftest", "--seed", "7"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "synthetic selftest failure for seed=7" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    "extreme_vec",
    [
        [1e-308, 0.0],
        [1e-307, 0.0],
        [1e154, 1e154],
    ],
)
@pytest.mark.parametrize("bits", SUPPORTED_QUANT_BITS)
def test_extreme_vectors_raise_value_error_not_overflow(
    extreme_vec: list[float], bits: int
) -> None:
    with pytest.raises(ValueError):
        quantize_symmetric_odd(extreme_vec, bits)
    with pytest.raises(ValueError):
        solve_quantization_scales(extreme_vec, [1.0, 1.0])


def test_vector_dot_and_kurtosis_convert_fsum_overflow_to_value_error() -> None:
    with pytest.raises(ValueError):
        vector_dot([1e154, 1e154], [1e154, 1e154])
    with pytest.raises(ValueError):
        vector_kurtosis([1e154, 1e154])


def test_planner_rejects_huge_contexts_and_extreme_weight_budgets(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        ModelKvConfig(weight_budget_mib=1e308)
    with pytest.raises(ValueError):
        ModelKvConfig(vram_mib=1e308)
    with pytest.raises(ValueError):
        ModelKvConfig(dram_bw_gb_s=1e308)

    # Bandwidth ceiling underflow to 0.0 must also fail closed with ValueError.
    tiny_bw_huge_wt = ModelKvConfig(
        weight_budget_mib=1e300,
        runtime_overhead_mib=0.0,
        dram_bw_gb_s=1e-30,
        measured_copy_bw_gb_s=1e-30,
    )
    with pytest.raises(ValueError, match=r"underflowed|overflowed"):
        plan_kv_regime_row(tiny_bw_huge_wt, KvCodecFormat.FP16, 32_768)

    for huge_ctx in (1 << 64, 10**308, 10**400):
        with pytest.raises(ValueError):
            plan_kv_regime_row(LLAMA3_8B_T4_CONFIG, KvCodecFormat.FP16, huge_ctx)
        with pytest.raises(ValueError):
            build_kv_regime_plan(context_lengths=(huge_ctx,))

    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for bad_cli in (
        ["--plan", "--json", "--weight-budget-mib", "1e308"],
        ["--plan", "--json", "--context-lengths", str(10**400)],
        ["--plan", "--json", "--context-lengths", str(1 << 64)],
    ):
        proc = subprocess.run(
            [sys.executable, "-O", "-I", "-S", str(ANALYZER_SCRIPT), *bad_cli],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (
            f"Expected rc=2 for {bad_cli}, got {proc.returncode}"
        )
        assert "Traceback" not in proc.stderr
        assert proc.stderr.strip() != ""


def test_dram_bw_and_measured_copy_bw_consistency(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="measured_copy_bw_gb_s"):
        ModelKvConfig(dram_bw_gb_s=200.0)
    with pytest.raises(ValueError, match="measured_copy_bw_gb_s"):
        ModelKvConfig(dram_bw_gb_s=200.0, measured_copy_bw_gb_s=200.1)

    equal_cfg = ModelKvConfig(dram_bw_gb_s=200.0, measured_copy_bw_gb_s=200.0)
    assert equal_cfg.measured_copy_bw_gb_s == 200.0

    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # Overriding --dram-bw-gb-s below default 241.54 without --measured-copy-bw-gb-s
    # scales measured_copy_bw_gb_s proportionally by 241.54/320.0.
    proc_scaled = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--plan",
            "--json",
            "--dram-bw-gb-s",
            "160",
            "--context-lengths",
            "32768",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_scaled.returncode == 0, proc_scaled.stderr
    scaled_payload = json.loads(
        proc_scaled.stdout, parse_constant=_reject_json_constant
    )
    expected_scaled = 160.0 * TESLA_T4_COPY_TO_PEAK_BW_RATIO
    assert math.isclose(
        scaled_payload["config"]["measured_copy_bw_gb_s"],
        expected_scaled,
        rel_tol=1e-12,
    )
    assert scaled_payload["config"]["measured_copy_bw_gb_s"] <= 160.0

    # Explicit valid --measured-copy-bw-gb-s is honored verbatim.
    proc_explicit = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--plan",
            "--json",
            "--dram-bw-gb-s",
            "200",
            "--measured-copy-bw-gb-s",
            "180",
            "--context-lengths",
            "32768",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_explicit.returncode == 0, proc_explicit.stderr
    explicit_payload = json.loads(
        proc_explicit.stdout, parse_constant=_reject_json_constant
    )
    assert explicit_payload["config"]["measured_copy_bw_gb_s"] == 180.0
    assert (
        explicit_payload["config"]["measured_copy_bw_gb_s"]
        < TESLA_T4_MEASURED_COPY_BW_GB_S
    )

    # Explicit --measured-copy-bw-gb-s > --dram-bw-gb-s fails closed with exit 2.
    proc_bad = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--plan",
            "--json",
            "--dram-bw-gb-s",
            "200",
            "--measured-copy-bw-gb-s",
            "250",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert "Traceback" not in proc_bad.stderr
    assert "measured_copy_bw_gb_s" in proc_bad.stderr


def test_markdown_custom_vram_renders_fits_target_and_disclosures(
    tmp_path: Path,
) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--plan",
            "--vram-mib",
            "24576",
            "--context-lengths",
            "131072",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Fits Target" in proc.stdout
    assert "embed_tokens" in proc.stdout
    assert "lm_head" in proc.stdout
    assert "5,540 MiB" in proc.stdout
    assert LLAMA3_8B_W4A16_WEIGHT_BUDGET_NOTE in proc.stdout
    # FP16 at 128K is 21,504 MiB: fits 24,576 MiB target (True) but not T4 usable (False).
    fp16_line = next(
        line for line in proc.stdout.splitlines() if line.startswith("| `fp16` |")
    )
    assert "| `True` | `False` |" in fp16_line

    # CLI --help also discloses embed_tokens + lm_head assumption and usable T4 VRAM.
    proc_help = subprocess.run(
        [sys.executable, "-O", "-I", "-S", str(ANALYZER_SCRIPT), "--help"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0
    assert "embed_tokens" in proc_help.stdout
    assert "15095.1" in proc_help.stdout
    assert "--measured-copy-bw-gb-s" in proc_help.stdout


def test_cli_nonblocking_4kib_pipe_emits_complete_valid_json(tmp_path: Path) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    r_fd, w_fd = os.pipe()
    f_setpipe_sz = getattr(fcntl, "F_SETPIPE_SZ", 1031)
    try:
        try:
            fcntl.fcntl(w_fd, f_setpipe_sz, 4096)
        except OSError:
            pass
        os.set_blocking(w_fd, False)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-O",
                "-I",
                "-S",
                str(ANALYZER_SCRIPT),
                "--plan",
                "--json",
            ],
            cwd=str(tmp_path),
            env=clean_env,
            stdout=w_fd,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
    finally:
        os.close(w_fd)

    chunks: list[bytes] = []
    try:
        while True:
            data = os.read(r_fd, 512)
            if not data:
                break
            chunks.append(data)
            time.sleep(0.002)
    finally:
        os.close(r_fd)

    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait(timeout=15)
    assert rc == 0, stderr_bytes.decode("utf-8", errors="replace")
    assert stderr_bytes == b""
    raw_json = b"".join(chunks).decode("utf-8")
    assert len(raw_json) > 8_192
    payload = json.loads(raw_json, parse_constant=_reject_json_constant)
    assert (
        payload["schema_version"] == "boylenet.turing.sm75_unbiased_kv_codec_planner.v1"
    )
    assert len(payload["rows"]) == 42


def test_safe_write_stdout_nonblocking_timeout_fails_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    r_fd, w_fd = os.pipe()
    f_setpipe_sz = getattr(fcntl, "F_SETPIPE_SZ", 1031)
    try:
        try:
            fcntl.fcntl(w_fd, f_setpipe_sz, 4096)
        except OSError:
            pass
        os.set_blocking(w_fd, False)
        # Keep reader open without draining so writer fills pipe and hits timeout.
        stop_evt = threading.Event()

        def _hold_reader() -> None:
            stop_evt.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_reader, daemon=True)
        holder.start()
        try:
            with os.fdopen(w_fd, "w", encoding="utf-8", closefd=False) as fake_out:
                monkeypatch.setattr(sys, "stdout", fake_out)
                rc = _safe_write_stdout("A" * 131_072, nonblock_timeout_s=0.05)
        finally:
            stop_evt.set()
            holder.join(timeout=2.0)
    finally:
        os.close(w_fd)
        os.close(r_fd)

    captured = capsys.readouterr()
    assert rc == 2
    assert "timed out" in captured.err
    assert "Traceback" not in captured.err


def test_cli_dev_full_fails_closed_exit_2_without_traceback(tmp_path: Path) -> None:
    dev_full = Path("/dev/full")
    if not dev_full.exists():
        pytest.skip("/dev/full not available on this platform")
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    with dev_full.open("wb") as sink:
        proc = subprocess.run(
            [
                sys.executable,
                "-O",
                "-I",
                "-S",
                str(ANALYZER_SCRIPT),
                "--plan",
                "--json",
            ],
            cwd=str(tmp_path),
            env=clean_env,
            stdout=sink,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "Exception ignored" not in proc.stderr
    assert proc.stderr.strip() != ""
