# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit, adversarial, anti-forgery, Rust-parity, and residency
tests for Turing (sm_75) K1V2-s_cn (52 B/kv), zero-calibration sigma_perp
heterogeneous KV layer allocator, and 512K/768K/1M Tesla T4 residency planner.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import math
import os
import struct
import subprocess
import sys
from collections import UserDict
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self, cast

import pytest

import analyzers
from analyzers.hetero_allocator import (
    DEFAULT_HOT_WINDOW_TOKENS,
    DEFAULT_MIXED_PRECISION_CONTEXTS,
    K1V1_CN_BYTES_PER_KV_128,
    K1V2_CN_BYTES_PER_KV_128,
    K2V2_BYTES_PER_KV_128,
    K3V2_BYTES_PER_KV_128,
    LLAMA3_8B_HIDDEN_SIZE,
    LLAMA3_8B_T4_MIXED_PRECISION_CONFIG,
    LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB,
    LLAMA3_8B_VOCAB_SIZE,
    ORTHOGONAL_NOISE_FACTOR_1BIT,
    PARETO_REGIME_HETERO_BUDGET,
    PARETO_REGIME_UNIFORM_K1V1,
    PARETO_REGIME_UNIFORM_K1V2,
    PARETO_REGIME_UNIFORM_K2V2,
    PARETO_REGIME_UNIFORM_K3V2,
    SQRT_HALF_PI,
    HeteroAllocationPlan,
    HeteroLayerFormat,
    HeteroSchedulePreset,
    LayerFormatAssignment,
    MixedPrecisionResidencyConfig,
    MixedPrecisionResidencyRow,
    allocate_hetero_layers,
    build_mixed_precision_residency_plan,
    compute_layer_sigma_perp_scores,
    compute_untied_fp16_embeddings_mib,
    decode_k1v1_cn_pair,
    decode_k1v2_cn_pair,
    default_analytical_sigma_perp_profile,
    encode_k1v1_cn_pair,
    encode_k1v2_cn_pair,
    hetero_format_bytes_per_kv,
    hetero_format_to_codec_format,
    main,
    pack_k1v2_cn_bytes,
    pack_k1v2_cn_words,
    plan_mixed_precision_residency_row,
    run_hetero_selftest,
    scale_k1_cn,
    unpack_k1v2_cn_bytes,
    unpack_k1v2_cn_words,
)
from analyzers.sm75_1bit_scale_estimators import (
    one_bit_sign_levels,
    scale_uip_damped,
)
from analyzers.sm75_unbiased_kv_codec import (
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    HEAD_DIM_128,
    TESLA_T4_REPORTED_VRAM_MIB,
    TESLA_T4_USABLE_VRAM_MIB,
    KvCodecFormat,
    ScaleMode,
    SignFWHT128,
    build_kv_regime_plan,
    codec_bytes_per_kv_head,
    encode_kv_pair,
    get_codec_layout,
    pack_kv_bytes,
    quantize_symmetric_odd,
    unpack_kv_bytes,
    vector_l2_norm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HETERO_SCRIPT = REPO_ROOT / "analyzers" / "hetero_allocator.py"
RUST_HETERO_TESTS = (
    REPO_ROOT / "transport" / "mag_roce_kv" / "tests" / "hetero_bitplane_tests.rs"
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token!r}")


def _sm64(seed: int) -> int:
    z = (seed + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _gen_sm64_codes(seed_base: int, mask: int) -> tuple[int, ...]:
    return tuple(_sm64(seed_base + i) & mask for i in range(HEAD_DIM_128))


# ---------------------------------------------------------------------------
# 1. K1V2-s_cn (52 B/kv) & K1V1-s_cn (36 B/kv) Codec + Rust Bitplane Parity
# ---------------------------------------------------------------------------
def test_k1v2_cn_layout_and_dimensions() -> None:
    spec = get_codec_layout(KvCodecFormat.K1V2_CN)
    assert spec.k_bits == 1
    assert spec.v_bits == 2
    assert spec.k_plane_bits == (1,)
    assert spec.v_plane_bits == (2,)
    assert spec.k_words == 4
    assert spec.v_words == 8
    assert spec.scale_words == 1
    assert spec.scale_dtype == "fp16_half2"
    assert spec.total_words == 13
    assert spec.bytes_per_kv == 52
    assert spec.zero_shuffle_bitplanes is True
    assert math.isclose(spec.compression_vs_fp16_x, 512.0 / 52.0, rel_tol=1e-14)

    # Multi-dimension bitplane sizing
    assert codec_bytes_per_kv_head(KvCodecFormat.K1V2_CN, 32) == 16
    assert codec_bytes_per_kv_head(KvCodecFormat.K1V2_CN, 64) == 28
    assert codec_bytes_per_kv_head(KvCodecFormat.K1V2_CN, 128) == 52
    assert codec_bytes_per_kv_head(KvCodecFormat.K1V2_CN, 256) == 100

    assert hetero_format_bytes_per_kv(HeteroLayerFormat.K3V2) == K3V2_BYTES_PER_KV_128
    assert hetero_format_bytes_per_kv(HeteroLayerFormat.K2V2) == K2V2_BYTES_PER_KV_128
    assert (
        hetero_format_bytes_per_kv(HeteroLayerFormat.K1V2_CN)
        == K1V2_CN_BYTES_PER_KV_128
    )
    assert (
        hetero_format_bytes_per_kv(HeteroLayerFormat.K1V1_CN)
        == K1V1_CN_BYTES_PER_KV_128
    )
    assert (
        hetero_format_to_codec_format(HeteroLayerFormat.K1V2_CN)
        == KvCodecFormat.K1V2_CN
    )


def test_scale_k1_cn_exact_identity_overflow_safety_and_parity() -> None:
    vec = tuple(math.sin((i + 1) * 1.13) - 0.25 for i in range(HEAD_DIM_128))
    c = one_bit_sign_levels(vec)
    for gamma in (1.0, 0.85, 0.5, 0.25):
        s_cn = scale_k1_cn(vec, gamma=gamma)
        expected = gamma * SQRT_HALF_PI * vector_l2_norm(vec) / math.sqrt(HEAD_DIM_128)
        assert math.isclose(s_cn, expected, rel_tol=1e-14)
        assert math.isclose(
            s_cn, scale_uip_damped(vec, c, gamma, mode="cn"), rel_tol=1e-14
        )

    # Zero-division & overflow-safe near DBL_MAX where x*x or sum(|x|) overflows!
    huge_two = [1.0e308, 1.0e308] + [0.0] * (HEAD_DIM_128 - 2)
    s_huge = scale_k1_cn(huge_two, gamma=1.0)
    assert math.isfinite(s_huge) and s_huge > 0.0
    expected_huge = (
        math.hypot(1.0e308, 1.0e308) / math.sqrt(HEAD_DIM_128)
    ) * SQRT_HALF_PI
    assert math.isclose(s_huge, expected_huge, rel_tol=1e-14)

    # Single-coordinate near-DBL_MAX stays finite at D=128
    spike = [1.7e308] + [0.0] * (HEAD_DIM_128 - 1)
    assert math.isfinite(scale_k1_cn(spike, gamma=1.0))

    # Exact IEEE-754 binary64 bit-parity with Rust scale_k1_cn_f64 across
    # near-DBL_MAX dense vectors and subnormal-input -> normal-output boundary.
    rust_source = RUST_HETERO_TESTS.read_text(encoding="utf-8")
    parity_cases = (
        ([1.0e308] * HEAD_DIM_128, 1.0, 0x7FE64F4A9BCFDB1E, "0x7fe6_4f4a_9bcf_db1e"),
        ([1.7e308] * HEAD_DIM_128, 0.5, 0x7FE2F6990470AD73, "0x7fe2_f699_0470_ad73"),
        ([1.8e-308], 1.0, 0x001038DDCC9960A0, "0x0010_38dd_cc99_60a0"),
    )
    for vec_case, g_case, expected_bits, rust_lit in parity_cases:
        val = scale_k1_cn(vec_case, gamma=g_case)
        assert math.isfinite(val) and val >= sys.float_info.min
        actual_bits = struct.unpack("<Q", struct.pack("<d", val))[0]
        assert actual_bits == expected_bits
        assert rust_lit in rust_source

    # 1D overflow and final subnormal result fail closed
    with pytest.raises(ValueError):
        scale_k1_cn([1.7e308], gamma=1.0)
    with pytest.raises(ValueError):
        scale_k1_cn([1.5e-308], gamma=1.0)


def test_encode_kv_pair_k1v2_cn_matches_encode_k1v2_cn_pair_byte_for_byte() -> None:
    tf = SignFWHT128(seed=42)
    v = tuple(math.cos((i + 3) * 0.43) * 2.0 for i in range(HEAD_DIM_128))

    # 1-sparse spikes: unbounded UIP (<k, c> division) would inflate scale by ~9.03x.
    for spike_val in (1.0, -7.5):
        k_spike = [spike_val] + [0.0] * (HEAD_DIM_128 - 1)
        via_generic = encode_kv_pair(k_spike, v, KvCodecFormat.K1V2_CN)
        via_cn = encode_k1v2_cn_pair(k_spike, v, gamma=1.0)
        assert via_generic == via_cn
        rec = unpack_kv_bytes(KvCodecFormat.K1V2_CN, via_generic)
        expected_s_cn = abs(spike_val) * SQRT_HALF_PI / math.sqrt(HEAD_DIM_128)
        assert rec.k_scale == pytest.approx(expected_s_cn, rel=1e-3)
        # Confirm strictly bounded away from unbounded UIP scale (= abs(spike_val)).
        assert rec.k_scale < abs(spike_val) * 0.2

        # With FWHT rotation on spike as well
        assert encode_kv_pair(
            k_spike, v, KvCodecFormat.K1V2_CN, transform=tf
        ) == encode_k1v2_cn_pair(k_spike, v, gamma=1.0, transform=tf)

    # Smooth vectors (rotated & unrotated) match byte-for-byte
    k_smooth = tuple(math.sin((i + 1) * 0.77) * 1.5 for i in range(HEAD_DIM_128))
    assert encode_kv_pair(k_smooth, v, KvCodecFormat.K1V2_CN) == encode_k1v2_cn_pair(
        k_smooth, v, gamma=1.0
    )
    assert encode_kv_pair(
        k_smooth, v, KvCodecFormat.K1V2_CN, transform=tf
    ) == encode_k1v2_cn_pair(k_smooth, v, gamma=1.0, transform=tf)

    # Explicit scale_mode / v_scale_mode / transform validation
    with pytest.raises(TypeError):
        encode_kv_pair(
            k_smooth, v, KvCodecFormat.K1V2_CN, scale_mode=cast(ScaleMode, "bad")
        )
    with pytest.raises(TypeError):
        encode_kv_pair(
            k_smooth, v, KvCodecFormat.K1V2_CN, v_scale_mode=cast(ScaleMode, "bad")
        )
    with pytest.raises(TypeError):
        encode_kv_pair(k_smooth, v, KvCodecFormat.K1V2_CN, transform=cast(Any, "bad"))
    with pytest.raises(ValueError):
        encode_kv_pair([0.0] * HEAD_DIM_128, v, KvCodecFormat.K1V2_CN)


@pytest.mark.parametrize(
    ("bad_vec", "gamma"),
    [
        ([], 1.0),
        ([0.0] * HEAD_DIM_128, 1.0),
        ([math.nan] + [1.0] * 127, 1.0),
        ([math.inf] + [1.0] * 127, 1.0),
        ([-math.inf] + [1.0] * 127, 1.0),
        ([10**400] + [1.0] * 127, 1.0),
        ([True] + [1.0] * 127, 1.0),
        ([False] + [1.0] * 127, 1.0),
        ([5e-324] * HEAD_DIM_128, 1.0),
        ([1.797e308] * HEAD_DIM_128, 1.0),
        ([1.0, -2.0], 0.0),
        ([1.0, -2.0], -0.25),
        ([1.0, -2.0], 1.01),
        ([1.0, -2.0], math.nan),
        ([1.0, -2.0], math.inf),
        ([1.0, -2.0], 10**400),
        ([1.0, -2.0], cast(float, True)),
    ],
)
def test_scale_k1_cn_adversarial_fail_closed(bad_vec: list[Any], gamma: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        scale_k1_cn(bad_vec, gamma=gamma)


def test_k1v2_cn_and_k1v1_cn_encode_decode_scales_and_rotation() -> None:
    tf = SignFWHT128(seed=42)
    k = tuple(math.sin((i + 1) * 0.77) * 1.5 for i in range(HEAD_DIM_128))
    v = tuple(math.cos((i + 3) * 0.43) * 2.0 for i in range(HEAD_DIM_128))

    for gamma in (1.0, 0.75):
        raw_52 = encode_k1v2_cn_pair(k, v, gamma=gamma, transform=tf)
        assert len(raw_52) == 52
        rec_52 = unpack_k1v2_cn_bytes(raw_52)
        expected_k_scale = scale_k1_cn(tf.forward(k), gamma=gamma)
        expected_v_scale = quantize_symmetric_odd(tf.forward(v), 2).scales.s_l2
        assert rec_52.k_scale == pytest.approx(expected_k_scale, rel=1e-3)
        assert rec_52.v_scale == pytest.approx(expected_v_scale, rel=1e-3)

        k_hat, v_hat = decode_k1v2_cn_pair(raw_52, transform=tf)
        assert len(k_hat) == HEAD_DIM_128 and len(v_hat) == HEAD_DIM_128
        # Constant-norm identity: ||k_hat||_2 == gamma * sqrt(pi/2) * ||k||_2 (within FP16 scale step)
        assert vector_l2_norm(k_hat) == pytest.approx(
            gamma * SQRT_HALF_PI * vector_l2_norm(k), rel=1e-3
        )

        raw_36 = encode_k1v1_cn_pair(k, v, gamma=gamma, transform=tf)
        assert len(raw_36) == 36
        rec_36 = unpack_kv_bytes(KvCodecFormat.K1V1, raw_36)
        assert rec_36.k_scale == pytest.approx(expected_k_scale, rel=1e-3)
        expected_v1_scale = quantize_symmetric_odd(tf.forward(v), 1).scales.s_l2
        assert rec_36.v_scale == pytest.approx(expected_v1_scale, rel=1e-3)
        k1_hat, v1_hat = decode_k1v1_cn_pair(raw_36, transform=tf)
        assert len(k1_hat) == HEAD_DIM_128 and len(v1_hat) == HEAD_DIM_128

    # Unrotated path + refine_steps
    raw_unrot = encode_k1v2_cn_pair(k, v, gamma=0.9, v_refine_steps=2)
    assert len(raw_unrot) == 52
    k_u, v_u = decode_k1v2_cn_pair(raw_unrot)
    assert len(k_u) == HEAD_DIM_128 and len(v_u) == HEAD_DIM_128

    # Invalid transform type rejected
    with pytest.raises(TypeError):
        encode_k1v2_cn_pair(k, v, transform=cast(Any, "bad"))
    with pytest.raises(TypeError):
        decode_k1v2_cn_pair(raw_unrot, transform=cast(Any, 123))
    with pytest.raises(TypeError):
        encode_k1v1_cn_pair(k, v, transform=cast(Any, object()))
    with pytest.raises(TypeError):
        decode_k1v1_cn_pair(b"\x00" * 36, transform=cast(Any, object()))


def test_python_rust_exact_bitplane_golden_parity_all_four_formats() -> None:
    rust_source = RUST_HETERO_TESTS.read_text(encoding="utf-8")
    cases = (
        (KvCodecFormat.K3V2, 7, 3, 84, 21),
        (KvCodecFormat.K2V2, 3, 3, 68, 17),
        (KvCodecFormat.K1V2_CN, 1, 3, 52, 13),
        (KvCodecFormat.K1V1, 1, 1, 36, 9),
    )
    for fmt, kmask, vmask, expected_bytes, expected_words in cases:
        k_codes = _gen_sm64_codes(1000, kmask)
        v_codes = _gen_sm64_codes(2000, vmask)
        payload = pack_kv_bytes(fmt, k_codes, v_codes, 0.375, 1.625)
        assert len(payload) == expected_bytes
        assert payload.hex() in rust_source, f"Missing Rust parity hex for {fmt.value}"
        rec = unpack_kv_bytes(fmt, payload)
        assert rec.k_codes == k_codes
        assert rec.v_codes == v_codes
        assert (rec.k_scale, rec.v_scale) == (0.375, 1.625)

        if fmt == KvCodecFormat.K1V2_CN:
            words = pack_k1v2_cn_words(k_codes, v_codes, 0.375, 1.625)
            assert len(words) == expected_words
            assert unpack_k1v2_cn_words(words) == rec
            assert pack_k1v2_cn_bytes(k_codes, v_codes, 0.375, 1.625) == payload
            assert unpack_k1v2_cn_bytes(bytearray(payload)) == rec
            assert unpack_k1v2_cn_bytes(memoryview(payload)) == rec


# ---------------------------------------------------------------------------
# 2. Zero-Calibration sigma_perp-Guided Heterogeneous Layer Allocator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("preset", "expected_avg", "expected_counts"),
    [
        (
            HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1,
            48.0,
            {"k3v2": 8, "k2v2": 0, "k1v2_cn": 0, "k1v1_cn": 24},
        ),
        (
            HeteroSchedulePreset.UNIFORM_K1V2_CN,
            52.0,
            {"k3v2": 0, "k2v2": 0, "k1v2_cn": 32, "k1v1_cn": 0},
        ),
        (
            HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1,
            60.0,
            {"k3v2": 16, "k2v2": 0, "k1v2_cn": 0, "k1v1_cn": 16},
        ),
        (
            HeteroSchedulePreset.TOP25_K3V2_MID50_K2V2_BOT25_K1V1,
            64.0,
            {"k3v2": 8, "k2v2": 16, "k1v2_cn": 0, "k1v1_cn": 8},
        ),
        (
            HeteroSchedulePreset.UNIFORM_K2V2,
            68.0,
            {"k3v2": 0, "k2v2": 32, "k1v2_cn": 0, "k1v1_cn": 0},
        ),
        (
            HeteroSchedulePreset.UNIFORM_K1V1_CN,
            36.0,
            {"k3v2": 0, "k2v2": 0, "k1v2_cn": 0, "k1v1_cn": 32},
        ),
        (
            HeteroSchedulePreset.UNIFORM_K3V2,
            84.0,
            {"k3v2": 32, "k2v2": 0, "k1v2_cn": 0, "k1v1_cn": 0},
        ),
    ],
)
def test_named_hetero_schedules_exact_bytes_and_layer_counts(
    preset: HeteroSchedulePreset,
    expected_avg: float,
    expected_counts: dict[str, int],
) -> None:
    scores = default_analytical_sigma_perp_profile(32)
    plan = allocate_hetero_layers(scores, num_layers=32, schedule=preset)
    assert plan.num_layers == 32
    assert plan.avg_bytes_per_kv == expected_avg
    assert plan.total_bytes_per_kv_across_layers == int(expected_avg * 32)
    assert plan.format_counts == expected_counts
    assert len(plan.assignments) == 32
    assert tuple(a.layer_index for a in plan.assignments) == tuple(range(32))

    # Monotonicity: higher sigma_perp never receives fewer bytes/kv
    for a in plan.assignments:
        for b in plan.assignments:
            if a.sigma_perp > b.sigma_perp:
                assert a.bytes_per_kv >= b.bytes_per_kv

    # String preset accepted identically
    plan_str = allocate_hetero_layers(scores, schedule=preset.value)
    assert plan_str == plan


def test_deterministic_sigma_perp_tie_breaking_and_layer_ordering() -> None:
    # Equal sigma_perp values break ties deterministically by lower layer index first.
    scores = [1.0, 2.5, 2.5, 0.8, 2.5, 0.8, 0.8, 0.8]
    plan = allocate_hetero_layers(
        scores, num_layers=8, schedule=HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1
    )
    assert plan.avg_bytes_per_kv == 48.0
    # Top 2 (25% of 8) must be layers 1 and 2 (both 2.5, lower index wins over layer 4).
    k3_layers = [
        a.layer_index for a in plan.assignments if a.fmt == HeteroLayerFormat.K3V2
    ]
    assert k3_layers == [1, 2]
    assert plan.assignments[1].sigma_perp_rank == 0
    assert plan.assignments[2].sigma_perp_rank == 1
    assert plan.assignments[4].sigma_perp_rank == 2


def test_budget_driven_allocator_honors_pareto_regime_and_exact_budgets() -> None:
    scores = default_analytical_sigma_perp_profile(32)

    # >= 68 B/kv recommends uniform_k2v2 (avoids 1-bit cliffs)
    for budget in (68.0, 72.0, 84.0):
        plan = allocate_hetero_layers(scores, target_bytes_per_kv=budget)
        assert plan.schedule_name == HeteroSchedulePreset.UNIFORM_K2V2.value
        assert plan.avg_bytes_per_kv == 68.0
        assert plan.pareto_regime == PARETO_REGIME_UNIFORM_K2V2
        assert (
            "uniform_k2v2" in plan.pareto_guidance.lower()
            or "uniform k2v2" in plan.pareto_guidance.lower()
        )
        assert all(a.fmt == HeteroLayerFormat.K2V2 for a in plan.assignments)

    # 48..64 B/kv selects sigma_perp-guided heterogeneous schedules <= target
    for budget in (64.0, 62.0, 60.0, 56.0, 52.0, 48.0, 44.0):
        plan = allocate_hetero_layers(scores, target_bytes_per_kv=budget)
        assert plan.avg_bytes_per_kv <= budget
        assert plan.avg_bytes_per_kv == sum(plan.layer_bytes_per_kv) / 32.0
        assert plan.pareto_regime == PARETO_REGIME_HETERO_BUDGET
        for a in plan.assignments:
            for b in plan.assignments:
                if a.sigma_perp > b.sigma_perp:
                    assert a.bytes_per_kv >= b.bytes_per_kv

    # Exact canonical targets match canonical presets (while 60 B/kv budget mode
    # monotonically upgrades 12 layers to K2V2 instead of jumping 1-bit count up)
    p48 = allocate_hetero_layers(scores, target_bytes_per_kv=48.0)
    assert p48.schedule_name == HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1.value
    assert p48.avg_bytes_per_kv == 48.0
    p60 = allocate_hetero_layers(scores, target_bytes_per_kv=60.0)
    assert p60.avg_bytes_per_kv == 60.0
    assert p60.format_counts == {"k3v2": 8, "k2v2": 12, "k1v2_cn": 0, "k1v1_cn": 12}
    p60_preset = allocate_hetero_layers(
        scores, schedule=HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1
    )
    assert p60_preset.schedule_name == HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1.value
    assert p60_preset.format_counts == {
        "k3v2": 16,
        "k2v2": 0,
        "k1v2_cn": 0,
        "k1v1_cn": 16,
    }
    p64 = allocate_hetero_layers(scores, target_bytes_per_kv=64.0)
    assert (
        p64.schedule_name == HeteroSchedulePreset.TOP25_K3V2_MID50_K2V2_BOT25_K1V1.value
    )
    assert p64.avg_bytes_per_kv == 64.0
    p36 = allocate_hetero_layers(scores, target_bytes_per_kv=36.0)
    assert p36.schedule_name == HeteroSchedulePreset.UNIFORM_K1V1_CN.value
    assert p36.pareto_regime == PARETO_REGIME_UNIFORM_K1V1

    # Explicit uniform schedules report their exact Pareto regimes
    assert (
        allocate_hetero_layers(
            scores, schedule=HeteroSchedulePreset.UNIFORM_K1V2_CN
        ).pareto_regime
        == PARETO_REGIME_UNIFORM_K1V2
    )
    assert (
        allocate_hetero_layers(
            scores, schedule=HeteroSchedulePreset.UNIFORM_K3V2
        ).pareto_regime
        == PARETO_REGIME_UNIFORM_K3V2
    )


def test_target_budget_sweep_monotonic_1bit_layer_count() -> None:
    # Exhaustive 1-byte total step sweep across 36..84 B/kv for 32 layers at D=128
    # (specifically including the former 59.96875 -> 60.0 jump).
    scores_32 = default_analytical_sigma_perp_profile(32)
    prev_1bit = 32
    for total_bytes in range(36 * 32, 84 * 32 + 1):
        budget = total_bytes / 32.0
        plan = allocate_hetero_layers(scores_32, target_bytes_per_kv=budget)
        cur_1bit = plan.k1v2_cn_layers + plan.k1v1_cn_layers
        assert cur_1bit <= prev_1bit, (
            f"1-bit layer count increased from {prev_1bit} to {cur_1bit} at budget={budget}"
        )
        assert plan.avg_bytes_per_kv <= budget
        prev_1bit = cur_1bit
    assert prev_1bit == 0

    # Specifically assert the 59.96875 -> 60.0 boundary decreases 1-bit count (13 -> 12).
    p_before = allocate_hetero_layers(scores_32, target_bytes_per_kv=59.96875)
    p_at_60 = allocate_hetero_layers(scores_32, target_bytes_per_kv=60.0)
    assert (p_before.k1v2_cn_layers + p_before.k1v1_cn_layers) == 13
    assert (p_at_60.k1v2_cn_layers + p_at_60.k1v1_cn_layers) == 12

    # Monotonicity also holds across small/non-divisible layer counts and head_dim=64.
    for n_layers in (1, 2, 3, 4, 5, 6, 7, 8, 12):
        sc = default_analytical_sigma_perp_profile(n_layers)
        for head_dim in (64, 128):
            b_min = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V1_CN, head_dim)
            b_max = hetero_format_bytes_per_kv(HeteroLayerFormat.K3V2, head_dim)
            prev = n_layers
            for total_b in range(b_min * n_layers, b_max * n_layers + 1):
                plan = allocate_hetero_layers(
                    sc, target_bytes_per_kv=total_b / float(n_layers), head_dim=head_dim
                )
                cur = plan.k1v2_cn_layers + plan.k1v1_cn_layers
                assert cur <= prev
                prev = cur
            assert prev == 0


def test_compute_layer_sigma_perp_scores_and_adversarial_inputs() -> None:
    q = [1.5, 2.0, 0.8]
    k = [0.6, 1.2, 0.5]
    scores = compute_layer_sigma_perp_scores(q, k, gamma=0.9)
    assert len(scores) == 3
    for s, qi, ki in zip(scores, q, k):
        assert math.isclose(
            s, 0.9 * ORTHOGONAL_NOISE_FACTOR_1BIT * qi * ki, rel_tol=1e-14
        )

    for bad_q, bad_k, bad_g in (
        ([], [], 1.0),
        ([1.0], [1.0, 2.0], 1.0),
        ([0.0], [1.0], 1.0),
        ([-1.0], [1.0], 1.0),
        ([math.nan], [1.0], 1.0),
        ([math.inf], [1.0], 1.0),
        ([10**400], [1.0], 1.0),
        ([True], [1.0], 1.0),
        ([1e200], [1e200], 1.0),
        ([1.0], [1.0], 0.0),
        ([1.0], [1.0], 1.1),
    ):
        with pytest.raises((TypeError, ValueError)):
            compute_layer_sigma_perp_scores(
                cast(Any, bad_q), cast(Any, bad_k), gamma=bad_g
            )


@pytest.mark.parametrize(
    "bad_scores",
    [
        [],
        [math.nan, 1.0],
        [math.inf, 1.0],
        [-math.inf, 1.0],
        [0.0, 1.0],
        [-0.5, 1.0],
        [10**400, 1.0],
        [True, 1.0],
        [False, 1.0],
        [5e-324, 1.0],
        "1.0,2.0",
    ],
)
def test_allocator_fails_closed_on_adversarial_sigma_perp(bad_scores: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        allocate_hetero_layers(bad_scores, target_bytes_per_kv=48.0)


def test_allocator_argument_validation_fails_closed() -> None:
    scores = [1.5, 1.2, 0.9, 0.7]
    # Neither or both budget/schedule
    with pytest.raises(ValueError):
        allocate_hetero_layers(scores)
    with pytest.raises(ValueError):
        allocate_hetero_layers(
            scores, target_bytes_per_kv=48.0, schedule=HeteroSchedulePreset.UNIFORM_K2V2
        )
    # Budget below minimum 36 B/kv
    with pytest.raises(ValueError):
        allocate_hetero_layers(scores, target_bytes_per_kv=35.99)
    # Unknown schedule / bad type
    with pytest.raises(ValueError):
        allocate_hetero_layers(scores, schedule="k9v9_magic")
    with pytest.raises(TypeError):
        allocate_hetero_layers(scores, schedule=cast(Any, 48))
    # num_layers mismatch / bool-as-int
    with pytest.raises(ValueError):
        allocate_hetero_layers(scores, num_layers=8, target_bytes_per_kv=48.0)
    with pytest.raises(ValueError):
        allocate_hetero_layers(
            scores, num_layers=cast(int, True), target_bytes_per_kv=48.0
        )
    # Bad head_dim
    with pytest.raises(ValueError):
        allocate_hetero_layers(scores, target_bytes_per_kv=48.0, head_dim=80)


# ---------------------------------------------------------------------------
# 3. dataclasses.replace() Anti-Forgery Invariants (Py 3.12+3.13+3.14 safe)
# ---------------------------------------------------------------------------
def test_dataclasses_replace_anti_forgery_layer_assignment() -> None:
    valid = LayerFormatAssignment(
        layer_index=0,
        sigma_perp=1.25,
        sigma_perp_rank=0,
        fmt=HeteroLayerFormat.K3V2,
        bytes_per_kv=84,
    )
    forged_updates: tuple[dict[str, Any], ...] = (
        {"bytes_per_kv": 36},
        {"bytes_per_kv": 85},
        {"bytes_per_kv": True},
        {"fmt": HeteroLayerFormat.K1V1_CN},
        {"fmt": "k3v2"},  # bare string spoofing Enum
        {"fmt": "k9v9"},
        {"fmt": None},
        {"layer_index": -1},
        {"layer_index": True},
        {"sigma_perp": 0.0},
        {"sigma_perp": -1.0},
        {"sigma_perp": math.nan},
        {"sigma_perp": math.inf},
        {"sigma_perp": 10**400},
        {"sigma_perp": True},
        {"sigma_perp_rank": -1},
        {"sigma_perp_rank": True},
        {"head_dim": 64},  # mismatches 84 B/kv
        {"head_dim": 80},
    )
    for patch in forged_updates:
        with pytest.raises((TypeError, ValueError)):
            dataclasses.replace(valid, **patch)


def test_dataclasses_replace_anti_forgery_allocation_plan() -> None:
    scores = [2.0, 1.5, 1.0, 0.5]
    plan = allocate_hetero_layers(scores, num_layers=4, target_bytes_per_kv=48.0)
    assert plan.avg_bytes_per_kv == 48.0

    # Deep immutability: mutating returned dict never mutates plan
    counts_copy = plan.format_counts
    counts_copy["k3v2"] = 999
    assert plan.format_counts["k3v2"] == 1

    # Duplicate layer index 0 + missing layer 1
    dup_layer0 = dataclasses.replace(plan.assignments[1], layer_index=0)
    bad_dup = (
        plan.assignments[0],
        dup_layer0,
        plan.assignments[2],
        plan.assignments[3],
    )
    # Reordered layers
    bad_order = (
        plan.assignments[1],
        plan.assignments[0],
        plan.assignments[2],
        plan.assignments[3],
    )
    # Forged sigma_perp_rank swap
    bad_rank = (
        dataclasses.replace(plan.assignments[0], sigma_perp_rank=1),
        dataclasses.replace(plan.assignments[1], sigma_perp_rank=0),
        plan.assignments[2],
        plan.assignments[3],
    )
    # Inverted monotonicity: rank 0 gets 36 B (K1V1) while rank 3 gets 84 B (K3V2)
    inverted_mono = (
        dataclasses.replace(
            plan.assignments[0], fmt=HeteroLayerFormat.K1V1_CN, bytes_per_kv=36
        ),
        plan.assignments[1],
        plan.assignments[2],
        dataclasses.replace(
            plan.assignments[3], fmt=HeteroLayerFormat.K3V2, bytes_per_kv=84
        ),
    )

    forged_patches: tuple[dict[str, Any], ...] = (
        {"avg_bytes_per_kv": 47.0},
        {"avg_bytes_per_kv": 48.0001},
        {"avg_bytes_per_kv": math.nan},
        {"avg_bytes_per_kv": True},
        {"total_bytes_per_kv_across_layers": 180},
        {"total_bytes_per_kv_across_layers": True},
        {"k3v2_layers": 0, "k1v1_cn_layers": 4},
        {"k3v2_layers": True},
        {"num_layers": 5},
        {"num_layers": True},
        {"target_bytes_per_kv": 47.5},  # avg 48.0 > 47.5
        {"target_bytes_per_kv": 10**400},
        {"assignments": bad_dup},
        {"assignments": bad_order},
        {"assignments": bad_rank},
        {"assignments": inverted_mono},
        {"assignments": list(plan.assignments)},  # mutable list rejected
        {"assignments": plan.assignments[:3]},  # missing layer
        {"assignments": ("not_an_assignment",) * 4},
        {"pareto_regime": "fabricated_regime"},
        {"pareto_regime": PARETO_REGIME_UNIFORM_K2V2},  # forged on 48 B/kv plan
        {"pareto_guidance": "   "},
        {"pareto_guidance": "forged guidance ignoring 1-bit cliffs"},
        {"schedule_name": ""},
        {"schedule_name": "uniform_k2v2"},  # preset mismatch on 48 B/kv plan
        {"schedule_name": "UNIFORM_K2V2"},  # non-canonical case spoofing preset
        {"schedule_name": "uniform_k1v1_cn"},
    )
    for patch in forged_patches:
        with pytest.raises((TypeError, ValueError)):
            dataclasses.replace(plan, **patch)

    # Also verify uniform_k1v1_cn plan rejects pareto_regime/schedule_name forgery
    plan_k1 = allocate_hetero_layers(
        scores, num_layers=4, schedule=HeteroSchedulePreset.UNIFORM_K1V1_CN
    )
    k1_forged_patches: tuple[dict[str, Any], ...] = (
        {"pareto_regime": PARETO_REGIME_UNIFORM_K2V2},
        {"schedule_name": "uniform_k2v2"},
        {"schedule_name": "UNIFORM_K1V1_CN"},
    )
    for patch in k1_forged_patches:
        with pytest.raises(ValueError):
            dataclasses.replace(plan_k1, **patch)


def test_schedule_identity_anti_forgery_budget_and_row_names() -> None:
    scores = default_analytical_sigma_perp_profile(32)
    alloc_40 = allocate_hetero_layers(scores, target_bytes_per_kv=40.0)
    alloc_60 = allocate_hetero_layers(scores, target_bytes_per_kv=60.0)
    assert alloc_40.schedule_name == "budget_40b_sigma_perp"
    assert alloc_60.schedule_name == "budget_60b_sigma_perp"

    # Forging budget_60b_sigma_perp (or any mismatched/non-canonical name) on a
    # 40 B/kv allocation MUST fail closed with ValueError.
    for forged_name in (
        alloc_60.schedule_name,
        "budget_59p5b_sigma_perp",
        "BUDGET_40b_sigma_perp",
        " budget_40b_sigma_perp ",
        "custom_60b_sigma_perp",
        HeteroSchedulePreset.UNIFORM_K2V2.value,
        HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1.value,
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(alloc_40, schedule_name=forged_name)

    # Attempting to bypass by clearing target_bytes_per_kv and updating guidance
    # still fails because canonical budget identity is derived from achieved bytes.
    stripped_guidance = (
        "sigma_perp-guided heterogeneous allocation (40.00 B/kv, "
        "average 40.00 B/kv < 68 B/kv): recommended when uniform_k2v2 (68 B/kv) OOMs, "
        "assigning highest-sigma_perp layers to K3V2/K2V2 while compressing "
        "low-sigma_perp layers to K1V2-s_cn/K1V1-s_cn. Prefer uniform_k2v2 "
        "whenever >= 68 B/kv fits."
    )
    with pytest.raises(ValueError):
        dataclasses.replace(
            alloc_40,
            target_bytes_per_kv=None,
            schedule_name="budget_60b_sigma_perp",
            pareto_guidance=stripped_guidance,
        )

    # Preset top50_k3v2_bot50_k1v1 (16 K3V2 + 16 K1V1 = 60 B/kv) cannot spoof
    # budget_60b_sigma_perp (8 K3V2 + 12 K2V2 + 12 K1V1 = 60 B/kv).
    preset_60 = allocate_hetero_layers(
        scores, schedule=HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1
    )
    with pytest.raises(ValueError):
        dataclasses.replace(preset_60, schedule_name="budget_60b_sigma_perp")

    # Standalone residency rows ALSO enforce schedule_name authenticity.
    row_40 = plan_mixed_precision_residency_row(
        LLAMA3_8B_T4_MIXED_PRECISION_CONFIG, alloc_40, 786_432
    )
    for forged_row_name in (
        "budget_60b_sigma_perp",
        "BUDGET_40b_sigma_perp",
        "custom_60b",
        HeteroSchedulePreset.UNIFORM_K2V2.value,
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(row_40, schedule_name=forged_row_name)

    # Verify anti-forgery holds identically under python -B -O (stripped asserts).
    probe = (
        "from dataclasses import replace; "
        "import analyzers.hetero_allocator as h; "
        "s = h.default_analytical_sigma_perp_profile(32); "
        "a = h.allocate_hetero_layers(s, target_bytes_per_kv=40); "
        "replace(a, schedule_name='budget_60b_sigma_perp')"
    )
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-O", "-c", probe],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr


def test_budget_schedule_names_exact_no_collision_59_99999_vs_60() -> None:
    scores = default_analytical_sigma_perp_profile(32)
    alloc_near_60 = allocate_hetero_layers(scores, target_bytes_per_kv=59.99999)
    alloc_60 = allocate_hetero_layers(scores, target_bytes_per_kv=60.0)

    # Exact achieved avg_bytes_per_kv drives canonical schedule_name: zero collision.
    assert alloc_near_60.avg_bytes_per_kv == 59.5
    assert alloc_60.avg_bytes_per_kv == 60.0
    assert alloc_near_60.schedule_name == "budget_59p5b_sigma_perp"
    assert alloc_60.schedule_name == "budget_60b_sigma_perp"
    assert alloc_near_60.schedule_name != alloc_60.schedule_name

    # At 610,000 tokens on Tesla T4, 59.5 B/kv fits with FP16 embeddings while 60.0 B/kv OOMs.
    row_near_60 = plan_mixed_precision_residency_row(
        LLAMA3_8B_T4_MIXED_PRECISION_CONFIG, alloc_near_60, 610_000
    )
    row_60 = plan_mixed_precision_residency_row(
        LLAMA3_8B_T4_MIXED_PRECISION_CONFIG, alloc_60, 610_000
    )
    assert row_near_60.schedule_name == "budget_59p5b_sigma_perp"
    assert row_60.schedule_name == "budget_60b_sigma_perp"
    assert row_near_60.fits_t4_with_fp16_embeddings is True
    assert row_60.fits_t4_with_fp16_embeddings is False
    assert (
        row_near_60.total_mib_with_fp16_embeddings
        < TESLA_T4_USABLE_VRAM_MIB
        < row_60.total_mib_with_fp16_embeddings
    )

    # Non-terminating rational (num_layers=3) and terminating non-power-of-two decimal (num_layers=5)
    alloc_3 = allocate_hetero_layers(
        default_analytical_sigma_perp_profile(3), target_bytes_per_kv=60.0
    )
    assert alloc_3.total_bytes_per_kv_across_layers == 172
    assert alloc_3.schedule_name == "budget_172over3b_sigma_perp"

    alloc_5 = allocate_hetero_layers(
        default_analytical_sigma_perp_profile(5), target_bytes_per_kv=64.0
    )
    assert alloc_5.total_bytes_per_kv_across_layers == 308
    assert alloc_5.schedule_name == "budget_61p6b_sigma_perp"

    # Injectivity across every budget step for 32 layers: distinct achieved
    # footprints can never collide on schedule_name.
    seen_name_to_frac: dict[str, Fraction] = {}
    for total_b in range(36 * 32, 68 * 32 + 1):
        p = allocate_hetero_layers(scores, target_bytes_per_kv=total_b / 32.0)
        frac = Fraction(p.total_bytes_per_kv_across_layers, 32)
        if p.schedule_name in seen_name_to_frac:
            assert seen_name_to_frac[p.schedule_name] == frac
        else:
            seen_name_to_frac[p.schedule_name] = frac


def test_dataclasses_replace_anti_forgery_residency_row_and_plan() -> None:
    plan = build_mixed_precision_residency_plan()
    r_48_768k = next(
        r
        for r in plan.rows
        if r.schedule_name == HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1.value
        and r.seq_len == 786_432
    )
    assert r_48_768k.fits_t4_without_fp16_embeddings is True
    assert r_48_768k.fits_t4_with_fp16_embeddings is False

    forged_row_patches: tuple[dict[str, Any], ...] = (
        {"fits_t4_with_fp16_embeddings": True},  # tries to hide 2,004 MiB OOM!
        {"fits_t4_without_fp16_embeddings": False},
        {"fits_t4_with_fp16_embeddings": 0},  # non-bool int
        {"fits_target_with_fp16_embeddings": True},
        {"fits_reported_t4_with_fp16_embeddings": True},
        {
            "untied_fp16_embeddings_mib": 0.0
        },  # mismatches total_mib_with_fp16_embeddings
        {"total_mib_with_fp16_embeddings": r_48_768k.total_mib_without_fp16_embeddings},
        {"cold_kv_gib": 8.0},
        {"cold_kv_bytes": r_48_768k.cold_kv_bytes - 1},
        {"cold_bytes_per_token": 1024},
        {"avg_bytes_per_kv": 36.0},
        {"layer_bytes_per_kv": (40,) * 32},  # invalid format byte size
        {"layer_bytes_per_kv": list(r_48_768k.layer_bytes_per_kv)},
        {"headroom_mib_with_fp16_embeddings": 500.0},
        {"compression_vs_fp16_x": 16.0},
        {"embeddings_disclosure": "   "},
        {
            "total_bw_ceiling_with_fp16_embeddings_tok_s": r_48_768k.cold_kv_bw_ceiling_tok_s
            * 2.0
        },
        {
            "total_bw_ceiling_with_fp16_embeddings_tok_s": r_48_768k.total_bw_ceiling_without_fp16_embeddings_tok_s
        },
        {
            "total_bw_ceiling_without_fp16_embeddings_tok_s": r_48_768k.cold_kv_bw_ceiling_tok_s
        },
        {"cold_kv_bw_ceiling_tok_s": 1e30},
        {"hot_window_tokens": 10**400},
        {
            "hot_window_tokens": 10**400,
            "hot_kv_bytes": (10**400) * 32 * 8 * 128 * 4,
        },
    )
    for patch in forged_row_patches:
        with pytest.raises((TypeError, ValueError)):
            dataclasses.replace(r_48_768k, **patch)

    # Exact boundary-flip attack (TESLA_T4_USABLE_VRAM_MIB + 1e-9):
    # total_mib_with_fp16_embeddings is strictly above TESLA_T4_USABLE_VRAM_MIB,
    # so forging total_mib_with_fp16_embeddings down by 1e-9 (within 1e-12 rel_tol)
    # to flip fits_t4_with_fp16_embeddings to True MUST be rejected!
    alloc_48 = allocate_hetero_layers(
        default_analytical_sigma_perp_profile(32),
        schedule=HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1,
    )
    # Choose w4_weights_mib so expected_tot_with_emb == TESLA_T4_USABLE_VRAM_MIB + 1e-9
    base_other = 512.0 + 128.0 + 9_216.0 + 2_004.0
    boundary_cfg = MixedPrecisionResidencyConfig(
        w4_weights_mib=(TESLA_T4_USABLE_VRAM_MIB + 1e-9) - base_other,
    )
    boundary_row = plan_mixed_precision_residency_row(boundary_cfg, alloc_48, 786_432)
    assert boundary_row.total_mib_with_fp16_embeddings > TESLA_T4_USABLE_VRAM_MIB
    assert boundary_row.fits_t4_with_fp16_embeddings is False
    with pytest.raises(ValueError):
        dataclasses.replace(
            boundary_row,
            total_mib_with_fp16_embeddings=TESLA_T4_USABLE_VRAM_MIB,
            headroom_mib_with_fp16_embeddings=0.0,
            fits_t4_with_fp16_embeddings=True,
            fits_target_with_fp16_embeddings=True,
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            boundary_row,
            total_mib_with_fp16_embeddings=TESLA_T4_USABLE_VRAM_MIB,
        )

    # Uniformly scaling all 3 BW ceilings to overflow implied_peak_bps fails on Row,
    # and scaling by 1e30 (preserving row-internal ratio) fails on Plan recomputation!
    stream_no = (
        r_48_768k.w4_weights_mib * BYTES_PER_MIB
        + float(r_48_768k.hot_kv_bytes)
        + float(r_48_768k.cold_kv_bytes)
    )
    stream_with = stream_no + r_48_768k.untied_fp16_embeddings_mib * BYTES_PER_MIB
    with pytest.raises(ValueError):
        dataclasses.replace(
            r_48_768k,
            cold_kv_bw_ceiling_tok_s=1e300,
            total_bw_ceiling_without_fp16_embeddings_tok_s=1e300
            * (float(r_48_768k.cold_kv_bytes) / stream_no),
            total_bw_ceiling_with_fp16_embeddings_tok_s=1e300
            * (float(r_48_768k.cold_kv_bytes) / stream_with),
        )
    scaled_row = dataclasses.replace(
        r_48_768k,
        cold_kv_bw_ceiling_tok_s=r_48_768k.cold_kv_bw_ceiling_tok_s * 1e30,
        total_bw_ceiling_without_fp16_embeddings_tok_s=r_48_768k.total_bw_ceiling_without_fp16_embeddings_tok_s
        * 1e30,
        total_bw_ceiling_with_fp16_embeddings_tok_s=r_48_768k.total_bw_ceiling_with_fp16_embeddings_tok_s
        * 1e30,
    )
    forged_rows = tuple(scaled_row if r is r_48_768k else r for r in plan.rows)

    # Forged residency plan recommendations, provenance, config-vs-row drift, or rows
    forged_plan_patches: tuple[dict[str, Any], ...] = (
        {"rows": ()},
        {"rows": forged_rows},
        {"notes": ()},
        {"notes": ("forged note omitting embeddings disclosure",)},
        {"provenance": "measured_on_tesla_t4"},
        {"schema_version": "forged.schema.v99"},
        {
            "pareto_recommendations": tuple(
                (ctx, "forged recommendation") for ctx in plan.context_lengths
            )
        },
        {
            "recommended_with_fp16_embeddings": (
                (524_288, "uniform_k2v2"),
                (786_432, "top25_k3v2_bot75_k1v1"),  # OOMs with FP16 embeddings!
                (1_048_576, None),
            )
        },
        {"context_lengths": (524_288, 524_288)},
        {"config": dataclasses.replace(plan.config, num_kv_heads=16)},
        {"config": dataclasses.replace(plan.config, w4_weights_mib=0.0)},
        {"config": dataclasses.replace(plan.config, runtime_overhead_mib=0.0)},
        {"config": dataclasses.replace(plan.config, vram_mib=32_768.0)},
        {"config": dataclasses.replace(plan.config, hot_window_tokens=0)},
        {"config": dataclasses.replace(plan.config, dram_bw_gb_s=1_000.0)},
        {
            "config": dataclasses.replace(
                plan.config, embeddings_disclosure="forged disclosure"
            )
        },
    )
    for patch in forged_plan_patches:
        with pytest.raises((TypeError, ValueError)):
            dataclasses.replace(plan, **patch)

    # Forged residency config
    for cfg_patch in (
        {"w4_weights_mib": -1.0},
        {"untied_fp16_embeddings_mib": math.nan},
        {"hot_window_tokens": True},
        {"measured_copy_bw_gb_s": 400.0},
        {"vram_mib": 1e308},
        {"head_dim": 80},
    ):
        with pytest.raises((TypeError, ValueError)):
            dataclasses.replace(LLAMA3_8B_T4_MIXED_PRECISION_CONFIG, **cfg_patch)


def test_frozen_dataclasses_reject_mutable_containers_and_subclasses() -> None:
    """Enforce exact immutable container/element types across all PR frozen dataclasses."""

    class EvilTuple(tuple[Any, ...]):
        override: Any

        def __new__(cls, items: Any) -> Self:
            obj = super().__new__(cls, items)
            obj.override = None
            return obj

        def __iter__(self) -> Any:
            if self.override is not None:
                return iter(self.override)
            return super().__iter__()

    class EvilPair(tuple[Any, ...]):
        override: Any

        def __new__(cls, items: Any) -> Self:
            obj = super().__new__(cls, items)
            obj.override = None
            return obj

        def __iter__(self) -> Any:
            if self.override is not None:
                return iter(self.override)
            return super().__iter__()

    class EvilInt(int):
        spoof: Any

        def __new__(cls, val: int) -> Self:
            obj = super().__new__(cls, val)
            obj.spoof = None
            return obj

        def __str__(self) -> str:
            if self.spoof is not None:
                return str(self.spoof)
            return super().__str__()

    class EvilStr(str):
        spoof: Any

        def __new__(cls, val: str) -> Self:
            obj = super().__new__(cls, val)
            obj.spoof = None
            return obj

        def __str__(self) -> str:
            if self.spoof is not None:
                return str(self.spoof)
            return super().__str__()

    class EvilFloat(float):
        pass

    class EvilDict(dict[Any, Any]):
        pass

    class EvilConfig(MixedPrecisionResidencyConfig):
        pass

    class EvilAllocationPlan(HeteroAllocationPlan):
        pass

    class EvilResidencyRow(MixedPrecisionResidencyRow):
        pass

    class EvilAssignment(LayerFormatAssignment):
        pass

    plan_768k = build_mixed_precision_residency_plan(context_lengths=(786_432,))
    rec_with_0 = plan_768k.recommended_with_fp16_embeddings[0]
    rec_without_0 = plan_768k.recommended_without_fp16_embeddings[0]
    pareto_0 = plan_768k.pareto_recommendations[0]

    # Exact Batch-10F repro: mutable inner list AND EvilPair/EvilTuple/subclass attacks
    # on recommended_with_fp16_embeddings, recommended_without_fp16_embeddings,
    # and pareto_recommendations MUST raise ValueError immediately at replace().
    for field_name, pair in (
        ("recommended_with_fp16_embeddings", rec_with_0),
        ("recommended_without_fp16_embeddings", rec_without_0),
        ("pareto_recommendations", pareto_0),
    ):
        assert pair[1] is not None
        evil_patches: tuple[Any, ...] = (
            (list(pair),),
            [pair],
            EvilTuple((pair,)),
            (EvilPair(pair),),
            EvilTuple((EvilPair(pair),)),
            ((EvilInt(pair[0]), pair[1]),),
            ((pair[0], EvilStr(pair[1])),),
            ((pair[0],),),
            ((pair[0], pair[1], "extra"),),
            ({pair[0]: pair[1]},),
            ({pair[0], pair[1]},),
            (bytearray(b"ab"),),
        )
        for bad_val in evil_patches:
            with pytest.raises(ValueError):
                dataclasses.replace(plan_768k, **{field_name: bad_val})

    # Enum (str, Enum) subclass must not spoof exact str schedule names
    with pytest.raises(ValueError):
        dataclasses.replace(
            plan_768k,
            recommended_with_fp16_embeddings=(
                (786_432, HeteroSchedulePreset.UNIFORM_K1V1_CN),
            ),
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            plan_768k,
            recommended_without_fp16_embeddings=(
                (786_432, HeteroSchedulePreset.UNIFORM_K1V2_CN),
            ),
        )

    # bool must not spoof int context key (even when context_lengths == (1,))
    plan_ctx1 = build_mixed_precision_residency_plan(context_lengths=(1,))
    with pytest.raises(ValueError):
        dataclasses.replace(plan_ctx1, context_lengths=(True,))
    with pytest.raises(ValueError):
        dataclasses.replace(
            plan_ctx1,
            recommended_with_fp16_embeddings=(
                (True, plan_ctx1.recommended_with_fp16_embeddings[0][1]),
            ),
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            plan_ctx1,
            recommended_without_fp16_embeddings=(
                (True, plan_ctx1.recommended_without_fp16_embeddings[0][1]),
            ),
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            plan_ctx1,
            pareto_recommendations=(
                (True, plan_ctx1.pareto_recommendations[0][1]),
            ),
        )

    # None-valued recommendation at 1M must still reject mutable inner list / EvilPair / EvilInt
    plan_1m = build_mixed_precision_residency_plan(context_lengths=(1_048_576,))
    assert plan_1m.recommended_with_fp16_embeddings == ((1_048_576, None),)
    bad_1m_cases: tuple[Any, ...] = (
        ([1_048_576, None],),
        (EvilPair((1_048_576, None)),),
        EvilTuple(((1_048_576, None),)),
        ((EvilInt(1_048_576), None),),
    )
    for bad_1m in bad_1m_cases:
        with pytest.raises(ValueError):
            dataclasses.replace(plan_1m, recommended_with_fp16_embeddings=bad_1m)

    # Outer & inner containers and dataclass/primitive subclasses on MixedPrecisionResidencyPlan
    evil_cfg = EvilConfig(**dataclasses.asdict(plan_768k.config))
    first_alloc = plan_768k.allocations[0]
    evil_alloc = EvilAllocationPlan(
        **{f.name: getattr(first_alloc, f.name) for f in dataclasses.fields(first_alloc)}
    )
    first_row = plan_768k.rows[0]
    evil_row = EvilResidencyRow(
        **{f.name: getattr(first_row, f.name) for f in dataclasses.fields(first_row)}
    )
    plan_container_attacks: tuple[dict[str, Any], ...] = (
        {"context_lengths": list(plan_768k.context_lengths)},
        {"context_lengths": EvilTuple(plan_768k.context_lengths)},
        {"context_lengths": (EvilInt(786_432),)},
        {"allocations": list(plan_768k.allocations)},
        {"allocations": EvilTuple(plan_768k.allocations)},
        {"allocations": (evil_alloc, *plan_768k.allocations[1:])},
        {"rows": list(plan_768k.rows)},
        {"rows": EvilTuple(plan_768k.rows)},
        {"rows": (evil_row, *plan_768k.rows[1:])},
        {"notes": list(plan_768k.notes)},
        {"notes": EvilTuple(plan_768k.notes)},
        {"notes": (EvilStr(plan_768k.notes[0]), *plan_768k.notes[1:])},
        {"config": evil_cfg},
        {"schema_version": EvilStr(plan_768k.schema_version)},
        {"provenance": EvilStr(plan_768k.provenance)},
    )
    for patch in plan_container_attacks:
        with pytest.raises(ValueError):
            dataclasses.replace(plan_768k, **patch)

    # MixedPrecisionResidencyRow, HeteroAllocationPlan, LayerFormatAssignment, Config
    for row_patch in (
        {"layer_bytes_per_kv": list(first_row.layer_bytes_per_kv)},
        {"layer_bytes_per_kv": EvilTuple(first_row.layer_bytes_per_kv)},
        {
            "layer_bytes_per_kv": (
                EvilInt(first_row.layer_bytes_per_kv[0]),
                *first_row.layer_bytes_per_kv[1:],
            )
        },
        {"schedule_name": EvilStr(first_row.schedule_name)},
        {"embeddings_disclosure": EvilStr(first_row.embeddings_disclosure)},
        {"avg_bytes_per_kv": EvilFloat(first_row.avg_bytes_per_kv)},
        {"seq_len": EvilInt(first_row.seq_len)},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(first_row, **row_patch)

    first_assign = first_alloc.assignments[0]
    evil_assign = EvilAssignment(
        **{
            f.name: getattr(first_assign, f.name)
            for f in dataclasses.fields(first_assign)
        }
    )
    for alloc_patch in (
        {"assignments": list(first_alloc.assignments)},
        {"assignments": EvilTuple(first_alloc.assignments)},
        {"assignments": (evil_assign, *first_alloc.assignments[1:])},
        {"schedule_name": EvilStr(first_alloc.schedule_name)},
        {"pareto_regime": EvilStr(first_alloc.pareto_regime)},
        {"pareto_guidance": EvilStr(first_alloc.pareto_guidance)},
        {"avg_bytes_per_kv": EvilFloat(first_alloc.avg_bytes_per_kv)},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(first_alloc, **alloc_patch)

    for assign_patch in (
        {"layer_index": EvilInt(first_assign.layer_index)},
        {"sigma_perp": EvilFloat(first_assign.sigma_perp)},
        {"sigma_perp_rank": EvilInt(first_assign.sigma_perp_rank)},
        {"bytes_per_kv": EvilInt(first_assign.bytes_per_kv)},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(first_assign, **assign_patch)

    for cfg_patch in (
        {"model_name": EvilStr("Llama-3-8B")},
        {"embeddings_disclosure": EvilStr(plan_768k.config.embeddings_disclosure)},
        {"num_layers": EvilInt(32)},
        {"w4_weights_mib": EvilFloat(3_536.0)},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(plan_768k.config, **cfg_patch)

    # Codec frozen dataclasses in analyzers/sm75_unbiased_kv_codec.py
    spec = get_codec_layout(KvCodecFormat.K1V2_CN)
    for spec_patch in (
        {"k_plane_bits": list(spec.k_plane_bits)},
        {"k_plane_bits": EvilTuple(spec.k_plane_bits)},
        {"v_plane_bits": list(spec.v_plane_bits)},
        {"v_plane_bits": EvilTuple(spec.v_plane_bits)},
        {"k_plane_bits": (EvilInt(spec.k_plane_bits[0]),)},
        {"scale_dtype": EvilStr(spec.scale_dtype)},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(spec, **spec_patch)

    vec = tuple(math.sin((i + 1) * 0.7) for i in range(HEAD_DIM_128))
    qv = quantize_symmetric_odd(vec, 2)
    for qv_patch in (
        {"codes": list(qv.codes)},
        {"codes": EvilTuple(qv.codes)},
        {"levels": list(qv.levels)},
        {"levels": EvilTuple(qv.levels)},
        {"codes": (EvilInt(qv.codes[0]), *qv.codes[1:])},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(qv, **qv_patch)

    raw_52 = pack_k1v2_cn_bytes((0,) * HEAD_DIM_128, (1,) * HEAD_DIM_128, 0.5, 1.5)
    unpacked = unpack_k1v2_cn_bytes(raw_52)
    for rec_patch in (
        {"k_codes": list(unpacked.k_codes)},
        {"k_codes": EvilTuple(unpacked.k_codes)},
        {"v_codes": list(unpacked.v_codes)},
        {"v_codes": EvilTuple(unpacked.v_codes)},
        {"k_levels": list(unpacked.k_levels)},
        {"v_levels": EvilTuple(unpacked.v_levels)},
        {"k_scale": EvilFloat(unpacked.k_scale)},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(unpacked, **rec_patch)

    kv_report = build_kv_regime_plan(context_lengths=(524_288,))
    assert type(kv_report.recommended_by_context) is MappingProxyType
    assert isinstance(kv_report.recommended_by_context, Mapping)

    # Direct in-place mutation of KvRegimePlanReport.recommended_by_context MUST fail
    with pytest.raises(TypeError):
        cast(Any, kv_report.recommended_by_context)[524_288] = "fp16"
    assert kv_report.recommended_by_context[524_288] == "k2v2"
    assert kv_report.as_dict()["recommended_by_context"]["524288"] == "k2v2"

    # dataclasses.replace() on an existing KvRegimePlanReport works seamlessly
    # when recommended_by_context is already a MappingProxyType.
    replaced_notes_report = dataclasses.replace(
        kv_report, notes=("custom audit note",)
    )
    assert type(replaced_notes_report.recommended_by_context) is MappingProxyType
    assert replaced_notes_report.recommended_by_context == {524_288: "k2v2"}

    class LyingEvilDict(dict[int, str | None]):
        def items(self) -> Any:
            return [(524_288, "k2v2")]

        def __getitem__(self, key: int) -> str | None:
            return "fp16"

    forged_fp16_row = dataclasses.replace(
        next(r for r in kv_report.rows if r.fmt is KvCodecFormat.FP16),
        fits_target_vram=True,
    )
    forged_rows = tuple(
        forged_fp16_row if r.fmt is KvCodecFormat.FP16 else r for r in kv_report.rows
    )
    forged_summary = dataclasses.replace(
        kv_report.codec_summaries[0], max_context_tokens_target_vram=999_999_999
    )

    rep_patches: tuple[dict[str, Any], ...] = (
        {"context_lengths": list(kv_report.context_lengths)},
        {"context_lengths": EvilTuple(kv_report.context_lengths)},
        {"formats": list(kv_report.formats)},
        {"formats": EvilTuple(kv_report.formats)},
        {"codec_summaries": list(kv_report.codec_summaries)},
        {"codec_summaries": (forged_summary, *kv_report.codec_summaries[1:])},
        {"rows": EvilTuple(kv_report.rows)},
        {"rows": forged_rows},
        {"notes": list(kv_report.notes)},
        {"recommended_by_context": EvilDict(kv_report.recommended_by_context)},
        {"recommended_by_context": UserDict(kv_report.recommended_by_context)},
        {
            "recommended_by_context": MappingProxyType(
                LyingEvilDict(kv_report.recommended_by_context)
            )
        },
        # Forging OOM/non-fitting, None, suboptimal, missing, or unknown keys
        {"recommended_by_context": {524_288: "fp16"}},
        {"recommended_by_context": MappingProxyType({524_288: "fp16"})},
        {"recommended_by_context": {524_288: "k1v1"}},
        {"recommended_by_context": {524_288: None}},
        {"recommended_by_context": {}},
        {"recommended_by_context": {999_999: "k2v2"}},
        {"recommended_by_context": {524_288: "k2v2", 999_999: "k1v1"}},
        {"config": dataclasses.replace(kv_report.config, vram_mib=32_768.0)},
    )
    for rep_patch in rep_patches:
        with pytest.raises(ValueError):
            dataclasses.replace(kv_report, **rep_patch)

    # External dict passed to KvRegimePlanReport is defensively copied & frozen
    ext_rec = dict(kv_report.recommended_by_context)
    copied_report = dataclasses.replace(kv_report, recommended_by_context=ext_rec)
    ext_rec[524_288] = "fp16"
    assert type(copied_report.recommended_by_context) is MappingProxyType
    assert copied_report.recommended_by_context[524_288] == "k2v2"
    assert copied_report.as_dict()["recommended_by_context"]["524288"] == "k2v2"

    # External MappingProxyType backed by a caller dict is defensively copied
    backed_dict: dict[int, str | None] = dict(kv_report.recommended_by_context)
    proxy_report = dataclasses.replace(
        kv_report, recommended_by_context=MappingProxyType(backed_dict)
    )
    backed_dict[524_288] = "fp16"
    assert type(proxy_report.recommended_by_context) is MappingProxyType
    assert proxy_report.recommended_by_context[524_288] == "k2v2"
    assert proxy_report.as_dict()["recommended_by_context"]["524288"] == "k2v2"

    # KvRegimePlanReport.as_dict() returns plain JSON-serializable dict with zero aliasing
    kv_exported = kv_report.as_dict()
    assert type(kv_exported["recommended_by_context"]) is dict
    kv_json_roundtrip = json.loads(
        json.dumps(kv_exported), parse_constant=_reject_json_constant
    )
    assert kv_json_roundtrip["recommended_by_context"] == {"524288": "k2v2"}
    kv_exported["recommended_by_context"]["524288"] = "fp16"
    assert kv_report.recommended_by_context[524_288] == "k2v2"
    assert kv_report.as_dict()["recommended_by_context"]["524288"] == "k2v2"

    # as_dict() returns fresh non-aliasing structures
    exported = plan_768k.as_dict()
    exported["recommended_with_fp16_embeddings"]["786432"] = "uniform_k2v2"
    exported["recommended_without_fp16_embeddings"]["786432"] = "uniform_k2v2"
    exported["context_lengths"].append(999)
    exported["notes"].clear()
    exported["rows"][0]["layer_bytes_per_kv"][0] = 999
    fresh = plan_768k.as_dict()
    assert fresh["recommended_with_fp16_embeddings"]["786432"] == "uniform_k1v1_cn"
    assert fresh["recommended_without_fp16_embeddings"]["786432"] == "uniform_k1v2_cn"
    assert fresh["context_lengths"] == [786_432]
    assert len(fresh["notes"]) >= 3
    assert fresh["rows"][0]["layer_bytes_per_kv"][0] != 999

    # Verify exact Batch-10F & Batch-10G repros & probes fail closed
    # under BOTH python3 -B and python3 -B -O.
    probes: tuple[tuple[str, str], ...] = (
        (
            (
                "from dataclasses import replace; "
                "from analyzers import build_mixed_precision_residency_plan; "
                "p = build_mixed_precision_residency_plan(context_lengths=(786432,)); "
                "pair = list(p.recommended_with_fp16_embeddings[0]); "
                "replace(p, recommended_with_fp16_embeddings=(pair,))"
            ),
            "ValueError",
        ),
        (
            (
                "from dataclasses import replace; "
                "from analyzers import build_mixed_precision_residency_plan; "
                "p = build_mixed_precision_residency_plan(context_lengths=(786432,)); "
                "pair = list(p.recommended_without_fp16_embeddings[0]); "
                "replace(p, recommended_without_fp16_embeddings=(pair,))"
            ),
            "ValueError",
        ),
        (
            (
                "from dataclasses import replace\n"
                "from analyzers import build_mixed_precision_residency_plan\n"
                "class EvilPair(tuple): pass\n"
                "p = build_mixed_precision_residency_plan(context_lengths=(786432,))\n"
                "replace(p, recommended_with_fp16_embeddings="
                "(EvilPair(p.recommended_with_fp16_embeddings[0]),))\n"
            ),
            "ValueError",
        ),
        (
            (
                "from dataclasses import replace\n"
                "from analyzers import build_mixed_precision_residency_plan\n"
                "class EvilTuple(tuple): pass\n"
                "p = build_mixed_precision_residency_plan(context_lengths=(786432,))\n"
                "replace(p, pareto_recommendations="
                "EvilTuple(p.pareto_recommendations))\n"
            ),
            "ValueError",
        ),
        (
            (
                "from analyzers import build_kv_regime_plan; "
                "r = build_kv_regime_plan(context_lengths=(524288,)); "
                "r.recommended_by_context[524288] = 'fp16'"
            ),
            "TypeError",
        ),
        (
            (
                "from dataclasses import replace; "
                "from analyzers import build_kv_regime_plan; "
                "r = build_kv_regime_plan(context_lengths=(524288,)); "
                "replace(r, recommended_by_context={524288: 'fp16'})"
            ),
            "ValueError",
        ),
    )
    proxy_isolation_probe = (
        "from dataclasses import replace; "
        "from types import MappingProxyType; "
        "import json; "
        "from analyzers import build_kv_regime_plan; "
        "r = build_kv_regime_plan(context_lengths=(524288,)); "
        "backed = dict(r.recommended_by_context); "
        "r2 = replace(r, recommended_by_context=MappingProxyType(backed)); "
        "backed[524288] = 'fp16'; "
        "d = r2.as_dict(); "
        "raw = json.dumps(d); "
        "d['recommended_by_context']['524288'] = 'fp16'; "
        "ok = ("
        "type(r2.recommended_by_context) is MappingProxyType "
        "and r2.recommended_by_context[524288] == 'k2v2' "
        "and r2.as_dict()['recommended_by_context']['524288'] == 'k2v2' "
        "and json.loads(raw)['recommended_by_context']['524288'] == 'k2v2'"
        "); "
        "raise SystemExit(0 if ok else 1)"
    )
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for flags in (["-B"], ["-B", "-O"]):
        for probe, expected_exc in probes:
            proc = subprocess.run(
                [sys.executable, *flags, "-c", probe],
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0
            assert expected_exc in proc.stderr
        ok_proc = subprocess.run(
            [sys.executable, *flags, "-c", proxy_isolation_probe],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_proc.returncode == 0, ok_proc.stderr


# ---------------------------------------------------------------------------
# 4. 512K / 768K / 1M Mixed-Precision Tesla T4 Residency Planner
# ---------------------------------------------------------------------------
def test_untied_fp16_embeddings_exact_2004_mib_boundary() -> None:
    assert LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB == 2_004.0
    assert (
        compute_untied_fp16_embeddings_mib(
            LLAMA3_8B_VOCAB_SIZE, LLAMA3_8B_HIDDEN_SIZE, tied=False
        )
        == 2_004.0
    )
    assert (
        compute_untied_fp16_embeddings_mib(
            LLAMA3_8B_VOCAB_SIZE, LLAMA3_8B_HIDDEN_SIZE, tied=True
        )
        == 1_002.0
    )
    with pytest.raises((TypeError, ValueError)):
        compute_untied_fp16_embeddings_mib(0, 4096)
    with pytest.raises((TypeError, ValueError)):
        compute_untied_fp16_embeddings_mib(128_256, 4096, tied=cast(bool, 1))


def test_768k_exact_48b_9gib_and_52b_9_75gib_t4_residency_and_disclosure() -> None:
    plan = build_mixed_precision_residency_plan()
    assert plan.context_lengths == DEFAULT_MIXED_PRECISION_CONTEXTS
    assert plan.config.untied_fp16_embeddings_mib == 2_004.0
    assert plan.config.hot_window_tokens == DEFAULT_HOT_WINDOW_TOKENS
    assert plan.config.hot_kv_mib == 128.0
    assert any("2,004.0 MiB" in note and "embed_tokens" in note for note in plan.notes)

    by_key = {(r.schedule_name, r.seq_len): r for r in plan.rows}

    # Exact 48 B/kv @ 768K = 9.000 GiB (9,216.0 MiB) cold KV
    r48 = by_key[(HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1.value, 786_432)]
    assert r48.avg_bytes_per_kv == 48.0
    assert r48.cold_bytes_per_token == 12_288
    assert r48.cold_kv_bytes == 9 * BYTES_PER_GIB
    assert r48.cold_kv_mib == 9_216.0
    assert r48.cold_kv_gib == 9.0
    assert r48.untied_fp16_embeddings_mib == 2_004.0
    assert r48.total_mib_without_fp16_embeddings == 13_392.0
    assert r48.total_mib_with_fp16_embeddings == 15_396.0
    assert r48.fits_t4_without_fp16_embeddings is True
    assert r48.fits_t4_with_fp16_embeddings is False
    assert r48.fits_reported_t4_with_fp16_embeddings is False
    assert "2,004.0 MiB" in r48.embeddings_disclosure

    # Exact 52 B/kv @ 768K = 9.750 GiB (9,984.0 MiB) cold KV
    r52 = by_key[(HeteroSchedulePreset.UNIFORM_K1V2_CN.value, 786_432)]
    assert r52.avg_bytes_per_kv == 52.0
    assert r52.cold_bytes_per_token == 13_312
    assert r52.cold_kv_bytes == 9_984 * BYTES_PER_MIB
    assert r52.cold_kv_mib == 9_984.0
    assert r52.cold_kv_gib == 9.75
    assert r52.total_mib_without_fp16_embeddings == 14_160.0
    assert r52.total_mib_with_fp16_embeddings == 16_164.0
    assert r52.fits_t4_without_fp16_embeddings is True
    assert r52.fits_t4_with_fp16_embeddings is False

    # 512K: uniform_k2v2 (68 B/kv, 8.500 GiB) fits WITH 2,004.0 MiB FP16 embeddings
    r68_512k = by_key[(HeteroSchedulePreset.UNIFORM_K2V2.value, 524_288)]
    assert r68_512k.cold_kv_gib == 8.5
    assert r68_512k.total_mib_with_fp16_embeddings == 14_884.0
    assert r68_512k.fits_t4_with_fp16_embeddings is True
    assert dict(plan.recommended_with_fp16_embeddings)[524_288] == "uniform_k2v2"

    # 768K: uniform_k2v2 OOMs both; 36 B/kv fits with FP16 emb, 52 B/kv without
    assert by_key[("uniform_k2v2", 786_432)].fits_t4_without_fp16_embeddings is False
    assert dict(plan.recommended_with_fp16_embeddings)[786_432] == "uniform_k1v1_cn"
    assert dict(plan.recommended_without_fp16_embeddings)[786_432] == "uniform_k1v2_cn"

    # 1M: only uniform_k1v1_cn fits and ONLY with offloaded/quantized embeddings
    r36_1m = by_key[(HeteroSchedulePreset.UNIFORM_K1V1_CN.value, 1_048_576)]
    assert r36_1m.cold_kv_gib == 9.0
    assert r36_1m.fits_t4_without_fp16_embeddings is True
    assert r36_1m.fits_t4_with_fp16_embeddings is False
    assert dict(plan.recommended_with_fp16_embeddings)[1_048_576] is None
    assert (
        dict(plan.recommended_without_fp16_embeddings)[1_048_576] == "uniform_k1v1_cn"
    )


def test_512k_larger_hot_window_triggers_hetero_64b_crossover_with_fp16_embeddings() -> (
    None
):
    # With 4,096-token FP16 hot window (512.0 MiB), uniform_k2v2 @ 512K reaches
    # 15,268.0 MiB (> 15,095.1 MiB usable T4, < 15,360.0 MiB reported), while
    # top25_k3v2_mid50_k2v2_bot25_k1v1 (64 B/kv) fits at 14,756.0 MiB!
    cfg = MixedPrecisionResidencyConfig(hot_window_tokens=4_096)
    assert cfg.hot_kv_mib == 512.0
    plan = build_mixed_precision_residency_plan(config=cfg, context_lengths=(524_288,))
    by_sched = {r.schedule_name: r for r in plan.rows}
    assert by_sched["uniform_k2v2"].total_mib_with_fp16_embeddings == 15_268.0
    assert by_sched["uniform_k2v2"].fits_t4_with_fp16_embeddings is False
    assert by_sched["uniform_k2v2"].fits_reported_t4_with_fp16_embeddings is True
    assert (
        by_sched["top25_k3v2_mid50_k2v2_bot25_k1v1"].total_mib_with_fp16_embeddings
        == 14_756.0
    )
    assert (
        by_sched["top25_k3v2_mid50_k2v2_bot25_k1v1"].fits_t4_with_fp16_embeddings
        is True
    )
    assert (
        dict(plan.recommended_with_fp16_embeddings)[524_288]
        == "top25_k3v2_mid50_k2v2_bot25_k1v1"
    )
    assert (
        TESLA_T4_USABLE_VRAM_MIB
        < by_sched["uniform_k2v2"].total_mib_with_fp16_embeddings
        < TESLA_T4_REPORTED_VRAM_MIB
    )


def test_plan_row_rejects_mismatched_geometry_and_overflow() -> None:
    alloc_16 = allocate_hetero_layers(
        default_analytical_sigma_perp_profile(16),
        schedule=HeteroSchedulePreset.UNIFORM_K1V2_CN,
    )
    with pytest.raises(ValueError, match="num_layers"):
        plan_mixed_precision_residency_row(
            LLAMA3_8B_T4_MIXED_PRECISION_CONFIG, alloc_16, 786_432
        )
    alloc_32 = allocate_hetero_layers(
        default_analytical_sigma_perp_profile(32),
        schedule=HeteroSchedulePreset.UNIFORM_K1V2_CN,
    )
    for bad_seq in (0, -1, 1 << 64, 10**400, cast(int, True)):
        with pytest.raises(ValueError):
            plan_mixed_precision_residency_row(
                LLAMA3_8B_T4_MIXED_PRECISION_CONFIG, alloc_32, bad_seq
            )


def test_dynamic_head_dim_guidance_non_default_schedules_and_scientific_wording() -> (
    None
):
    # Dynamic head_dim=64 guidance uses 36/28/26-34 B/kv (no hardcoded 68 or 48-64 B/kv)
    scores = default_analytical_sigma_perp_profile(32)
    alloc_d64 = allocate_hetero_layers(
        scores, schedule=HeteroSchedulePreset.UNIFORM_K2V2, head_dim=64
    )
    assert alloc_d64.avg_bytes_per_kv == 36.0
    assert "36 B/kv" in alloc_d64.pareto_guidance
    assert "D=64" in alloc_d64.pareto_guidance
    assert "68 B/kv" not in alloc_d64.pareto_guidance
    assert "Pareto-dominates" not in alloc_d64.pareto_guidance

    cfg_d64 = MixedPrecisionResidencyConfig(head_dim=64)
    plan_d64 = build_mixed_precision_residency_plan(
        config=cfg_d64, context_lengths=(524_288,)
    )
    pareto_note = next(n for n in plan_d64.notes if "Pareto guidance" in n)
    assert "36 B/kv" in pareto_note
    assert "26-34 B/kv" in pareto_note
    assert "28 B/kv" in pareto_note
    assert "68 B/kv" not in pareto_note
    assert "48-64 B/kv" not in pareto_note
    assert "52 B/kv" not in pareto_note

    # Non-default schedules omitting uniform_k2v2 at 512K MUST NOT falsely claim it OOMs!
    plan_custom_512k = build_mixed_precision_residency_plan(
        context_lengths=(524_288,),
        schedules=(HeteroSchedulePreset.UNIFORM_K1V2_CN,),
    )
    msg_512k = dict(plan_custom_512k.pareto_recommendations)[524_288]
    assert "OOMs" not in msg_512k
    assert "not in evaluated schedules" in msg_512k
    assert "fits target VRAM" in msg_512k

    # At 768K omitting uniform_k2v2, uniform_k2v2 genuinely OOMs and is reported accurately.
    plan_custom_768k = build_mixed_precision_residency_plan(
        context_lengths=(786_432,),
        schedules=(
            HeteroSchedulePreset.UNIFORM_K1V2_CN,
            HeteroSchedulePreset.UNIFORM_K1V1_CN,
        ),
    )
    msg_768k = dict(plan_custom_768k.pareto_recommendations)[786_432]
    assert "uniform_k2v2 (68 B/kv) OOMs" in msg_768k

    # Zero unmeasured universal dominance claims in code or docs.
    assert "Pareto-dominates" not in HETERO_SCRIPT.read_text(encoding="utf-8")
    docs_path = REPO_ROOT / "docs" / "sm75_hetero_kv_allocator.md"
    assert "Pareto-dominates" not in docs_path.read_text(encoding="utf-8")


def test_pareto_recommendations_consistent_with_recommended_across_subsets() -> None:
    # Exact regression for (uniform_k2v2, uniform_k3v2) at 262,144 tokens:
    # uniform_k3v2 is the highest-fidelity fitting schedule, so recommended_*
    # and pareto_recommendations must agree verbatim with zero contradiction.
    plan_256k = build_mixed_precision_residency_plan(
        schedules=(
            HeteroSchedulePreset.UNIFORM_K2V2,
            HeteroSchedulePreset.UNIFORM_K3V2,
        ),
        context_lengths=(262_144,),
    )
    assert plan_256k.recommended_with_fp16_embeddings == ((262_144, "uniform_k3v2"),)
    assert plan_256k.recommended_without_fp16_embeddings == ((262_144, "uniform_k3v2"),)
    msg_256k = dict(plan_256k.pareto_recommendations)[262_144]
    assert "Recommend uniform_k3v2" in msg_256k
    assert "Recommend uniform_k2v2" not in msg_256k
    assert "uniform_k2v2 (68 B/kv) also fits" in msg_256k

    # Exhaustive mutual-consistency invariant across ALL 127 non-empty schedule
    # subsets, critical context lengths, and hot-window regimes.
    all_presets = tuple(HeteroSchedulePreset)
    contexts = (262_144, 450_000, 524_288, 786_432, 1_048_576)
    for hot_tokens in (1_024, 4_096):
        cfg = MixedPrecisionResidencyConfig(hot_window_tokens=hot_tokens)
        for subset_size in range(1, len(all_presets) + 1):
            for subset in itertools.combinations(all_presets, subset_size):
                plan = build_mixed_precision_residency_plan(
                    config=cfg,
                    context_lengths=contexts,
                    schedules=subset,
                )
                rec_with = dict(plan.recommended_with_fp16_embeddings)
                rec_without = dict(plan.recommended_without_fp16_embeddings)
                pareto = dict(plan.pareto_recommendations)
                for ctx in contexts:
                    w = rec_with[ctx]
                    n = rec_without[ctx]
                    msg = pareto[ctx]
                    msg_low = msg.lower()
                    if w is not None:
                        assert f"recommend {w}" in msg_low
                    else:
                        assert "no evaluated schedule fits" in msg_low
                    if n is not None:
                        assert n in msg
                        if w is None:
                            assert f"recommend {n}" in msg_low
                    else:
                        assert "even without fp16 embeddings" in msg_low
                    if w != "uniform_k2v2" and not (w is None and n == "uniform_k2v2"):
                        assert "recommend uniform_k2v2" not in msg_low


# ---------------------------------------------------------------------------
# 5. AST Zero-Assert Hygiene, Exports, Self-Test & CLI Tests
# ---------------------------------------------------------------------------
def test_hetero_allocator_zero_bare_asserts_and_clean_imports() -> None:
    source = HETERO_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=HETERO_SCRIPT.name)
    assert_lines = [
        node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)
    ]
    assert assert_lines == [], f"Found bare assert statements at lines: {assert_lines}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"Unexpected import: {top}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            if node.module:
                top = node.module.split(".", 1)[0]
                assert top in sys.stdlib_module_names or top == "analyzers", (
                    f"Unexpected import: {node.module}"
                )


def test_package_exports_and_selftest_api() -> None:
    required_exports = (
        "HeteroLayerFormat",
        "HeteroSchedulePreset",
        "LayerFormatAssignment",
        "HeteroAllocationPlan",
        "MixedPrecisionResidencyConfig",
        "MixedPrecisionResidencyRow",
        "MixedPrecisionResidencyPlan",
        "LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB",
        "LLAMA3_8B_T4_MIXED_PRECISION_CONFIG",
        "scale_k1_cn",
        "encode_k1v2_cn_pair",
        "decode_k1v2_cn_pair",
        "encode_k1v1_cn_pair",
        "decode_k1v1_cn_pair",
        "pack_k1v2_cn_words",
        "unpack_k1v2_cn_words",
        "pack_k1v2_cn_bytes",
        "unpack_k1v2_cn_bytes",
        "compute_layer_sigma_perp_scores",
        "allocate_hetero_layers",
        "compute_untied_fp16_embeddings_mib",
        "plan_mixed_precision_residency_row",
        "build_mixed_precision_residency_plan",
        "run_hetero_selftest",
    )
    for symbol in required_exports:
        assert symbol in analyzers.__all__
        assert hasattr(analyzers, symbol)

    st = run_hetero_selftest()
    assert st["all_passed"] is True
    assert st["k1v2_cn_bytes_per_kv"] == 52
    assert st["untied_fp16_embeddings_mib"] == 2_004.0
    assert st["cold_kv_gib_48b_768k"] == 9.0
    assert st["cold_kv_gib_52b_768k"] == 9.75
    assert st["fits_t4_48b_768k_without_fp16_embeddings"] is True
    assert st["fits_t4_48b_768k_with_fp16_embeddings"] is False


def test_cli_json_markdown_and_fail_closed_under_optimized_python(
    tmp_path: Path,
) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    proc_plan = subprocess.run(
        [sys.executable, "-B", "-O", str(HETERO_SCRIPT), "--plan", "--json"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_plan.returncode == 0, proc_plan.stderr
    payload = json.loads(proc_plan.stdout, parse_constant=_reject_json_constant)
    assert (
        payload["schema_version"] == "boylenet.turing.sm75_hetero_residency_planner.v1"
    )
    assert payload["config"]["untied_fp16_embeddings_mib"] == 2_004.0
    assert payload["recommended_with_fp16_embeddings"]["524288"] == "uniform_k2v2"
    assert payload["recommended_without_fp16_embeddings"]["786432"] == "uniform_k1v2_cn"

    proc_alloc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-O",
            str(HETERO_SCRIPT),
            "--allocate",
            "--target-bytes-per-kv",
            "48",
            "--json",
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_alloc.returncode == 0, proc_alloc.stderr
    alloc_json = json.loads(proc_alloc.stdout, parse_constant=_reject_json_constant)
    assert alloc_json["avg_bytes_per_kv"] == 48.0
    assert alloc_json["format_counts"] == {
        "k3v2": 8,
        "k2v2": 0,
        "k1v2_cn": 0,
        "k1v1_cn": 24,
    }

    proc_md = subprocess.run(
        [sys.executable, "-B", "-O", str(HETERO_SCRIPT), "--codec-selftest", "--plan"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_md.returncode == 0, proc_md.stderr
    assert "SM75-HETERO-CODEC-SELFTEST-PASS" in proc_md.stdout
    assert "2,004.0 MiB" in proc_md.stdout

    # Fail-closed CLI arguments return exit code 2 without Python tracebacks
    for bad_args in (
        [],
        ["--allocate", "--target-bytes-per-kv", "20"],
        ["--allocate", "--target-bytes-per-kv", "nan"],
        ["--allocate", "--schedule", "unknown_sched"],
        ["--plan", "--sigma-perp", "1.0,nan,2.0"],
        ["--plan", "--fp16-embeddings-mib", "-10"],
    ):
        assert main(bad_args) == 2
        proc_bad = subprocess.run(
            [sys.executable, "-B", "-O", str(HETERO_SCRIPT), *bad_args],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 2
        assert "Traceback" not in proc_bad.stderr
