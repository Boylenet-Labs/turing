# SPDX-License-Identifier: Apache-2.0
"""K3V2 codec and 1-bit scale-estimator tests (synthetic, seeded, CPU only)."""

from __future__ import annotations

import ast
import functools
import math
import random
import statistics
from collections.abc import Callable
from pathlib import Path

import pytest

from analyzers.sm75_1bit_scale_estimators import (
    AMGM_NORM_RATIO_BOUND,
    RHO_THEORY_1BIT,
    architectural_1bit_feasibility,
    estimate_orthogonal_logit_noise,
    mean_center_keys,
    one_bit_sign_levels,
    scale_uip_cn,
    scale_uip_damped,
    scale_uip_eb50,
)
from analyzers.sm75_unbiased_kv_codec import (
    BYTES_PER_GIB,
    HEAD_DIM_128,
    LLAMA3_8B_T4_CONFIG,
    KvCodecFormat,
    ModelKvConfig,
    ScaleMode,
    SignFWHT128,
    build_kv_regime_plan,
    codec_bytes_per_kv_head,
    encode_kv_pair,
    pack_kv_bytes,
    plan_kv_regime_row,
    quantize_symmetric_odd,
    unpack_kv_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUST_K3V2_TESTS = REPO_ROOT / "transport" / "mag_roce_kv" / "tests" / "k3v2_tests.rs"
D = HEAD_DIM_128

Vector = list[float]


def _gauss(rng: random.Random) -> Vector:
    return [rng.gauss(0.0, 1.0) for _ in range(D)]


def _sparse_outliers(rng: random.Random) -> Vector:
    return [
        rng.gauss(0.0, 1.0) * (9.0 if rng.random() < 0.03 else 1.0) for _ in range(D)
    ]


def _log_normal(rng: random.Random) -> Vector:
    return [rng.gauss(0.0, 1.0) * math.exp(rng.gauss(0.0, 1.0)) for _ in range(D)]


def _dot(a: Vector | tuple[float, ...], b: Vector | tuple[float, ...]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _norm_ratio(k: Vector, scale: float) -> float:
    return scale * math.sqrt(len(k)) / math.hypot(*k)


# ---------------------------------------------------------------------------
# K3V2 codec and planner
# ---------------------------------------------------------------------------
def test_k3v2_is_byte_iso_with_k2v3_at_84_bytes() -> None:
    for dim in (32, 64, D, 256):
        assert codec_bytes_per_kv_head(KvCodecFormat.K3V2, dim) == (
            codec_bytes_per_kv_head(KvCodecFormat.K2V3, dim)
        )
    assert codec_bytes_per_kv_head(KvCodecFormat.K3V2) == 84
    row = plan_kv_regime_row(LLAMA3_8B_T4_CONFIG, KvCodecFormat.K3V2, 524_288)
    assert row.kv_bytes == 524_288 * 32 * 8 * 84
    assert row.kv_bytes / BYTES_PER_GIB == 10.5
    assert row.compression_vs_fp16_x == 512 / 84
    # Disclosed: the default budget does not fit 512K at 84 B/kv on a T4.
    assert row.fits_16gb_t4 is False
    assert row.fits_reported_16gb_t4 is False


def test_k3v2_word_layout_matches_rust_golden_vector() -> None:
    k_codes = tuple((i * 7 + 3) & 7 for i in range(D))
    v_codes = tuple((i * 11 + 5) & 3 for i in range(D))
    payload = pack_kv_bytes(KvCodecFormat.K3V2, k_codes, v_codes, 0.375, 1.625)
    assert payload.hex() in RUST_K3V2_TESTS.read_text(encoding="utf-8")
    rec = unpack_kv_bytes(KvCodecFormat.K3V2, payload)
    assert (rec.k_codes, rec.v_codes) == (k_codes, v_codes)
    assert (rec.k_scale, rec.v_scale) == (0.375, 1.625)


def test_k3v2_default_scales_are_unbiased_ip_keys_and_l2_values() -> None:
    rng = random.Random(7)
    k, v = _gauss(rng), _gauss(rng)
    tf = SignFWHT128(seed=42)
    rec = unpack_kv_bytes(
        KvCodecFormat.K3V2, encode_kv_pair(k, v, KvCodecFormat.K3V2, transform=tf)
    )
    qk = quantize_symmetric_odd(tf.forward(k), 3)
    qv = quantize_symmetric_odd(tf.forward(v), 2)
    assert rec.k_scale == pytest.approx(qk.scales.s_ip, rel=1e-3)
    assert rec.v_scale == pytest.approx(qv.scales.s_l2, rel=1e-3)
    explicit = unpack_kv_bytes(
        KvCodecFormat.K3V2,
        encode_kv_pair(
            k, v, KvCodecFormat.K3V2, transform=tf, v_scale_mode=ScaleMode.UNBIASED_IP
        ),
    )
    assert explicit.v_scale == pytest.approx(qv.scales.s_ip, rel=1e-3)


def test_planner_lists_k3v2_beside_k2v3_and_discloses_the_tie() -> None:
    plan = build_kv_regime_plan(LLAMA3_8B_T4_CONFIG)
    order = [f.value for f in plan.formats]
    assert order[order.index("k2v3") + 1 : order.index("k2v3") + 3] == ["k3v2", "k2v2"]
    assert any("neither dominates" in note for note in plan.notes)

    tight = ModelKvConfig(weight_budget_mib=3_000.0)
    both = (KvCodecFormat.K2V3, KvCodecFormat.K3V2)
    for formats in (both, both[::-1]):
        report = build_kv_regime_plan(
            tight, context_lengths=(524_288,), formats=formats
        )
        assert report.recommended_by_context[524_288] == formats[0].value
    alone = build_kv_regime_plan(tight, formats=(KvCodecFormat.K3V2,))
    assert not any("neither dominates" in note for note in alone.notes)


def _rope_outlier_keys(rng: random.Random, count: int) -> list[Vector]:
    mean = [rng.gauss(0.0, 1.5) for _ in range(D)]
    keys: list[Vector] = []
    for pos in range(count):
        k = [m + rng.gauss(0.0, 1.0) for m in mean]
        for pair in range(D // 2):
            angle = pos * 10_000.0 ** (-2.0 * pair / D)
            c, s = math.cos(angle), math.sin(angle)
            x, y = k[2 * pair], k[2 * pair + 1]
            k[2 * pair], k[2 * pair + 1] = c * x - s * y, s * x + c * y
        k[5] += rng.gauss(0.0, 12.0)
        k[77] += rng.gauss(0.0, 9.0)
        keys.append(k)
    return keys


def _softmax(logits: Vector) -> Vector:
    top = max(logits)
    weights = [math.exp(v - top) for v in logits]
    total = math.fsum(weights)
    return [w / total for w in weights]


@functools.cache
def _attention_comparison() -> dict[str, dict[str, float]]:
    """Mean attention KL and output error over 30 seeded synthetic heads."""
    tf = SignFWHT128(seed=42)
    kl: dict[str, list[float]] = {"k2v3": [], "k3v2": []}
    out_err: dict[str, list[float]] = {"k2v3": [], "k3v2": []}
    for seed in range(30):
        rng = random.Random(100 + seed)
        keys = _rope_outlier_keys(rng, 48)
        values = [_gauss(rng) for _ in keys]
        target = keys[rng.randrange(len(keys))]
        query = tf.forward([0.6 * t + rng.gauss(0.0, 1.0) for t in target])
        rotated = [tf.forward(k) for k in keys]
        p = _softmax([_dot(query, k) / math.sqrt(D) for k in rotated])
        exact = [math.fsum(pj * v[i] for pj, v in zip(p, values)) for i in range(D)]
        for name, k_bits, v_bits, v_mode in (
            ("k2v3", 2, 3, ScaleMode.UNBIASED_IP),
            ("k3v2", 3, 2, ScaleMode.L2_MMSE),
        ):
            k_hat = [quantize_symmetric_odd(k, k_bits).dequantize() for k in rotated]
            v_hat = [
                quantize_symmetric_odd(v, v_bits).dequantize(v_mode) for v in values
            ]
            q = _softmax([_dot(query, k) / math.sqrt(D) for k in k_hat])
            approx = [math.fsum(qj * v[i] for qj, v in zip(q, v_hat)) for i in range(D)]
            kl[name].append(
                math.fsum(a * math.log(a / b) for a, b in zip(p, q) if a and b)
            )
            out_err[name].append(math.dist(exact, approx) / math.hypot(*exact))
    return {
        name: {
            "kl": statistics.fmean(kl[name]),
            "output_error": statistics.fmean(out_err[name]),
        }
        for name in kl
    }


def test_k3v2_has_lower_attention_weight_kl_on_rope_outlier_keys() -> None:
    result = _attention_comparison()
    assert result["k3v2"]["kl"] < 0.4 * result["k2v3"]["kl"]


def test_k2v3_keeps_lower_output_error_on_the_same_data() -> None:
    """The documented trade-off: a key-side KL win is not an end-to-end win."""
    result = _attention_comparison()
    assert result["k2v3"]["output_error"] < result["k3v2"]["output_error"]


# ---------------------------------------------------------------------------
# 1-bit scale estimators
# ---------------------------------------------------------------------------
def _adversarial_vectors(count: int) -> list[Vector]:
    rng = random.Random(2024)
    one_hot = [0.0] * D
    one_hot[3] = 1.0
    cases: list[Vector] = [
        one_hot,
        [v * 1e150 for v in one_hot],
        [v * 1e-150 for v in one_hot],
        [1.0] + [1e-12] * (D - 1),
        [1e300] * D,
        [1e-300] * D,
        [1.0] * D,
        [-3.0],
        # Alignment exactly at the AM-GM equality point is approached by
        # sparse vectors with about 2/pi of the coordinates non-zero.
        [1.0] * 81 + [0.0] * (D - 81),
    ]
    generators: tuple[Callable[[random.Random], Vector], ...] = (
        _gauss,
        _sparse_outliers,
        _log_normal,
        lambda r: [r.gauss(0.0, 1.0) if r.random() < 0.05 else 1e-9 for _ in range(D)],
    )
    while len(cases) < count:
        cases.append(generators[len(cases) % len(generators)](rng))
    return cases


def test_amgm_norm_ratio_bound_over_10000_vectors() -> None:
    worst = 0.0
    lowest_alignment = 1.0
    for k in _adversarial_vectors(10_000):
        c = one_bit_sign_levels(k)
        ratio = _norm_ratio(k, scale_uip_eb50(k, c))
        worst = max(worst, ratio)
        norm = math.hypot(*k)
        lowest_alignment = min(
            lowest_alignment, math.fsum(abs(v) / norm for v in k) / math.sqrt(len(k))
        )
    assert worst <= AMGM_NORM_RATIO_BOUND
    # Positive controls: the sweep reaches both the bound and very low alignment.
    assert worst > AMGM_NORM_RATIO_BOUND - 1e-3
    assert lowest_alignment < 0.1


def test_amgm_strict_binary64_and_exact_bound_on_boundary_case() -> None:
    from fractions import Fraction

    # Exact pi/2 lower bound to 59 digits (strictly below mathematical pi/2)
    half_pi_lower = Fraction(
        157079632679489661923132169163975144209858469968755291048747, 10**59
    )
    boundary_cases = [
        [9.5141725] + [0.932959272] * 127,
        [9.514172500000001] + [0.932959272] * 127,
        [9.514172499999999] + [0.932959272] * 127,
    ]
    for k in boundary_cases:
        c = one_bit_sign_levels(k)
        for s in (scale_uip_eb50(k, c), scale_uip_damped(k, c, gamma=1.0, mode="eb50")):
            ratio = _norm_ratio(k, s)
            assert ratio <= AMGM_NORM_RATIO_BOUND
            assert ratio > AMGM_NORM_RATIO_BOUND - 1e-9
            exact_k_sq = sum((Fraction(x) * Fraction(x) for x in k), Fraction(0))
            assert Fraction(s) * Fraction(s) * len(k) <= half_pi_lower * exact_k_sq


def test_amgm_near_overflow_vectors_do_not_hang_or_corrupt() -> None:
    from fractions import Fraction

    half_pi_lower = Fraction(
        157079632679489661923132169163975144209858469968755291048747, 10**59
    )
    extreme_cases = [
        [1.5e308, 0.0],
        [1.4448267334569035e308, 0.0],
        [1.5e308, 0.219e308],
        [1.6e308, 0.0, 0.0],
        [1.7e308, 0.0, 0.0, 0.0],
        [1.797e308, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    for k in extreme_cases:
        c = one_bit_sign_levels(k)
        k_norm = math.hypot(*k)
        code_norm = math.sqrt(float(len(k)))
        exact_k_sq = sum((Fraction(x) * Fraction(x) for x in k), Fraction(0))
        for s in (
            scale_uip_eb50(k, c),
            scale_uip_damped(k, c, gamma=1.0, mode="eb50"),
            scale_uip_damped(k, c, gamma=0.5, mode="eb50"),
        ):
            assert math.isfinite(s) and s > 0.0
            assert (s / k_norm) * code_norm <= AMGM_NORM_RATIO_BOUND
            assert Fraction(s) * Fraction(s) * len(k) <= half_pi_lower * exact_k_sq


def test_unbiased_ip_scale_is_not_bounded_positive_control() -> None:
    spike = [0.0] * D
    spike[0] = 1.0
    qv = quantize_symmetric_odd(spike, 1)
    assert _norm_ratio(spike, qv.scales.s_ip) == pytest.approx(math.sqrt(D))


@pytest.mark.parametrize(
    ("generator", "rotate", "floor"),
    [
        (_gauss, False, 1000.0),
        (_sparse_outliers, False, 10.0),
        (_sparse_outliers, True, 100.0),
        (_log_normal, False, 10.0),
        (_log_normal, True, 100.0),
    ],
)
def test_eb50_reduces_norm_ratio_variance_by_distribution(
    generator: Callable[[random.Random], Vector], rotate: bool, floor: float
) -> None:
    rng = random.Random(1)
    tf = SignFWHT128(seed=42)
    uip: list[float] = []
    eb50: list[float] = []
    for _ in range(4_000):
        raw = generator(rng)
        k = list(tf.forward(raw)) if rotate else raw
        c = one_bit_sign_levels(k)
        qv = quantize_symmetric_odd(k, 1)
        uip.append(_norm_ratio(k, qv.scales.s_ip))
        eb50.append(_norm_ratio(k, scale_uip_eb50(k, c)))
    assert statistics.pvariance(uip) > floor * statistics.pvariance(eb50)


def test_eb50_matches_its_formula_away_from_the_prior() -> None:
    # rho_hat is 0.655 and 0.5 here, both away from the prior.
    for k in ([9.0, 1.0, 1.0, 1.0], [2.0, 0.0, 0.0, 0.0]):
        c = one_bit_sign_levels(k)
        dot = math.fsum(x * y for x, y in zip(k, c))
        s_l2 = dot / len(k)
        rho_hat = dot / (math.hypot(*k) * math.sqrt(len(k)))
        expected = s_l2 / (0.5 * rho_hat**2 + 0.5 * RHO_THEORY_1BIT**2)
        assert scale_uip_eb50(k, c) == pytest.approx(expected, rel=1e-12)
    # Literal anchor: s_l2 = 0.5, rho_hat^2 = 0.25, rho_theory^2 = 2/pi.
    assert scale_uip_eb50([2.0, 0.0, 0.0, 0.0], [1, 1, 1, 1]) == pytest.approx(
        0.5 / (0.125 + 1.0 / math.pi), rel=1e-12
    )


def test_oversized_and_subnormal_inputs_raise_value_error() -> None:
    big = 10**400
    calls: tuple[Callable[[], object], ...] = (
        lambda: scale_uip_eb50([big], [1]),
        lambda: one_bit_sign_levels([big]),
        lambda: mean_center_keys([[big]]),
        lambda: estimate_orthogonal_logit_noise(big, 1.0, 0.8),
        lambda: scale_uip_damped([1.0], [1], big),
        lambda: scale_uip_damped([1.0], [1], alpha=big),
        lambda: architectural_1bit_feasibility(128, 8, 1.0, 1.0, max_sigma_perp=big),
        lambda: scale_uip_eb50([5e-324] * 81 + [0.0] * 47, [1] * D),
        lambda: scale_uip_cn([5e-324] * D, [1] * D),
    )
    for call in calls:
        with pytest.raises(ValueError):
            call()


def test_constant_norm_and_damped_gain_identities() -> None:
    k = _log_normal(random.Random(9))
    c = one_bit_sign_levels(k)
    s_l2 = quantize_symmetric_odd(k, 1).scales.s_l2
    assert _norm_ratio(k, scale_uip_cn(k, c)) == pytest.approx(AMGM_NORM_RATIO_BOUND)
    for mode, base in (
        ("eb50", scale_uip_eb50(k, c)),
        ("cn", scale_uip_cn(k, c)),
        ("l2", s_l2),
    ):
        assert scale_uip_damped(k, c, 0.5, mode) == pytest.approx(0.5 * base)
        assert scale_uip_damped(k, c, 1.0, mode=mode) == pytest.approx(base)
    assert scale_uip_damped(k, c, 0.5) == pytest.approx(0.5 * scale_uip_eb50(k, c))
    assert scale_uip_damped(k, c, alpha=0.0) == pytest.approx(s_l2)
    assert scale_uip_damped(k, c, alpha=1.0) == pytest.approx(s_l2 / RHO_THEORY_1BIT**2)
    assert scale_uip_damped(k, c, alpha=0.5) == pytest.approx(
        0.5 * s_l2 * (1.0 + 1.0 / RHO_THEORY_1BIT**2)
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0.0, -0.1, 1.01, True])
def test_gamma_fails_closed(bad: float) -> None:
    with pytest.raises(ValueError):
        scale_uip_damped([1.0, -2.0], [1, -1], bad)
    with pytest.raises(ValueError):
        estimate_orthogonal_logit_noise(1.0, 1.0, RHO_THEORY_1BIT, bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01, 1.01, True])
def test_alpha_fails_closed(bad: float) -> None:
    with pytest.raises(ValueError):
        scale_uip_damped([1.0, -2.0], [1, -1], alpha=bad)


@pytest.mark.parametrize(
    ("k", "c"),
    [
        ([], []),
        ([0.0, 0.0], [1, 1]),
        ([math.nan, 1.0], [1, 1]),
        ([math.inf, 1.0], [1, 1]),
        ([1.0, 1.0], [1]),
        ([1.0, 1.0], [1, 0]),
        ([1.0, 1.0], [1, 3]),
        ([1.0, 1.0], [-1, -1]),
        ([1e308] * 4, [1] * 4),
    ],
)
def test_estimators_fail_closed_on_bad_vectors(k: Vector, c: list[int]) -> None:
    for estimator in (scale_uip_eb50, scale_uip_cn):
        with pytest.raises(ValueError):
            estimator(k, c)


def test_damped_argument_combinations_fail_closed() -> None:
    k, c = [1.0, -2.0], [1, -1]
    with pytest.raises(ValueError):
        scale_uip_damped(k, c)
    with pytest.raises(ValueError):
        scale_uip_damped(k, c, 0.5, alpha=0.5)
    with pytest.raises(ValueError):
        scale_uip_damped(k, c, alpha=0.5, mode="cn")
    with pytest.raises(ValueError):
        scale_uip_damped(k, c, 0.5, "median")


# ---------------------------------------------------------------------------
# Mean-centering, sigma_perp, and the 1-bit advisory
# ---------------------------------------------------------------------------
def test_mean_centering_leaves_softmax_unchanged() -> None:
    rng = random.Random(11)
    keys = [[rng.gauss(2.0, 1.0) for _ in range(D)] for _ in range(32)]
    query = _gauss(rng)
    centered, mu = mean_center_keys(keys)
    assert max(abs(math.fsum(col)) for col in zip(*centered)) < 1e-9
    before = _softmax([_dot(query, k) / math.sqrt(D) for k in keys])
    after = _softmax([_dot(query, k) / math.sqrt(D) for k in centered])
    assert after == pytest.approx(before, rel=1e-9)
    assert abs(_dot(query, mu)) > 1.0  # positive control: the shift is not trivial
    for bad in ([], [[1.0], [1.0, 2.0]], [[math.nan]]):
        with pytest.raises(ValueError):
            mean_center_keys(bad)


@pytest.mark.parametrize("gamma", [1.0, 0.5])
def test_sigma_perp_matches_monte_carlo_within_3_percent(gamma: float) -> None:
    q_rms, k_rms = 1.3, 0.7
    rng = random.Random(31)
    errors: list[float] = []
    for _ in range(4_000):
        k = [rng.gauss(0.0, k_rms) for _ in range(D)]
        q = [rng.gauss(0.0, q_rms) for _ in range(D)]
        c = one_bit_sign_levels(k)
        s = scale_uip_damped(k, c, gamma, "cn")
        errors.append(
            math.fsum(qi * (s * ci - gamma * ki) for qi, ki, ci in zip(q, k, c))
            / math.sqrt(D)
        )
    measured = math.sqrt(statistics.fmean(e * e for e in errors))
    predicted = estimate_orthogonal_logit_noise(q_rms, k_rms, RHO_THEORY_1BIT, gamma)
    assert measured == pytest.approx(predicted, rel=0.03)


def test_sigma_perp_closed_form_and_fail_closed() -> None:
    assert estimate_orthogonal_logit_noise(2.0, 3.0, RHO_THEORY_1BIT) == pytest.approx(
        math.sqrt(math.pi / 2.0 - 1.0) * 6.0
    )
    assert estimate_orthogonal_logit_noise(1.0, 1.0, 1.0) == 0.0
    for args in (
        (0.0, 1.0, 0.8),
        (1.0, -1.0, 0.8),
        (math.nan, 1.0, 0.8),
        (1.0, math.inf, 0.8),
        (1.0, 1.0, 0.0),
        (1.0, 1.0, 1.5),
        (1e200, 1e200, 0.8),
    ):
        with pytest.raises(ValueError):
            estimate_orthogonal_logit_noise(*args)


def test_feasibility_advisory_recommendations() -> None:
    inside = architectural_1bit_feasibility(128, 8, 1.0, 1.0)
    assert (inside.within_envelope, inside.recommended_format) == (True, "k1v1")
    assert inside.reference_bytes_per_kv_d128 == 36 and inside.reasons == ()

    noisy = architectural_1bit_feasibility(128, 8, 2.0, 2.0)
    assert (noisy.recommended_format, noisy.reference_bytes_per_kv_d128) == ("k3v2", 84)
    assert not noisy.sigma_perp_ok and not noisy.within_envelope

    for dim, heads in ((96, 8), (128, 7)):
        small = architectural_1bit_feasibility(dim, heads, 1.0, 1.0)
        assert (small.recommended_format, small.reference_bytes_per_kv_d128) == (
            "k2v2",
            68,
        )
        assert small.reasons and not small.within_envelope
    # The limit itself is inside the envelope; just below it is not.
    at_limit = architectural_1bit_feasibility(
        128, 8, 1.0, 1.0, max_sigma_perp=inside.sigma_perp
    )
    assert at_limit.within_envelope
    below = architectural_1bit_feasibility(
        128, 8, 1.0, 1.0, max_sigma_perp=math.nextafter(inside.sigma_perp, 0.0)
    )
    assert below.recommended_format == "k3v2"
    for bad_dims in ((0, 8), (-128, 8), (129, 8), (128, 0), (128, -1)):
        with pytest.raises(ValueError):
            architectural_1bit_feasibility(*bad_dims, 1.0, 1.0)
    with pytest.raises(ValueError):
        architectural_1bit_feasibility(128, 8, 1.0, 1.0, max_sigma_perp=math.nan)


@pytest.mark.parametrize(
    "module", ["sm75_1bit_scale_estimators.py", "sm75_unbiased_kv_codec.py"]
)
def test_library_modules_have_no_bare_asserts(module: str) -> None:
    tree = ast.parse((REPO_ROOT / "analyzers" / module).read_text(encoding="utf-8"))
    assert not [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
