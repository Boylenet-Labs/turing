# SPDX-License-Identifier: Apache-2.0
"""Scale estimators and noise model for 1-bit (sign) KV keys.

Pure Python standard library, strictly typed, zero-assert. A key ``k`` in
``R^D`` is stored as a sign code ``c`` in ``{-1, +1}^D`` plus one scale ``s``,
and reconstructed as ``k_hat = s * c``. Notation:

- ``s_l2 = <k, c> / ||c||^2`` (L2-MMSE scale)
- ``rho_hat = <k, c> / (||k|| * ||c||)`` (measured alignment)
- ``rho_theory = sqrt(2 / pi)`` (large-``D`` sign alignment of isotropic keys)

Estimators:

- ``uip_eb50``: ``s_l2 / (0.5 * rho_hat^2 + 0.5 * rho_theory^2)``, a fixed
  50/50 shrinkage of the squared alignment toward its prior. By AM-GM the
  denominator is at least ``rho_hat * rho_theory``, hence
  ``||k_hat|| / ||k|| <= 1 / rho_theory = sqrt(pi / 2)``.
- ``uip_cn``: constant-norm scale ``||k|| / (rho_theory * ||c||)``.
- damped gain: any base scale times ``gamma``; or ``alpha`` interpolating
  ``s_l2`` toward ``s_l2 / rho_theory^2``.

These are shrinkage estimators: unlike the unbiased inner-product scale
``||k||^2 / <k, c>``, they do not reproduce ``<k_hat, k> == ||k||^2`` per
vector. The bounds hold in binary64 (subnormal scales are rejected). Storing a
scale as FP16 adds up to about ``2^-11`` relative rounding only for scales in
the FP16 normal range (``>= 2^-14``); smaller scales lose much more precision,
so normalize keys before storing them.

Softmax-invariant key mean-centering (``k - mu_k``) and the closed-form
orthogonal logit-noise estimate ``sigma_perp`` are also provided.

Prior art: EDEN (arXiv:2108.08842), RaBitQ (arXiv:2405.12497), RaBitQCache
(ICML 2026, arXiv:2606.31519), and TurboQuant (arXiv:2504.19874).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Final

from analyzers.sm75_unbiased_kv_codec import (
    KV_CODEC_LAYOUTS,
    KvCodecFormat,
    _require_finite_float,
    _require_positive_float,
    _require_positive_int,
    _safe_fsum,
    _validate_finite_vector,
)

RHO_THEORY_1BIT: Final[float] = math.sqrt(2.0 / math.pi)
AMGM_NORM_RATIO_BOUND: Final[float] = math.sqrt(math.pi / 2.0)
# 59-digit exact lower bound of pi / 2 (mathematical pi/2 = 1.570796326794896619231321691639751442098584699687552910487472...)
_HALF_PI_EXACT_LOWER: Final[Fraction] = Fraction(
    157079632679489661923132169163975144209858469968755291048747,
    10**59,
)
DAMPED_GAIN_MODES: Final[tuple[str, ...]] = ("eb50", "cn", "l2")

# Operating envelope for the 1-bit advisory. These are heuristics, not measured
# quality thresholds: validate on your own model before relying on them.
ADVISORY_MIN_HEAD_DIM: Final[int] = 128
ADVISORY_MIN_KV_HEADS: Final[int] = 8
ADVISORY_MAX_SIGMA_PERP: Final[float] = 1.0


def _require_unit_interval(value: object, name: str) -> float:
    """Validate a finite real in ``(0, 1]``."""
    val = _require_positive_float(value, name)
    if val > 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {val}")
    return val


def _require_result(value: float, name: str) -> float:
    if not math.isfinite(value) or value < sys.float_info.min:
        raise ValueError(f"{name} overflowed or underflowed: {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class _SignStats:
    key: tuple[float, ...]
    s_l2: float
    rho_hat: float
    k_norm: float
    code_norm: float


def _sign_stats(k: Sequence[float], c: Sequence[float]) -> _SignStats:
    """Validate ``(k, c)`` and return the statistics shared by all estimators."""
    key = _validate_finite_vector(k, "k")
    code = _validate_finite_vector(c, "c", expected_len=len(key))
    for idx, level in enumerate(code):
        if level not in (-1.0, 1.0):
            raise ValueError(f"c[{idx}] must be -1 or +1, got {level!r}")
    k_norm = _require_result(math.hypot(*key), "||k||")
    dot = _safe_fsum((x * y for x, y in zip(key, code)), "<k, c>")
    if dot <= 0.0:
        raise ValueError(f"<k, c> must be strictly positive, got {dot!r}")
    code_norm = math.sqrt(float(len(key)))
    return _SignStats(
        key=key,
        s_l2=_require_result(dot / float(len(key)), "s_l2"),
        rho_hat=min(1.0, (dot / k_norm) / code_norm),
        k_norm=k_norm,
        code_norm=code_norm,
    )


def one_bit_sign_levels(k: Sequence[float]) -> tuple[int, ...]:
    """Return the 1-bit sign code of ``k`` (zero maps to ``+1``)."""
    return tuple(1 if v >= 0.0 else -1 for v in _validate_finite_vector(k, "k"))


def _amgm_exceeds_binary64(scale: float, stats: _SignStats) -> bool:
    """Return True if the binary64 norm ratio exceeds ``AMGM_NORM_RATIO_BOUND``
    without overflowing intermediate ``scale * code_norm`` to ``inf``."""
    prod = scale * stats.code_norm
    if math.isfinite(prod):
        return (prod / stats.k_norm) > AMGM_NORM_RATIO_BOUND
    return (scale / stats.k_norm) * stats.code_norm > AMGM_NORM_RATIO_BOUND


def _clamp_amgm_bound(scale: float, stats: _SignStats) -> float:
    """Conservatively step ``scale`` down toward zero by at most a few ULPs so
    both binary64 ``(s * ||c||) / ||k|| <= AMGM_NORM_RATIO_BOUND`` and exact
    mathematical ``s^2 * D / ||k||^2 <= pi / 2`` hold without rounding excess."""
    if not math.isfinite(scale) or scale <= 0.0:
        return scale
    # Overflow-safe fast path: avoids intermediate ``scale * code_norm == inf``
    # on valid finite near-DBL_MAX keys.
    if (scale / stats.k_norm) * stats.code_norm < AMGM_NORM_RATIO_BOUND - 1e-12:
        return scale
    dim = len(stats.key)
    exact_k_sq = sum((Fraction(x) * Fraction(x) for x in stats.key), Fraction(0))
    rhs = _HALF_PI_EXACT_LOWER * exact_k_sq
    while scale > 0.0 and (
        _amgm_exceeds_binary64(scale, stats)
        or (Fraction(scale) * Fraction(scale) * dim) > rhs
    ):
        scale = math.nextafter(scale, 0.0)
    return scale


def _eb50(stats: _SignStats) -> float:
    denom = 0.5 * stats.rho_hat * stats.rho_hat + 0.5 * RHO_THEORY_1BIT**2
    return _clamp_amgm_bound(stats.s_l2 / denom, stats)


def _cn(stats: _SignStats) -> float:
    return stats.k_norm / (RHO_THEORY_1BIT * stats.code_norm)


def scale_uip_eb50(k: Sequence[float], c: Sequence[float]) -> float:
    """AM-GM bounded empirical-Bayes scale (``||s * c|| <= sqrt(pi/2) * ||k||``)."""
    return _require_result(_eb50(_sign_stats(k, c)), "uip_eb50 scale")


def scale_uip_cn(k: Sequence[float], c: Sequence[float]) -> float:
    """Constant-norm scale (``||s * c|| == sqrt(pi/2) * ||k||``)."""
    return _require_result(_cn(_sign_stats(k, c)), "uip_cn scale")


def scale_uip_damped(
    k: Sequence[float],
    c: Sequence[float],
    gamma: float | None = None,
    mode: str | None = None,
    *,
    alpha: float | None = None,
) -> float:
    """Damped-gain 1-bit scale. Supply exactly one of ``gamma`` or ``alpha``.

    ``gamma in (0, 1]`` multiplies the base scale selected by ``mode``
    (``"eb50"`` by default, ``"cn"``, or ``"l2"``). ``alpha in [0, 1]``
    interpolates ``s_l2`` (``alpha=0``) to ``s_l2 / rho_theory^2``
    (``alpha=1``) and does not take a ``mode``; its norm ratio is bounded by
    ``pi / 2``, not by the tighter AM-GM bound.
    """
    if (gamma is None) == (alpha is None):
        raise ValueError("Supply exactly one of gamma or alpha")
    stats = _sign_stats(k, c)
    if alpha is not None:
        if mode is not None:
            raise ValueError("mode applies to gamma only, not to alpha")
        a = _require_finite_float(alpha, "alpha")
        if a < 0.0 or a > 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {a}")
        gain = 1.0 + a * (1.0 / RHO_THEORY_1BIT**2 - 1.0)
        return _require_result(stats.s_l2 * gain, "alpha-damped scale")
    g = _require_unit_interval(gamma, "gamma")
    selected = "eb50" if mode is None else mode
    if selected == "eb50":
        base = _eb50(stats)
    elif selected == "cn":
        base = _cn(stats)
    elif selected == "l2":
        base = stats.s_l2
    else:
        raise ValueError(f"mode must be one of {DAMPED_GAIN_MODES}, got {mode!r}")
    return _require_result(g * base, "damped scale")


def mean_center_keys(
    keys: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """Subtract the mean key ``mu_k``; return ``(centered_keys, mu_k)``.

    ``softmax_i(<q, k_i - mu>)`` equals ``softmax_i(<q, k_i>)`` because
    ``<q, mu>`` shifts every logit equally. This holds only when one ``mu`` is
    shared by all keys competing in the same softmax, so a streaming cache
    must freeze ``mu`` for a block rather than update it per token.
    """
    if isinstance(keys, (str, bytes, bytearray)) or len(keys) == 0:
        raise ValueError("keys must be a non-empty sequence of vectors")
    first = _validate_finite_vector(keys[0], "keys[0]")
    rows = [first] + [
        _validate_finite_vector(row, f"keys[{i}]", expected_len=len(first))
        for i, row in enumerate(keys[1:], 1)
    ]
    mean = tuple(
        _safe_fsum(column, "key mean") / float(len(rows)) for column in zip(*rows)
    )
    centered = tuple(
        _validate_finite_vector([v - m for v, m in zip(row, mean)], "centered key")
        for row in rows
    )
    return centered, mean


def estimate_orthogonal_logit_noise(
    q_rms: float,
    k_mc_rms: float,
    rho_theory: float,
    gamma: float = 1.0,
) -> float:
    """``sigma_perp = gamma * sqrt(1/rho_theory^2 - 1) * q_rms * k_mc_rms``.

    Standard deviation of the logit error ``<q, k_hat - gamma * k> / sqrt(D)``
    from the part of the code orthogonal to the key. ``q_rms`` and
    ``k_mc_rms`` are per-component RMS values (keys mean-centred). Assumes
    constant-norm scaling, large ``D``, and code error directions that are
    isotropic with respect to ``q`` (random rotation or isotropic keys).
    """
    q = _require_positive_float(q_rms, "q_rms")
    k = _require_positive_float(k_mc_rms, "k_mc_rms")
    rho = _require_unit_interval(rho_theory, "rho_theory")
    g = _require_unit_interval(gamma, "gamma")
    if rho == 1.0:
        return 0.0
    ratio = 1.0 / rho
    sigma = g * math.sqrt((ratio - 1.0) * (ratio + 1.0)) * q * k
    return _require_result(sigma, "sigma_perp")


@dataclass(frozen=True, slots=True)
class OneBitFeasibilityReport:
    """Advisory (heuristic) 1-bit key operating-envelope check."""

    head_dim: int
    num_kv_heads: int
    sigma_perp: float
    max_sigma_perp: float
    head_dim_ok: bool
    num_kv_heads_ok: bool
    sigma_perp_ok: bool
    within_envelope: bool
    recommended_format: str
    reference_bytes_per_kv_d128: int
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def architectural_1bit_feasibility(
    head_dim: int,
    num_kv_heads: int,
    q_rms: float,
    k_mc_rms: float,
    *,
    max_sigma_perp: float = ADVISORY_MAX_SIGMA_PERP,
) -> OneBitFeasibilityReport:
    """Advise whether 1-bit keys are inside a heuristic operating envelope.

    Inside: ``k1v1``. Excess ``sigma_perp``: ``k3v2`` (84 B/kv). Only the
    ``head_dim`` or ``num_kv_heads`` floor missed: ``k2v2`` (68 B/kv). This is
    not a quality guarantee; confirm with an end-to-end evaluation.

    There is deliberately no ``gamma``: damping shrinks the signal logits by
    the same factor as the noise, so it cannot move a model into the envelope.
    ``head_dim`` must be a multiple of 32, as the bitplane codecs require.
    """
    dim = _require_positive_int(head_dim, "head_dim")
    heads = _require_positive_int(num_kv_heads, "num_kv_heads")
    if dim % 32 != 0:
        raise ValueError(f"head_dim must be divisible by 32, got {dim}")
    limit = _require_positive_float(max_sigma_perp, "max_sigma_perp")
    sigma = estimate_orthogonal_logit_noise(q_rms, k_mc_rms, RHO_THEORY_1BIT)

    dim_ok = dim >= ADVISORY_MIN_HEAD_DIM
    heads_ok = heads >= ADVISORY_MIN_KV_HEADS
    sigma_ok = sigma <= limit
    reasons: list[str] = []
    if not dim_ok:
        reasons.append(f"head_dim {dim} < {ADVISORY_MIN_HEAD_DIM}")
    if not heads_ok:
        reasons.append(f"num_kv_heads {heads} < {ADVISORY_MIN_KV_HEADS}")
    if not sigma_ok:
        reasons.append(f"sigma_perp {sigma:.4g} > {limit:.4g}")

    if not sigma_ok:
        fmt = KvCodecFormat.K3V2
    elif not (dim_ok and heads_ok):
        fmt = KvCodecFormat.K2V2
    else:
        fmt = KvCodecFormat.K1V1
    return OneBitFeasibilityReport(
        head_dim=dim,
        num_kv_heads=heads,
        sigma_perp=sigma,
        max_sigma_perp=limit,
        head_dim_ok=dim_ok,
        num_kv_heads_ok=heads_ok,
        sigma_perp_ok=sigma_ok,
        within_envelope=dim_ok and heads_ok and sigma_ok,
        recommended_format=fmt.value,
        reference_bytes_per_kv_d128=KV_CODEC_LAYOUTS[fmt].bytes_per_kv,
        reasons=tuple(reasons),
    )
