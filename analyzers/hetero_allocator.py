#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turing (sm_75) Zero-Calibration sigma_perp Heterogeneous KV Allocator,
K1V2-s_cn (52 B/kv) Asymmetric Codec, and 512K/768K/1M Tesla T4 Residency Planner.

Pure Python standard-library, strictly typed (``mypy --strict``), zero-assert
analytical codec, layer allocator, and mixed-precision VRAM residency planner:

1. **``K1V2-s_cn`` (52 B/kv) and ``K1V1-s_cn`` (36 B/kv) Asymmetric Codecs:**
   - 1-bit sign keys with damped single-L2-norm constant-norm scale
     ``s_cn = gamma * sqrt(pi / 2) * ||k_mc||_2 / sqrt(D)`` (``16 B`` at ``D=128``,
     zero division by ``<k, c>``, overflow-safe via max-abs-scaled Euclidean norm
     matching Rust ``scale_k1_cn_f64``).
   - 2-bit symmetric odd L2-MMSE values ``{-3, -1, +1, +3}`` (``32 B``) for
     ``K1V2-s_cn``, or 1-bit symmetric odd L2-MMSE values ``{-1, +1}`` (``16 B``)
     for ``K1V1-s_cn``.
   - ``4 B`` IEEE-754 ``half2(k_scale_f16, v_scale_f16)`` header -> exact
     ``52 B/kv`` (13 ``uint32`` words) for ``K1V2-s_cn`` and ``36 B/kv``
     (9 ``uint32`` words) for ``K1V1-s_cn`` at ``D=128``, byte-identical to
     ``transport/mag_roce_kv/src/hetero_bitplane.rs``.
2. **Zero-Calibration ``sigma_perp``-Guided Heterogeneous Layer Allocator:**
   - Ranks layers deterministically by descending per-layer analytical
     orthogonal logit-noise sensitivity ``sigma_perp`` (tie-broken by lower
     layer index first) and assigns each layer to ``K3V2`` (84 B/kv),
     ``K2V2`` (68 B/kv), ``K1V2_CN`` (52 B/kv), or ``K1V1_CN`` (36 B/kv).
   - Provides explicit Pareto regime guidance: recommends ``uniform_k2v2``
     whenever ``>= 68 B/kv`` fits in VRAM (avoiding 1-bit key noise cliffs),
     and ``sigma_perp``-guided heterogeneous ``48-64 B/kv`` schedules when
     ``uniform_k2v2`` exceeds the available VRAM budget.
3. **512K / 768K / 1M Mixed-Precision Tesla T4 Residency Planner:**
   - Computes exact cold KV footprint from heterogeneous per-layer byte sizes
     ``sum_l(bytes_per_kv[l]) * num_kv_heads * seq_len``, W4 decoder weights,
     hot FP16 window buffer, runtime overhead, AND always explicitly accounts
     for and discloses the ``2,004.0 MiB`` (``1.957 GiB``) untied FP16
     ``embed_tokens + lm_head`` boundary (``128,256 x 4,096 x 2 B x 2`` on
     Llama-3-8B), reporting ``fits_t4_with_fp16_embeddings`` alongside
     ``fits_t4_without_fp16_embeddings`` with zero hidden omissions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from analyzers.sm75_unbiased_kv_codec import (
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    DEFAULT_RUNTIME_OVERHEAD_MIB,
    DEFAULT_SIGN_SEED,
    HEAD_DIM_128,
    LLAMA3_8B_HEAD_DIM,
    LLAMA3_8B_NUM_KV_HEADS,
    LLAMA3_8B_NUM_LAYERS,
    MAX_CONTEXT_LENGTH,
    TESLA_T4_COPY_TO_PEAK_BW_RATIO,
    TESLA_T4_MEASURED_COPY_BW_GB_S,
    TESLA_T4_PEAK_DRAM_BW_GB_S,
    TESLA_T4_REPORTED_VRAM_MIB,
    TESLA_T4_USABLE_VRAM_MIB,
    KvCodecFormat,
    SignFWHT128,
    UnpackedKvRecord,
    _check_finite_recursive,
    _emit_cli_error,
    _parse_context_lengths_csv,
    _require_exact_bool,
    _require_exact_instance,
    _require_exact_non_empty_str,
    _require_exact_tuple,
    _require_finite_float,
    _require_non_negative_float,
    _require_non_negative_int,
    _require_positive_float,
    _require_positive_int,
    _require_uint64,
    _safe_write_stdout,
    _scale_k1_cn_scaled_norm,
    _validate_finite_vector,
    codec_bytes_per_kv_head,
    pack_kv_bytes,
    pack_kv_words,
    quantize_symmetric_odd,
    unpack_kv_bytes,
    unpack_kv_words,
)

# ---------------------------------------------------------------------------
# Architectural, codec, and residency constants
# ---------------------------------------------------------------------------
RHO_THEORY_1BIT: Final[float] = math.sqrt(2.0 / math.pi)
SQRT_HALF_PI: Final[float] = math.sqrt(math.pi / 2.0)
ORTHOGONAL_NOISE_FACTOR_1BIT: Final[float] = math.sqrt(math.pi / 2.0 - 1.0)

K3V2_BYTES_PER_KV_128: Final[int] = 84
K2V2_BYTES_PER_KV_128: Final[int] = 68
K1V2_CN_BYTES_PER_KV_128: Final[int] = 52
K1V1_CN_BYTES_PER_KV_128: Final[int] = 36

K1V2_CN_KEY_WORDS_128: Final[int] = 4
K1V2_CN_VALUE_WORDS_128: Final[int] = 8
K1V2_CN_HEADER_WORDS_128: Final[int] = 1
K1V2_CN_TOTAL_WORDS_128: Final[int] = 13

LLAMA3_8B_VOCAB_SIZE: Final[int] = 128_256
LLAMA3_8B_HIDDEN_SIZE: Final[int] = 4_096
LLAMA3_8B_W4_DECODER_WEIGHTS_MIB: Final[float] = 3_536.0
LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB: Final[float] = (
    2 * LLAMA3_8B_VOCAB_SIZE * LLAMA3_8B_HIDDEN_SIZE * 2
) / float(BYTES_PER_MIB)
DEFAULT_HOT_WINDOW_TOKENS: Final[int] = 1_024
DEFAULT_MIXED_PRECISION_CONTEXTS: Final[tuple[int, ...]] = (
    524_288,
    786_432,
    1_048_576,
)

LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_NOTE: Final[str] = (
    "Untied FP16 embed_tokens (1,002.0 MiB) + lm_head (1,002.0 MiB) = "
    "2,004.0 MiB (1.957 GiB) for Llama-3-8B (vocab=128,256, hidden=4,096). "
    "Every residency row explicitly reports fits_t4_with_fp16_embeddings vs "
    "fits_t4_without_fp16_embeddings (offloaded or quantized embeddings)."
)

PARETO_REGIME_UNIFORM_K2V2: Final[str] = "uniform_k2v2_preferred"
PARETO_REGIME_HETERO_BUDGET: Final[str] = "hetero_sigma_perp_budget_constrained"
PARETO_REGIME_UNIFORM_K1V2: Final[str] = "uniform_k1v2_cn_budget_constrained"
PARETO_REGIME_UNIFORM_K1V1: Final[str] = "uniform_k1v1_cn_extreme_compression"
PARETO_REGIME_UNIFORM_K3V2: Final[str] = "uniform_k3v2_high_fidelity"

MIXED_PRECISION_RESIDENCY_SCHEMA_VERSION: Final[str] = (
    "boylenet.turing.sm75_hetero_residency_planner.v1"
)
MIXED_PRECISION_RESIDENCY_PROVENANCE: Final[str] = "analytical_sm75_model"

VALID_PARETO_REGIMES: Final[frozenset[str]] = frozenset(
    {
        PARETO_REGIME_UNIFORM_K2V2,
        PARETO_REGIME_HETERO_BUDGET,
        PARETO_REGIME_UNIFORM_K1V2,
        PARETO_REGIME_UNIFORM_K1V1,
        PARETO_REGIME_UNIFORM_K3V2,
    }
)


# ---------------------------------------------------------------------------
# Strict validation helpers (zero bare asserts; Py 3.12+3.13+3.14 compatible)
# ---------------------------------------------------------------------------
def _require_bool(value: object, name: str) -> bool:
    return _require_exact_bool(value, name)


def _require_non_empty_str(value: object, name: str) -> str:
    return _require_exact_non_empty_str(value, name)


def _require_head_dim(head_dim: object) -> int:
    dim = _require_positive_int(head_dim, "head_dim")
    if dim % 32 != 0:
        raise ValueError(f"head_dim must be divisible by 32, got {dim}")
    if dim > MAX_CONTEXT_LENGTH:
        raise ValueError(
            f"head_dim ({dim}) exceeds uint64 ceiling ({MAX_CONTEXT_LENGTH})"
        )
    return dim


def _require_normal_positive_float(value: object, name: str) -> float:
    val = _require_positive_float(value, name)
    if val < sys.float_info.min:
        raise ValueError(f"{name} underflowed to subnormal binary64: {val!r}")
    return val


def _require_unit_interval(value: object, name: str) -> float:
    val = _require_normal_positive_float(value, name)
    if val > 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {val}")
    return val


def _require_close_float(
    actual: float,
    expected: float,
    name: str,
    *,
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
) -> None:
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(
            f"Invariant mismatch for {name}: got {actual!r}, expected {expected!r}"
        )


# ---------------------------------------------------------------------------
# 1. K1V2-s_cn (52 B/kv) & K1V1-s_cn (36 B/kv) Asymmetric Codecs
# ---------------------------------------------------------------------------
def scale_k1_cn(k_mc: Sequence[float], *, gamma: float = 1.0) -> float:
    """Compute damped single-L2-norm 1-bit key scale ``s_cn``.

    Formula:
        ``s_cn = gamma * sqrt(pi / 2) * ||k_mc||_2 / sqrt(D)``

    Uses the exact same ``max_abs``-scaled Euclidean norm arithmetic as Rust
    ``mag_roce_kv::hetero_bitplane::scale_k1_cn_f64``:
        ``max_abs * (norm_factor / sqrt(D)) * (gamma * sqrt(pi / 2))``
    with zero alignment dot-product division (``<k, c>`` is never divided by).
    Fails closed with ``ValueError`` on empty, non-finite, zero-norm inputs or
    when the final ``s_cn`` is non-finite or ``< sys.float_info.min``.
    """
    return _scale_k1_cn_scaled_norm(k_mc, gamma=gamma)


def _one_bit_sign_codes(vec: Sequence[float]) -> tuple[int, ...]:
    """Map finite values to unsigned 1-bit codes (``1`` for ``>= 0``, ``0`` for ``< 0``)."""
    return tuple(1 if v >= 0.0 else 0 for v in vec)


def pack_k1v2_cn_words(
    k_codes: Sequence[int],
    v_codes: Sequence[int],
    k_scale: float,
    v_scale: float,
) -> tuple[int, ...]:
    """Pack one ``D=128`` ``K1V2-s_cn`` record into 13 exact SM75 ``uint32`` words."""
    return pack_kv_words(KvCodecFormat.K1V2_CN, k_codes, v_codes, k_scale, v_scale)


def unpack_k1v2_cn_words(words: Sequence[int]) -> UnpackedKvRecord:
    """Unpack 13 ``uint32`` words into an ``UnpackedKvRecord`` for ``K1V2-s_cn``."""
    return unpack_kv_words(KvCodecFormat.K1V2_CN, words)


def pack_k1v2_cn_bytes(
    k_codes: Sequence[int],
    v_codes: Sequence[int],
    k_scale: float,
    v_scale: float,
) -> bytes:
    """Pack one ``D=128`` ``K1V2-s_cn`` record into exact 52 little-endian bytes."""
    return pack_kv_bytes(KvCodecFormat.K1V2_CN, k_codes, v_codes, k_scale, v_scale)


def unpack_k1v2_cn_bytes(payload: bytes | bytearray | memoryview) -> UnpackedKvRecord:
    """Unpack a 52-byte ``K1V2-s_cn`` payload into codes, odd levels, and scales."""
    return unpack_kv_bytes(KvCodecFormat.K1V2_CN, payload)


def encode_k1v2_cn_pair(
    k_mc: Sequence[float],
    v: Sequence[float],
    *,
    gamma: float = 1.0,
    transform: SignFWHT128 | None = None,
    v_refine_steps: int = 0,
) -> bytes:
    """Encode a ``D=128`` mean-centered key + value pair into exact 52-byte ``K1V2-s_cn``.

    - Keys: 1-bit sign codes (``16 B``) scaled by ``s_cn = gamma * sqrt(pi/2) * ||k_mc||_2 / sqrt(128)``.
    - Values: 2-bit symmetric odd codes ``{-3, -1, +1, +3}`` (``32 B``) with L2-MMSE scale.
    - Header: ``4 B`` ``half2(k_scale_f16, v_scale_f16)``.
    """
    k_vec = _validate_finite_vector(k_mc, "k_mc", expected_len=HEAD_DIM_128)
    v_vec = _validate_finite_vector(v, "v", expected_len=HEAD_DIM_128)
    g = _require_unit_interval(gamma, "gamma")
    steps = _require_non_negative_int(v_refine_steps, "v_refine_steps")
    if transform is not None and type(transform) is not SignFWHT128:
        raise TypeError(
            f"transform must be SignFWHT128 or None, got {type(transform).__name__}"
        )

    k_work = transform.forward(k_vec) if transform is not None else k_vec
    v_work = transform.forward(v_vec) if transform is not None else v_vec
    k_codes = _one_bit_sign_codes(k_work)
    k_scale = scale_k1_cn(k_work, gamma=g)
    qv = quantize_symmetric_odd(v_work, 2, refine_steps=steps)
    return pack_k1v2_cn_bytes(k_codes, qv.codes, k_scale, qv.scales.s_l2)


def decode_k1v2_cn_pair(
    payload: bytes | bytearray | memoryview,
    *,
    transform: SignFWHT128 | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Decode a 52-byte ``K1V2-s_cn`` payload back into ``(k_hat, v_hat)``."""
    if transform is not None and type(transform) is not SignFWHT128:
        raise TypeError(
            f"transform must be SignFWHT128 or None, got {type(transform).__name__}"
        )
    rec = unpack_k1v2_cn_bytes(payload)
    k_rec = tuple(rec.k_scale * float(u) for u in rec.k_levels)
    v_rec = tuple(rec.v_scale * float(u) for u in rec.v_levels)
    if transform is not None:
        return transform.inverse(k_rec), transform.inverse(v_rec)
    return k_rec, v_rec


def encode_k1v1_cn_pair(
    k_mc: Sequence[float],
    v: Sequence[float],
    *,
    gamma: float = 1.0,
    transform: SignFWHT128 | None = None,
) -> bytes:
    """Encode a ``D=128`` mean-centered key + value pair into exact 36-byte ``K1V1-s_cn``.

    - Keys: 1-bit sign codes (``16 B``) with damped single-L2-norm scale ``s_cn``.
    - Values: 1-bit symmetric odd codes ``{-1, +1}`` (``16 B``) with L2-MMSE scale.
    - Header: ``4 B`` ``half2(k_scale_f16, v_scale_f16)``.
    """
    k_vec = _validate_finite_vector(k_mc, "k_mc", expected_len=HEAD_DIM_128)
    v_vec = _validate_finite_vector(v, "v", expected_len=HEAD_DIM_128)
    g = _require_unit_interval(gamma, "gamma")
    if transform is not None and type(transform) is not SignFWHT128:
        raise TypeError(
            f"transform must be SignFWHT128 or None, got {type(transform).__name__}"
        )

    k_work = transform.forward(k_vec) if transform is not None else k_vec
    v_work = transform.forward(v_vec) if transform is not None else v_vec
    k_codes = _one_bit_sign_codes(k_work)
    k_scale = scale_k1_cn(k_work, gamma=g)
    qv = quantize_symmetric_odd(v_work, 1)
    return pack_kv_bytes(KvCodecFormat.K1V1, k_codes, qv.codes, k_scale, qv.scales.s_l2)


def decode_k1v1_cn_pair(
    payload: bytes | bytearray | memoryview,
    *,
    transform: SignFWHT128 | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Decode a 36-byte ``K1V1-s_cn`` payload back into ``(k_hat, v_hat)``."""
    if transform is not None and type(transform) is not SignFWHT128:
        raise TypeError(
            f"transform must be SignFWHT128 or None, got {type(transform).__name__}"
        )
    rec = unpack_kv_bytes(KvCodecFormat.K1V1, payload)
    k_rec = tuple(rec.k_scale * float(u) for u in rec.k_levels)
    v_rec = tuple(rec.v_scale * float(u) for u in rec.v_levels)
    if transform is not None:
        return transform.inverse(k_rec), transform.inverse(v_rec)
    return k_rec, v_rec


# ---------------------------------------------------------------------------
# 2. Zero-Calibration sigma_perp-Guided Heterogeneous Layer Allocator
# ---------------------------------------------------------------------------
class HeteroLayerFormat(str, Enum):
    """Per-layer quantized KV formats supported by the heterogeneous allocator."""

    K3V2 = "k3v2"
    K2V2 = "k2v2"
    K1V2_CN = "k1v2_cn"
    K1V1_CN = "k1v1_cn"


HETERO_LAYER_FORMATS: Final[tuple[HeteroLayerFormat, ...]] = (
    HeteroLayerFormat.K3V2,
    HeteroLayerFormat.K2V2,
    HeteroLayerFormat.K1V2_CN,
    HeteroLayerFormat.K1V1_CN,
)

_HETERO_TO_CODEC_FORMAT: Final[dict[HeteroLayerFormat, KvCodecFormat]] = {
    HeteroLayerFormat.K3V2: KvCodecFormat.K3V2,
    HeteroLayerFormat.K2V2: KvCodecFormat.K2V2,
    HeteroLayerFormat.K1V2_CN: KvCodecFormat.K1V2_CN,
    HeteroLayerFormat.K1V1_CN: KvCodecFormat.K1V1,
}


class HeteroSchedulePreset(str, Enum):
    """Canonical heterogeneous and uniform layer allocation schedules."""

    UNIFORM_K3V2 = "uniform_k3v2"
    UNIFORM_K2V2 = "uniform_k2v2"
    TOP25_K3V2_MID50_K2V2_BOT25_K1V1 = "top25_k3v2_mid50_k2v2_bot25_k1v1"
    TOP50_K3V2_BOT50_K1V1 = "top50_k3v2_bot50_k1v1"
    UNIFORM_K1V2_CN = "uniform_k1v2_cn"
    TOP25_K3V2_BOT75_K1V1 = "top25_k3v2_bot75_k1v1"
    UNIFORM_K1V1_CN = "uniform_k1v1_cn"


DEFAULT_PLANNER_SCHEDULES: Final[tuple[HeteroSchedulePreset, ...]] = (
    HeteroSchedulePreset.UNIFORM_K2V2,
    HeteroSchedulePreset.TOP25_K3V2_MID50_K2V2_BOT25_K1V1,
    HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1,
    HeteroSchedulePreset.UNIFORM_K1V2_CN,
    HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1,
    HeteroSchedulePreset.UNIFORM_K1V1_CN,
)


def hetero_format_bytes_per_kv(
    fmt: HeteroLayerFormat, head_dim: int = HEAD_DIM_128
) -> int:
    """Return exact hardware-aligned bytes per KV head-token for ``fmt``."""
    if not isinstance(fmt, HeteroLayerFormat):
        raise TypeError(
            f"fmt must be a HeteroLayerFormat, got {type(fmt).__name__}: {fmt!r}"
        )
    dim = _require_head_dim(head_dim)
    return codec_bytes_per_kv_head(_HETERO_TO_CODEC_FORMAT[fmt], dim)


def hetero_format_to_codec_format(fmt: HeteroLayerFormat) -> KvCodecFormat:
    """Map ``HeteroLayerFormat`` to its wire/bitplane ``KvCodecFormat``."""
    if not isinstance(fmt, HeteroLayerFormat):
        raise TypeError(
            f"fmt must be a HeteroLayerFormat, got {type(fmt).__name__}: {fmt!r}"
        )
    return _HETERO_TO_CODEC_FORMAT[fmt]


def compute_layer_sigma_perp_scores(
    layer_q_rms: Sequence[float],
    layer_k_mc_rms: Sequence[float],
    *,
    gamma: float = 1.0,
) -> tuple[float, ...]:
    """Compute zero-calibration per-layer 1-bit orthogonal logit noise ``sigma_perp``.

    ``sigma_perp[l] = gamma * sqrt(pi / 2 - 1) * q_rms[l] * k_mc_rms[l]``.
    """
    q_vals = _validate_finite_vector(layer_q_rms, "layer_q_rms")
    k_vals = _validate_finite_vector(
        layer_k_mc_rms, "layer_k_mc_rms", expected_len=len(q_vals)
    )
    g = _require_unit_interval(gamma, "gamma")
    factor = g * ORTHOGONAL_NOISE_FACTOR_1BIT
    scores: list[float] = []
    for idx, (q_rms, k_rms) in enumerate(zip(q_vals, k_vals)):
        q_pos = _require_normal_positive_float(q_rms, f"layer_q_rms[{idx}]")
        k_pos = _require_normal_positive_float(k_rms, f"layer_k_mc_rms[{idx}]")
        sigma = factor * q_pos * k_pos
        if not math.isfinite(sigma) or sigma < sys.float_info.min:
            raise ValueError(
                f"layer[{idx}] sigma_perp overflowed or underflowed: {sigma!r}"
            )
        scores.append(sigma)
    return tuple(scores)


def _validate_sigma_perp_scores(
    sigma_perp_by_layer: Sequence[float],
    *,
    num_layers: int | None = None,
) -> tuple[float, ...]:
    if isinstance(sigma_perp_by_layer, (str, bytes, bytearray)):
        raise TypeError(
            f"sigma_perp_by_layer must be a numeric sequence, "
            f"got {type(sigma_perp_by_layer).__name__}"
        )
    if not isinstance(sigma_perp_by_layer, Sequence):
        raise TypeError(
            f"sigma_perp_by_layer must be a sequence, "
            f"got {type(sigma_perp_by_layer).__name__}"
        )
    if len(sigma_perp_by_layer) == 0:
        raise ValueError("sigma_perp_by_layer must be non-empty")
    if num_layers is not None:
        expected_layers = _require_positive_int(num_layers, "num_layers")
        if len(sigma_perp_by_layer) != expected_layers:
            raise ValueError(
                f"sigma_perp_by_layer length ({len(sigma_perp_by_layer)}) "
                f"must equal num_layers ({expected_layers})"
            )
    out: list[float] = []
    for idx, raw in enumerate(sigma_perp_by_layer):
        out.append(_require_normal_positive_float(raw, f"sigma_perp_by_layer[{idx}]"))
    return tuple(out)


def _deterministic_sigma_ranking(scores: Sequence[float]) -> tuple[int, ...]:
    """Return layer indices sorted by ``sigma_perp`` descending, tie-broken by layer index."""
    return tuple(sorted(range(len(scores)), key=lambda i: (-scores[i], i)))


@dataclass(frozen=True, slots=True)
class LayerFormatAssignment:
    """Validated per-layer KV format assignment with anti-forgery invariants."""

    layer_index: int
    sigma_perp: float
    sigma_perp_rank: int
    fmt: HeteroLayerFormat
    bytes_per_kv: int
    head_dim: int = HEAD_DIM_128

    def __post_init__(self) -> None:
        _require_non_negative_int(self.layer_index, "layer_index")
        _require_normal_positive_float(self.sigma_perp, "sigma_perp")
        _require_non_negative_int(self.sigma_perp_rank, "sigma_perp_rank")
        fmt = _require_exact_instance(self.fmt, HeteroLayerFormat, "fmt")
        dim = _require_head_dim(self.head_dim)
        bpkv = _require_positive_int(self.bytes_per_kv, "bytes_per_kv")
        expected_bytes = hetero_format_bytes_per_kv(fmt, dim)
        if bpkv != expected_bytes:
            raise ValueError(
                f"bytes_per_kv ({bpkv}) does not match {fmt.value} at "
                f"head_dim={dim} (expected {expected_bytes})"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "sigma_perp": self.sigma_perp,
            "sigma_perp_rank": self.sigma_perp_rank,
            "fmt": self.fmt.value,
            "bytes_per_kv": self.bytes_per_kv,
            "head_dim": self.head_dim,
        }


@dataclass(frozen=True, slots=True)
class HeteroAllocationPlan:
    """Deeply immutable heterogeneous per-layer KV plan with anti-forgery guards."""

    num_layers: int
    head_dim: int
    schedule_name: str
    target_bytes_per_kv: float | None
    assignments: tuple[LayerFormatAssignment, ...]
    total_bytes_per_kv_across_layers: int
    avg_bytes_per_kv: float
    k3v2_layers: int
    k2v2_layers: int
    k1v2_cn_layers: int
    k1v1_cn_layers: int
    pareto_regime: str
    pareto_guidance: str

    def __post_init__(self) -> None:
        n_layers = _require_positive_int(self.num_layers, "num_layers")
        dim = _require_head_dim(self.head_dim)
        sched_name = _require_non_empty_str(self.schedule_name, "schedule_name")
        target: float | None = None
        if self.target_bytes_per_kv is not None:
            target = _require_normal_positive_float(
                self.target_bytes_per_kv, "target_bytes_per_kv"
            )
        raw_assignments = _require_exact_tuple(self.assignments, "assignments")
        if len(raw_assignments) != n_layers:
            raise ValueError(
                f"assignments length ({len(raw_assignments)}) must equal "
                f"num_layers ({n_layers})"
            )

        seen_layers: set[int] = set()
        checked_assignments: list[LayerFormatAssignment] = []
        scores: list[float] = []
        counts: dict[HeteroLayerFormat, int] = dict.fromkeys(HETERO_LAYER_FORMATS, 0)
        total_bytes = 0

        for expected_idx, raw_item in enumerate(raw_assignments):
            item = _require_exact_instance(
                raw_item, LayerFormatAssignment, f"assignments[{expected_idx}]"
            )
            if item.head_dim != dim:
                raise ValueError(
                    f"assignments[{expected_idx}].head_dim ({item.head_dim}) "
                    f"must equal plan head_dim ({dim})"
                )
            if item.layer_index != expected_idx:
                raise ValueError(
                    f"Layer assignments must cover 0..{n_layers - 1} exactly once "
                    f"in layer order; expected index {expected_idx}, got {item.layer_index}"
                )
            if item.layer_index in seen_layers:
                raise ValueError(
                    f"Duplicate layer assignment for layer {item.layer_index}"
                )
            seen_layers.add(item.layer_index)
            checked_assignments.append(item)
            scores.append(item.sigma_perp)
            counts[item.fmt] += 1
            total_bytes += item.bytes_per_kv

        expected_order = _deterministic_sigma_ranking(scores)
        expected_rank = {
            layer_idx: rank for rank, layer_idx in enumerate(expected_order)
        }
        for item in checked_assignments:
            if item.sigma_perp_rank != expected_rank[item.layer_index]:
                raise ValueError(
                    f"assignments[{item.layer_index}].sigma_perp_rank "
                    f"({item.sigma_perp_rank}) does not match deterministic "
                    f"sigma_perp ranking (expected {expected_rank[item.layer_index]})"
                )

        formats_by_rank = tuple(checked_assignments[i].fmt for i in expected_order)
        bytes_by_rank = tuple(
            checked_assignments[i].bytes_per_kv for i in expected_order
        )
        for rank in range(1, n_layers):
            if bytes_by_rank[rank] > bytes_by_rank[rank - 1]:
                raise ValueError(
                    f"bytes_per_kv must be non-increasing with sigma_perp_rank: "
                    f"rank {rank - 1} has {bytes_by_rank[rank - 1]} B/kv < "
                    f"rank {rank} has {bytes_by_rank[rank]} B/kv"
                )

        declared_total = _require_positive_int(
            self.total_bytes_per_kv_across_layers,
            "total_bytes_per_kv_across_layers",
        )
        if declared_total != total_bytes:
            raise ValueError(
                f"total_bytes_per_kv_across_layers ({declared_total}) != "
                f"exact sum of layer bytes ({total_bytes})"
            )

        declared_avg = _require_normal_positive_float(
            self.avg_bytes_per_kv, "avg_bytes_per_kv"
        )
        try:
            expected_avg = total_bytes / float(n_layers)
        except OverflowError as exc:
            raise ValueError("avg_bytes_per_kv overflowed binary64") from exc
        if not math.isfinite(expected_avg) or expected_avg < sys.float_info.min:
            raise ValueError(
                f"avg_bytes_per_kv overflowed or underflowed: {expected_avg!r}"
            )
        _require_close_float(
            declared_avg,
            expected_avg,
            "avg_bytes_per_kv",
            rel_tol=0.0,
            abs_tol=1e-12,
        )

        if target is not None and Fraction(total_bytes, n_layers) > Fraction(target):
            raise ValueError(
                f"Average bytes/kv ({expected_avg:.6f}) exceeds "
                f"target_bytes_per_kv ({target:.6f})"
            )

        _validate_schedule_name_for_formats(
            sched_name,
            formats_by_rank,
            total_bytes=total_bytes,
            num_layers=n_layers,
            head_dim=dim,
            target_bytes_per_kv=target,
        )

        c_k3 = _require_non_negative_int(self.k3v2_layers, "k3v2_layers")
        c_k2 = _require_non_negative_int(self.k2v2_layers, "k2v2_layers")
        c_k1v2 = _require_non_negative_int(self.k1v2_cn_layers, "k1v2_cn_layers")
        c_k1v1 = _require_non_negative_int(self.k1v1_cn_layers, "k1v1_cn_layers")
        if (
            c_k3 != counts[HeteroLayerFormat.K3V2]
            or c_k2 != counts[HeteroLayerFormat.K2V2]
            or c_k1v2 != counts[HeteroLayerFormat.K1V2_CN]
            or c_k1v1 != counts[HeteroLayerFormat.K1V1_CN]
            or (c_k3 + c_k2 + c_k1v2 + c_k1v1) != n_layers
        ):
            raise ValueError(
                f"Format layer counts ({c_k3}, {c_k2}, {c_k1v2}, {c_k1v1}) do not "
                f"match assignments ({counts[HeteroLayerFormat.K3V2]}, "
                f"{counts[HeteroLayerFormat.K2V2]}, "
                f"{counts[HeteroLayerFormat.K1V2_CN]}, "
                f"{counts[HeteroLayerFormat.K1V1_CN]})"
            )

        expected_regime, expected_guidance = _pareto_guidance_for_allocation(
            formats_by_rank=formats_by_rank,
            avg_bytes_per_kv=expected_avg,
            head_dim=dim,
            budget_bytes_per_kv=target,
        )
        regime = _require_non_empty_str(self.pareto_regime, "pareto_regime")
        if regime not in VALID_PARETO_REGIMES or regime != expected_regime:
            raise ValueError(
                f"Forged pareto_regime={regime!r}; expected {expected_regime!r}"
            )
        guidance = _require_non_empty_str(self.pareto_guidance, "pareto_guidance")
        if guidance != expected_guidance:
            raise ValueError(
                "Forged pareto_guidance does not match assigned formats and head_dim"
            )

    @property
    def layer_bytes_per_kv(self) -> tuple[int, ...]:
        """Exact per-layer byte footprint tuple indexed ``0..num_layers-1``."""
        return tuple(a.bytes_per_kv for a in self.assignments)

    @property
    def layer_formats(self) -> tuple[HeteroLayerFormat, ...]:
        """Exact per-layer format tuple indexed ``0..num_layers-1``."""
        return tuple(a.fmt for a in self.assignments)

    @property
    def format_counts(self) -> dict[str, int]:
        """Fresh copy of per-format layer counts."""
        return {
            HeteroLayerFormat.K3V2.value: self.k3v2_layers,
            HeteroLayerFormat.K2V2.value: self.k2v2_layers,
            HeteroLayerFormat.K1V2_CN.value: self.k1v2_cn_layers,
            HeteroLayerFormat.K1V1_CN.value: self.k1v1_cn_layers,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "head_dim": self.head_dim,
            "schedule_name": self.schedule_name,
            "target_bytes_per_kv": self.target_bytes_per_kv,
            "total_bytes_per_kv_across_layers": self.total_bytes_per_kv_across_layers,
            "avg_bytes_per_kv": self.avg_bytes_per_kv,
            "format_counts": self.format_counts,
            "pareto_regime": self.pareto_regime,
            "pareto_guidance": self.pareto_guidance,
            "assignments": [a.as_dict() for a in self.assignments],
        }


def _resolve_schedule_preset(
    schedule: HeteroSchedulePreset | str,
) -> HeteroSchedulePreset:
    if type(schedule) is HeteroSchedulePreset and isinstance(
        schedule, HeteroSchedulePreset
    ):
        return schedule
    if type(schedule) is not str or not isinstance(schedule, str):
        raise TypeError(
            f"schedule must be HeteroSchedulePreset or str, got {type(schedule).__name__}"
        )
    key = schedule.strip().lower()
    for preset in HeteroSchedulePreset:
        if preset.value == key:
            return preset
    allowed = ", ".join(p.value for p in HeteroSchedulePreset)
    raise ValueError(f"Unknown schedule {schedule!r}; expected one of: {allowed}")


def _pareto_guidance_for_allocation(
    *,
    formats_by_rank: Sequence[HeteroLayerFormat],
    avg_bytes_per_kv: float,
    head_dim: int,
    budget_bytes_per_kv: float | None,
) -> tuple[str, str]:
    b_k2v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K2V2, head_dim)
    b_k3v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K3V2, head_dim)
    b_k1v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V2_CN, head_dim)
    b_k1v1 = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V1_CN, head_dim)
    unique = set(formats_by_rank)

    if unique == {HeteroLayerFormat.K2V2}:
        return (
            PARETO_REGIME_UNIFORM_K2V2,
            (
                f"Uniform K2V2 ({b_k2v2} B/kv at D={head_dim}) is recommended "
                f"whenever >= {b_k2v2} B/kv fits based on E52 4K PPL and 512K "
                "latency measurements: keeping all layers on 2-bit keys avoids "
                "1-bit orthogonal logit-noise cliffs; validate quality on your "
                "target model and context length."
            ),
        )
    if unique == {HeteroLayerFormat.K3V2}:
        return (
            PARETO_REGIME_UNIFORM_K3V2,
            (
                f"Uniform K3V2 ({b_k3v2} B/kv at D={head_dim}) allocates 3-bit "
                "keys across every layer with zero 1-bit layers; prefer "
                f"uniform_k2v2 ({b_k2v2} B/kv) when tighter VRAM headroom is needed."
            ),
        )
    if unique == {HeteroLayerFormat.K1V2_CN}:
        return (
            PARETO_REGIME_UNIFORM_K1V2,
            (
                f"Uniform K1V2-s_cn ({b_k1v2} B/kv at D={head_dim}) retains 2-bit "
                "L2-MMSE values everywhere under 1-bit s_cn keys when uniform_k2v2 "
                f"({b_k2v2} B/kv) OOMs; compare against sigma_perp-guided "
                "heterogeneous schedules on high-sigma_perp layers."
            ),
        )
    if unique == {HeteroLayerFormat.K1V1_CN}:
        return (
            PARETO_REGIME_UNIFORM_K1V1,
            (
                f"Uniform K1V1-s_cn ({b_k1v1} B/kv at D={head_dim}) is the "
                "minimum-footprint regime for 768K-1M residency when higher "
                "byte budgets OOM; all layers operate under 1-bit key noise."
            ),
        )
    if budget_bytes_per_kv is not None:
        cmp_op = "<" if budget_bytes_per_kv < b_k2v2 else ">="
        budget_note = (
            f"target budget {budget_bytes_per_kv:.2f} B/kv {cmp_op} {b_k2v2} B/kv"
        )
    else:
        cmp_op = "<" if avg_bytes_per_kv < b_k2v2 else ">="
        budget_note = f"average {avg_bytes_per_kv:.2f} B/kv {cmp_op} {b_k2v2} B/kv"
    return (
        PARETO_REGIME_HETERO_BUDGET,
        (
            f"sigma_perp-guided heterogeneous allocation ({avg_bytes_per_kv:.2f} B/kv, "
            f"{budget_note}): recommended when uniform_k2v2 ({b_k2v2} B/kv) OOMs, "
            "assigning highest-sigma_perp layers to K3V2/K2V2 while compressing "
            "low-sigma_perp layers to K1V2-s_cn/K1V1-s_cn. Prefer uniform_k2v2 "
            f"whenever >= {b_k2v2} B/kv fits."
        ),
    )


def _formats_for_preset(
    preset: HeteroSchedulePreset, num_layers: int
) -> list[HeteroLayerFormat]:
    if preset == HeteroSchedulePreset.UNIFORM_K3V2:
        return [HeteroLayerFormat.K3V2] * num_layers
    if preset == HeteroSchedulePreset.UNIFORM_K2V2:
        return [HeteroLayerFormat.K2V2] * num_layers
    if preset == HeteroSchedulePreset.UNIFORM_K1V2_CN:
        return [HeteroLayerFormat.K1V2_CN] * num_layers
    if preset == HeteroSchedulePreset.UNIFORM_K1V1_CN:
        return [HeteroLayerFormat.K1V1_CN] * num_layers
    if preset == HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1:
        n_k3 = num_layers // 4
        return [HeteroLayerFormat.K3V2] * n_k3 + [HeteroLayerFormat.K1V1_CN] * (
            num_layers - n_k3
        )
    if preset == HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1:
        n_k3 = num_layers // 2
        return [HeteroLayerFormat.K3V2] * n_k3 + [HeteroLayerFormat.K1V1_CN] * (
            num_layers - n_k3
        )
    if preset == HeteroSchedulePreset.TOP25_K3V2_MID50_K2V2_BOT25_K1V1:
        n_k3 = num_layers // 4
        n_k2 = num_layers // 2
        return (
            [HeteroLayerFormat.K3V2] * n_k3
            + [HeteroLayerFormat.K2V2] * n_k2
            + [HeteroLayerFormat.K1V1_CN] * (num_layers - n_k3 - n_k2)
        )
    raise ValueError(f"Unsupported schedule preset: {preset!r}")


def _canonical_budget_schedule_name(total_bytes_per_kv: int, num_layers: int) -> str:
    """Return an exact, injective canonical budget name from achieved ``total / num_layers``.

    Derived strictly from the exact achieved rational ``Fraction(total, num_layers)``
    (never a rounded caller target), guaranteeing zero name collisions between
    distinct achieved footprints:
    - Integer average (e.g. ``1920 / 32 = 60``): ``"budget_60b_sigma_perp"``
    - Exact terminating base-10 decimal (e.g. ``1904 / 32 = 59.5``):
      ``"budget_59p5b_sigma_perp"``
    - Non-terminating reduced rational (e.g. ``172 / 3``):
      ``"budget_172over3b_sigma_perp"``
    """
    total = _require_positive_int(total_bytes_per_kv, "total_bytes_per_kv")
    layers = _require_positive_int(num_layers, "num_layers")
    frac = Fraction(total, layers)
    if frac.denominator == 1:
        return f"budget_{frac.numerator}b_sigma_perp"
    q = frac.denominator
    pow2 = 0
    while q % 2 == 0:
        q //= 2
        pow2 += 1
    pow5 = 0
    while q % 5 == 0:
        q //= 5
        pow5 += 1
    if q == 1:
        scale_pow = max(pow2, pow5)
        scaled = frac.numerator * (5 ** (scale_pow - pow5)) * (2 ** (scale_pow - pow2))
        int_part, frac_part = divmod(scaled, 10**scale_pow)
        frac_str = f"{frac_part:0{scale_pow}d}".rstrip("0")
        return f"budget_{int_part}p{frac_str}b_sigma_perp"
    return f"budget_{frac.numerator}over{frac.denominator}b_sigma_perp"


def _validate_schedule_name_for_formats(
    sched_name: str,
    formats_by_rank: tuple[HeteroLayerFormat, ...],
    *,
    total_bytes: int,
    num_layers: int,
    head_dim: int,
    target_bytes_per_kv: float | None = None,
) -> None:
    """Enforce that ``sched_name`` authentically matches ``formats_by_rank`` and ``total_bytes``."""
    if sched_name != sched_name.strip():
        raise ValueError(
            f"schedule_name must not contain leading/trailing whitespace: {sched_name!r}"
        )

    if target_bytes_per_kv is not None:
        expected_sched, expected_formats = _formats_for_budget_fraction(
            num_layers, Fraction(target_bytes_per_kv), head_dim
        )
        if formats_by_rank != tuple(expected_formats):
            raise ValueError(
                f"Assigned formats conflict with target_bytes_per_kv="
                f"{target_bytes_per_kv!r} allocation"
            )
        if sched_name != expected_sched:
            raise ValueError(
                f"Forged schedule_name={sched_name!r} for target_bytes_per_kv="
                f"{target_bytes_per_kv!r}; expected {expected_sched!r}"
            )
        return

    normalized_sched = sched_name.lower()
    for preset in HeteroSchedulePreset:
        if normalized_sched == preset.value:
            if sched_name != preset.value:
                raise ValueError(
                    f"Preset schedule_name must use canonical form "
                    f"{preset.value!r}, got {sched_name!r}"
                )
            expected_preset_formats = tuple(_formats_for_preset(preset, num_layers))
            if formats_by_rank != expected_preset_formats:
                raise ValueError(
                    f"schedule_name={sched_name!r} conflicts with assigned "
                    "per-layer formats by sigma_perp_rank"
                )
            return

    canonical_budget_name = _canonical_budget_schedule_name(total_bytes, num_layers)
    expected_budget_sched, expected_budget_formats = _formats_for_budget_fraction(
        num_layers, Fraction(total_bytes, num_layers), head_dim
    )
    if (
        sched_name != canonical_budget_name
        or sched_name != expected_budget_sched
        or formats_by_rank != tuple(expected_budget_formats)
    ):
        raise ValueError(
            f"Forged or non-canonical schedule_name={sched_name!r} for assigned "
            f"per-layer formats (achieved {total_bytes}/{num_layers} B/kv; "
            f"expected matching preset or {expected_budget_sched!r})"
        )


def _formats_for_budget_fraction(
    num_layers: int,
    budget_frac: Fraction,
    head_dim: int,
) -> tuple[str, list[HeteroLayerFormat]]:
    b_k3 = hetero_format_bytes_per_kv(HeteroLayerFormat.K3V2, head_dim)
    b_k2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K2V2, head_dim)
    b_k1v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V2_CN, head_dim)
    b_k1v1 = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V1_CN, head_dim)

    if budget_frac < Fraction(b_k1v1):
        raise ValueError(
            f"target_bytes_per_kv ({float(budget_frac)}) is below minimum "
            f"supported K1V1-s_cn footprint ({b_k1v1} B/kv at head_dim={head_dim})"
        )

    # Honest Pareto rule: whenever uniform K2V2 (>= 68 B/kv at D=128) fits,
    # recommend uniform_k2v2 rather than mixing 1-bit and 3-bit layers.
    if budget_frac >= Fraction(b_k2):
        return (
            HeteroSchedulePreset.UNIFORM_K2V2.value,
            [HeteroLayerFormat.K2V2] * num_layers,
        )

    max_total_bytes = int(budget_frac * num_layers)

    # Monotonic heterogeneous bands below uniform_k2v2 (1-bit key layer count
    # is strictly non-increasing as target_bytes_per_kv increases across
    # b_k1v1..b_k2; explicit preset top50_k3v2_bot50_k1v1 remains available
    # via schedule=HeteroSchedulePreset.TOP50_K3V2_BOT50_K1V1):
    # - 64..68 B/kv (at D=128): top25 K3V2 + mid50 K2V2 + bot25 K1V1 + greedy fill
    # - 48..64 B/kv (at D=128): top25 K3V2 + bot75 K1V1 + greedy K2V2/K1V2 fill
    # - 36..48 B/kv (at D=128): upgrade top sigma_perp layers while staying <= budget
    top25_mid50_k3 = num_layers // 4
    top25_mid50_k2 = num_layers // 2
    top25_mid50_total = (
        top25_mid50_k3 * b_k3
        + top25_mid50_k2 * b_k2
        + (num_layers - top25_mid50_k3 - top25_mid50_k2) * b_k1v1
    )

    top25_k3 = num_layers // 4
    top25_total = top25_k3 * b_k3 + (num_layers - top25_k3) * b_k1v1

    formats: list[HeteroLayerFormat]
    start_idx: int
    used_bytes: int
    schedule_name: str

    if max_total_bytes >= top25_mid50_total and top25_mid50_k2 > 0:
        formats = _formats_for_preset(
            HeteroSchedulePreset.TOP25_K3V2_MID50_K2V2_BOT25_K1V1, num_layers
        )
        start_idx = top25_mid50_k3 + top25_mid50_k2
        used_bytes = top25_mid50_total
        schedule_name = HeteroSchedulePreset.TOP25_K3V2_MID50_K2V2_BOT25_K1V1.value
    elif max_total_bytes >= top25_total and top25_k3 > 0:
        formats = _formats_for_preset(
            HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1, num_layers
        )
        start_idx = top25_k3
        used_bytes = top25_total
        schedule_name = HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1.value
    else:
        formats = [HeteroLayerFormat.K1V1_CN] * num_layers
        used_bytes = num_layers * b_k1v1
        delta_k3 = b_k3 - b_k1v1
        idx = 0
        while idx < num_layers and (used_bytes + delta_k3) <= max_total_bytes:
            formats[idx] = HeteroLayerFormat.K3V2
            used_bytes += delta_k3
            idx += 1
        start_idx = idx
        schedule_name = (
            HeteroSchedulePreset.UNIFORM_K1V1_CN.value
            if idx == 0
            else _canonical_budget_schedule_name(used_bytes, num_layers)
        )

    # Greedily spend remaining headroom monotonically in descending sigma_perp rank:
    # K1V1_CN -> K2V2 first, then at most one trailing K1V1_CN -> K1V2_CN so
    # bytes_per_kv stays strictly non-increasing with sigma_perp rank.
    delta_k2 = b_k2 - b_k1v1
    delta_k1v2 = b_k1v2 - b_k1v1
    upgraded = False
    idx = start_idx
    while idx < num_layers and (used_bytes + delta_k2) <= max_total_bytes:
        formats[idx] = HeteroLayerFormat.K2V2
        used_bytes += delta_k2
        idx += 1
        upgraded = True
    if idx < num_layers and (used_bytes + delta_k1v2) <= max_total_bytes:
        formats[idx] = HeteroLayerFormat.K1V2_CN
        used_bytes += delta_k1v2
        upgraded = True

    if upgraded:
        schedule_name = _canonical_budget_schedule_name(used_bytes, num_layers)
    return schedule_name, formats


def _formats_for_budget(
    num_layers: int,
    target_bytes_per_kv: float,
    head_dim: int,
) -> tuple[str, list[HeteroLayerFormat]]:
    return _formats_for_budget_fraction(
        num_layers, Fraction(target_bytes_per_kv), head_dim
    )


def allocate_hetero_layers(
    sigma_perp_by_layer: Sequence[float],
    *,
    num_layers: int | None = None,
    target_bytes_per_kv: float | None = None,
    schedule: HeteroSchedulePreset | str | None = None,
    head_dim: int = HEAD_DIM_128,
) -> HeteroAllocationPlan:
    """Deterministically assign per-layer KV formats guided by zero-calibration ``sigma_perp``.

    Supply exactly one of ``target_bytes_per_kv`` or ``schedule``.
    """
    if (target_bytes_per_kv is None) == (schedule is None):
        raise ValueError("Supply exactly one of target_bytes_per_kv or schedule")

    scores = _validate_sigma_perp_scores(sigma_perp_by_layer, num_layers=num_layers)
    n_layers = len(scores)
    dim = _require_head_dim(head_dim)

    checked_target: float | None = None
    if schedule is not None:
        preset = _resolve_schedule_preset(schedule)
        schedule_name = preset.value
        formats_by_rank = _formats_for_preset(preset, n_layers)
    else:
        checked_target = _require_normal_positive_float(
            target_bytes_per_kv, "target_bytes_per_kv"
        )
        schedule_name, formats_by_rank = _formats_for_budget(
            n_layers, checked_target, dim
        )

    ranked_layers = _deterministic_sigma_ranking(scores)
    assignment_by_layer: list[LayerFormatAssignment | None] = [None] * n_layers
    counts: dict[HeteroLayerFormat, int] = dict.fromkeys(HETERO_LAYER_FORMATS, 0)
    total_bytes = 0

    for rank, layer_idx in enumerate(ranked_layers):
        fmt = formats_by_rank[rank]
        bpkv = hetero_format_bytes_per_kv(fmt, dim)
        assignment_by_layer[layer_idx] = LayerFormatAssignment(
            layer_index=layer_idx,
            sigma_perp=scores[layer_idx],
            sigma_perp_rank=rank,
            fmt=fmt,
            bytes_per_kv=bpkv,
            head_dim=dim,
        )
        counts[fmt] += 1
        total_bytes += bpkv

    assignments = tuple(item for item in assignment_by_layer if item is not None)
    avg_bytes = total_bytes / float(n_layers)
    pareto_regime, pareto_guidance = _pareto_guidance_for_allocation(
        formats_by_rank=formats_by_rank,
        avg_bytes_per_kv=avg_bytes,
        head_dim=dim,
        budget_bytes_per_kv=checked_target,
    )

    plan = HeteroAllocationPlan(
        num_layers=n_layers,
        head_dim=dim,
        schedule_name=schedule_name,
        target_bytes_per_kv=checked_target,
        assignments=assignments,
        total_bytes_per_kv_across_layers=total_bytes,
        avg_bytes_per_kv=avg_bytes,
        k3v2_layers=counts[HeteroLayerFormat.K3V2],
        k2v2_layers=counts[HeteroLayerFormat.K2V2],
        k1v2_cn_layers=counts[HeteroLayerFormat.K1V2_CN],
        k1v1_cn_layers=counts[HeteroLayerFormat.K1V1_CN],
        pareto_regime=pareto_regime,
        pareto_guidance=pareto_guidance,
    )
    _check_finite_recursive(plan.as_dict(), "HeteroAllocationPlan")
    return plan


# ---------------------------------------------------------------------------
# 3. 512K / 768K / 1M Mixed-Precision Tesla T4 Residency Planner
# ---------------------------------------------------------------------------
def compute_untied_fp16_embeddings_mib(
    vocab_size: int = LLAMA3_8B_VOCAB_SIZE,
    hidden_size: int = LLAMA3_8B_HIDDEN_SIZE,
    *,
    tied: bool = False,
) -> float:
    """Compute exact FP16 ``embed_tokens`` (+ ``lm_head`` when untied) footprint in MiB."""
    v = _require_positive_int(vocab_size, "vocab_size")
    h = _require_positive_int(hidden_size, "hidden_size")
    is_tied = _require_bool(tied, "tied")
    matrices = 1 if is_tied else 2
    total_bytes = matrices * v * h * 2
    try:
        mib = total_bytes / float(BYTES_PER_MIB)
    except OverflowError as exc:
        raise ValueError("FP16 embeddings MiB overflowed binary64") from exc
    if not math.isfinite(mib) or mib <= 0.0:
        raise ValueError(f"Invalid FP16 embeddings MiB: {mib!r}")
    return mib


@dataclass(frozen=True, slots=True)
class MixedPrecisionResidencyConfig:
    """Model and GPU memory configuration explicitly modeling untied FP16 embeddings.

    Defaults model Llama-3-8B (32 layers, 8 KV heads, ``D=128``) on Tesla T4
    (``15,095.1 MiB`` usable / ``15,360.0 MiB`` reported):
    - ``w4_weights_mib = 3,536.0 MiB`` (W4 decoder blocks without FP16 embeddings)
    - ``untied_fp16_embeddings_mib = 2,004.0 MiB`` (exact ``embed_tokens + lm_head``
      in FP16: ``2 x 128,256 x 4,096 x 2 B`` -> ``5,540.0 MiB`` total with W4 blocks)
    - ``hot_window_tokens = 1,024`` (``128.0 MiB`` FP16 hot window)
    - ``runtime_overhead_mib = 512.0 MiB``
    """

    model_name: str = "Llama-3-8B"
    num_layers: int = LLAMA3_8B_NUM_LAYERS
    num_kv_heads: int = LLAMA3_8B_NUM_KV_HEADS
    head_dim: int = LLAMA3_8B_HEAD_DIM
    w4_weights_mib: float = LLAMA3_8B_W4_DECODER_WEIGHTS_MIB
    untied_fp16_embeddings_mib: float = LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB
    hot_window_tokens: int = DEFAULT_HOT_WINDOW_TOKENS
    runtime_overhead_mib: float = DEFAULT_RUNTIME_OVERHEAD_MIB
    vram_mib: float = TESLA_T4_USABLE_VRAM_MIB
    dram_bw_gb_s: float = TESLA_T4_PEAK_DRAM_BW_GB_S
    measured_copy_bw_gb_s: float = TESLA_T4_MEASURED_COPY_BW_GB_S
    embeddings_disclosure: str = LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_NOTE

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_name, "model_name")
        _require_non_empty_str(self.embeddings_disclosure, "embeddings_disclosure")
        n_layers = _require_positive_int(self.num_layers, "num_layers")
        n_heads = _require_positive_int(self.num_kv_heads, "num_kv_heads")
        dim = _require_head_dim(self.head_dim)
        w4 = _require_non_negative_float(self.w4_weights_mib, "w4_weights_mib")
        emb = _require_non_negative_float(
            self.untied_fp16_embeddings_mib, "untied_fp16_embeddings_mib"
        )
        hot = _require_non_negative_int(self.hot_window_tokens, "hot_window_tokens")
        if hot > MAX_CONTEXT_LENGTH:
            raise ValueError(
                f"hot_window_tokens ({hot}) exceeds uint64 ceiling ({MAX_CONTEXT_LENGTH})"
            )
        runtime = _require_non_negative_float(
            self.runtime_overhead_mib, "runtime_overhead_mib"
        )
        vram = _require_normal_positive_float(self.vram_mib, "vram_mib")
        dram_bw = _require_normal_positive_float(self.dram_bw_gb_s, "dram_bw_gb_s")
        copy_bw = _require_normal_positive_float(
            self.measured_copy_bw_gb_s, "measured_copy_bw_gb_s"
        )
        if copy_bw > dram_bw:
            raise ValueError(
                f"measured_copy_bw_gb_s ({copy_bw}) cannot exceed dram_bw_gb_s ({dram_bw})"
            )
        hot_bytes = hot * n_layers * n_heads * dim * 4
        try:
            hot_mib = hot_bytes / float(BYTES_PER_MIB)
        except OverflowError as exc:
            raise ValueError(
                "hot_window_tokens byte conversion overflowed binary64"
            ) from exc
        if not math.isfinite(w4 + emb + runtime + hot_mib):
            raise ValueError("Static VRAM components overflowed binary64")
        for label, val in (
            ("w4_weights_mib", w4),
            ("untied_fp16_embeddings_mib", emb),
            ("runtime_overhead_mib", runtime),
            ("vram_mib", vram),
        ):
            if not math.isfinite(val * float(BYTES_PER_MIB)):
                raise ValueError(f"{label} ({val!r}) overflows byte conversion")
        if not math.isfinite(dram_bw * 1e9) or not math.isfinite(copy_bw * 1e9):
            raise ValueError("Bandwidth conversion overflowed binary64")

    @property
    def hot_kv_bytes(self) -> int:
        return (
            self.hot_window_tokens
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * 4
        )

    @property
    def hot_kv_mib(self) -> float:
        return self.hot_kv_bytes / float(BYTES_PER_MIB)

    @property
    def static_mib_without_fp16_embeddings(self) -> float:
        return self.w4_weights_mib + self.runtime_overhead_mib + self.hot_kv_mib

    @property
    def static_mib_with_fp16_embeddings(self) -> float:
        return self.static_mib_without_fp16_embeddings + self.untied_fp16_embeddings_mib

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "hot_kv_bytes": self.hot_kv_bytes,
            "hot_kv_mib": self.hot_kv_mib,
            "static_mib_without_fp16_embeddings": self.static_mib_without_fp16_embeddings,
            "static_mib_with_fp16_embeddings": self.static_mib_with_fp16_embeddings,
            "tesla_t4_usable_vram_mib": TESLA_T4_USABLE_VRAM_MIB,
            "tesla_t4_reported_vram_mib": TESLA_T4_REPORTED_VRAM_MIB,
        }


LLAMA3_8B_T4_MIXED_PRECISION_CONFIG: Final[MixedPrecisionResidencyConfig] = (
    MixedPrecisionResidencyConfig()
)


@dataclass(frozen=True, slots=True)
class MixedPrecisionResidencyRow:
    """Validated heterogeneous residency row with anti-forgery invariants."""

    schedule_name: str
    seq_len: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    layer_bytes_per_kv: tuple[int, ...]
    avg_bytes_per_kv: float
    cold_bytes_per_token: int
    cold_kv_bytes: int
    cold_kv_mib: float
    cold_kv_gib: float
    hot_window_tokens: int
    hot_kv_bytes: int
    hot_kv_mib: float
    w4_weights_mib: float
    untied_fp16_embeddings_mib: float
    runtime_overhead_mib: float
    total_mib_without_fp16_embeddings: float
    total_mib_with_fp16_embeddings: float
    vram_mib: float
    headroom_mib_without_fp16_embeddings: float
    headroom_mib_with_fp16_embeddings: float
    fits_target_without_fp16_embeddings: bool
    fits_target_with_fp16_embeddings: bool
    fits_t4_without_fp16_embeddings: bool
    fits_t4_with_fp16_embeddings: bool
    fits_reported_t4_without_fp16_embeddings: bool
    fits_reported_t4_with_fp16_embeddings: bool
    compression_vs_fp16_x: float
    cold_kv_bw_ceiling_tok_s: float
    total_bw_ceiling_without_fp16_embeddings_tok_s: float
    total_bw_ceiling_with_fp16_embeddings_tok_s: float
    embeddings_disclosure: str

    def __post_init__(self) -> None:
        sched_name = _require_non_empty_str(self.schedule_name, "schedule_name")
        seq = _require_positive_int(self.seq_len, "seq_len")
        if seq > MAX_CONTEXT_LENGTH:
            raise ValueError(f"seq_len ({seq}) exceeds uint64 ceiling")
        n_layers = _require_positive_int(self.num_layers, "num_layers")
        n_heads = _require_positive_int(self.num_kv_heads, "num_kv_heads")
        dim = _require_head_dim(self.head_dim)

        raw_layer_bytes = _require_exact_tuple(
            self.layer_bytes_per_kv, "layer_bytes_per_kv"
        )
        if len(raw_layer_bytes) != n_layers:
            raise ValueError(
                f"layer_bytes_per_kv length ({len(raw_layer_bytes)}) "
                f"must equal num_layers ({n_layers})"
            )
        bytes_to_fmt: dict[int, HeteroLayerFormat] = {
            hetero_format_bytes_per_kv(fmt, dim): fmt for fmt in HETERO_LAYER_FORMATS
        }
        sum_layer_bytes = 0
        checked_layer_bytes: list[int] = []
        for idx, b in enumerate(raw_layer_bytes):
            checked_b = _require_positive_int(b, f"layer_bytes_per_kv[{idx}]")
            if checked_b not in bytes_to_fmt:
                raise ValueError(
                    f"layer_bytes_per_kv[{idx}]={checked_b} is not a valid "
                    f"heterogeneous format byte size for head_dim={dim} "
                    f"(expected one of {sorted(bytes_to_fmt)})"
                )
            sum_layer_bytes += checked_b
            checked_layer_bytes.append(checked_b)
        row_formats_by_rank = tuple(
            bytes_to_fmt[b] for b in sorted(checked_layer_bytes, reverse=True)
        )
        _validate_schedule_name_for_formats(
            sched_name,
            row_formats_by_rank,
            total_bytes=sum_layer_bytes,
            num_layers=n_layers,
            head_dim=dim,
        )

        avg_b = _require_normal_positive_float(
            self.avg_bytes_per_kv, "avg_bytes_per_kv"
        )
        try:
            expected_avg = sum_layer_bytes / float(n_layers)
        except OverflowError as exc:
            raise ValueError("avg_bytes_per_kv overflowed binary64") from exc
        if not math.isfinite(expected_avg) or expected_avg < sys.float_info.min:
            raise ValueError(
                f"avg_bytes_per_kv overflowed or underflowed: {expected_avg!r}"
            )
        _require_close_float(
            avg_b,
            expected_avg,
            "avg_bytes_per_kv",
            rel_tol=0.0,
            abs_tol=1e-12,
        )

        expected_cold_bpt = sum_layer_bytes * n_heads
        cold_bpt = _require_positive_int(
            self.cold_bytes_per_token, "cold_bytes_per_token"
        )
        if cold_bpt != expected_cold_bpt:
            raise ValueError(
                f"cold_bytes_per_token ({cold_bpt}) != exact sum_l(bytes_per_kv[l]) * "
                f"num_kv_heads ({expected_cold_bpt})"
            )

        expected_cold_bytes = expected_cold_bpt * seq
        cold_bytes = _require_positive_int(self.cold_kv_bytes, "cold_kv_bytes")
        if cold_bytes != expected_cold_bytes:
            raise ValueError(
                f"cold_kv_bytes ({cold_bytes}) != expected ({expected_cold_bytes})"
            )
        try:
            cold_kv_bytes_f = float(expected_cold_bytes)
            expected_cold_mib = expected_cold_bytes / float(BYTES_PER_MIB)
            expected_cold_gib = expected_cold_bytes / float(BYTES_PER_GIB)
        except OverflowError as exc:
            raise ValueError("cold_kv_bytes overflowed binary64") from exc
        if (
            not math.isfinite(cold_kv_bytes_f)
            or cold_kv_bytes_f <= 0.0
            or not math.isfinite(expected_cold_mib)
            or not math.isfinite(expected_cold_gib)
        ):
            raise ValueError("cold_kv_bytes overflowed binary64")
        _require_close_float(
            _require_normal_positive_float(self.cold_kv_mib, "cold_kv_mib"),
            expected_cold_mib,
            "cold_kv_mib",
        )
        _require_close_float(
            _require_normal_positive_float(self.cold_kv_gib, "cold_kv_gib"),
            expected_cold_gib,
            "cold_kv_gib",
        )

        hot_toks = _require_non_negative_int(
            self.hot_window_tokens, "hot_window_tokens"
        )
        if hot_toks > MAX_CONTEXT_LENGTH:
            raise ValueError(
                f"hot_window_tokens ({hot_toks}) exceeds uint64 ceiling "
                f"({MAX_CONTEXT_LENGTH})"
            )
        expected_hot_bytes = hot_toks * n_layers * n_heads * dim * 4
        hot_bytes = _require_non_negative_int(self.hot_kv_bytes, "hot_kv_bytes")
        if hot_bytes != expected_hot_bytes:
            raise ValueError(
                f"hot_kv_bytes ({hot_bytes}) != expected ({expected_hot_bytes})"
            )
        try:
            hot_kv_bytes_f = float(expected_hot_bytes)
            expected_hot_mib = expected_hot_bytes / float(BYTES_PER_MIB)
        except OverflowError as exc:
            raise ValueError("hot_kv_bytes overflowed binary64") from exc
        if not math.isfinite(hot_kv_bytes_f) or not math.isfinite(expected_hot_mib):
            raise ValueError("hot_kv_bytes overflowed binary64")
        _require_close_float(
            _require_non_negative_float(self.hot_kv_mib, "hot_kv_mib"),
            expected_hot_mib,
            "hot_kv_mib",
        )

        w4 = _require_non_negative_float(self.w4_weights_mib, "w4_weights_mib")
        emb = _require_non_negative_float(
            self.untied_fp16_embeddings_mib, "untied_fp16_embeddings_mib"
        )
        runtime = _require_non_negative_float(
            self.runtime_overhead_mib, "runtime_overhead_mib"
        )
        vram = _require_normal_positive_float(self.vram_mib, "vram_mib")

        expected_tot_no_emb = w4 + runtime + expected_hot_mib + expected_cold_mib
        expected_tot_with_emb = expected_tot_no_emb + emb
        if not math.isfinite(expected_tot_no_emb) or not math.isfinite(
            expected_tot_with_emb
        ):
            raise ValueError("Total MiB computation overflowed binary64")
        tot_no_emb = _require_normal_positive_float(
            self.total_mib_without_fp16_embeddings, "total_mib_without_fp16_embeddings"
        )
        tot_with_emb = _require_normal_positive_float(
            self.total_mib_with_fp16_embeddings, "total_mib_with_fp16_embeddings"
        )
        _require_close_float(
            tot_no_emb, expected_tot_no_emb, "total_mib_without_fp16_embeddings"
        )
        _require_close_float(
            tot_with_emb, expected_tot_with_emb, "total_mib_with_fp16_embeddings"
        )

        expected_headroom_no_emb = vram - expected_tot_no_emb
        expected_headroom_with_emb = vram - expected_tot_with_emb
        if not math.isfinite(expected_headroom_no_emb) or not math.isfinite(
            expected_headroom_with_emb
        ):
            raise ValueError("Headroom MiB computation overflowed binary64")
        _require_close_float(
            _require_finite_float(
                self.headroom_mib_without_fp16_embeddings,
                "headroom_mib_without_fp16_embeddings",
            ),
            expected_headroom_no_emb,
            "headroom_mib_without_fp16_embeddings",
        )
        _require_close_float(
            _require_finite_float(
                self.headroom_mib_with_fp16_embeddings,
                "headroom_mib_with_fp16_embeddings",
            ),
            expected_headroom_with_emb,
            "headroom_mib_with_fp16_embeddings",
        )

        # Judge every residency flag against exact recomputed expected totals
        # (and require declared total_mib_* to agree on every boundary so
        # tolerance-slack boundary flips like TESLA_T4_USABLE_VRAM_MIB + 1e-9
        # are always rejected).
        checks = (
            (
                "fits_target_without_fp16_embeddings",
                self.fits_target_without_fp16_embeddings,
                expected_tot_no_emb <= vram,
                tot_no_emb <= vram,
            ),
            (
                "fits_target_with_fp16_embeddings",
                self.fits_target_with_fp16_embeddings,
                expected_tot_with_emb <= vram,
                tot_with_emb <= vram,
            ),
            (
                "fits_t4_without_fp16_embeddings",
                self.fits_t4_without_fp16_embeddings,
                expected_tot_no_emb <= TESLA_T4_USABLE_VRAM_MIB,
                tot_no_emb <= TESLA_T4_USABLE_VRAM_MIB,
            ),
            (
                "fits_t4_with_fp16_embeddings",
                self.fits_t4_with_fp16_embeddings,
                expected_tot_with_emb <= TESLA_T4_USABLE_VRAM_MIB,
                tot_with_emb <= TESLA_T4_USABLE_VRAM_MIB,
            ),
            (
                "fits_reported_t4_without_fp16_embeddings",
                self.fits_reported_t4_without_fp16_embeddings,
                expected_tot_no_emb <= TESLA_T4_REPORTED_VRAM_MIB,
                tot_no_emb <= TESLA_T4_REPORTED_VRAM_MIB,
            ),
            (
                "fits_reported_t4_with_fp16_embeddings",
                self.fits_reported_t4_with_fp16_embeddings,
                expected_tot_with_emb <= TESLA_T4_REPORTED_VRAM_MIB,
                tot_with_emb <= TESLA_T4_REPORTED_VRAM_MIB,
            ),
        )
        for flag_name, actual_flag, expected_flag, declared_flag in checks:
            checked_flag = _require_bool(actual_flag, flag_name)
            if checked_flag is not expected_flag or declared_flag is not expected_flag:
                raise ValueError(
                    f"Forged residency flag or boundary mismatch for "
                    f"{flag_name}={checked_flag!r}; expected {expected_flag!r}"
                )

        try:
            expected_compression = float(dim * 4) / expected_avg
        except OverflowError as exc:
            raise ValueError("compression_vs_fp16_x overflowed binary64") from exc
        if not math.isfinite(expected_compression) or expected_compression <= 0.0:
            raise ValueError(
                f"compression_vs_fp16_x overflowed or became invalid: {expected_compression!r}"
            )
        _require_close_float(
            _require_normal_positive_float(
                self.compression_vs_fp16_x, "compression_vs_fp16_x"
            ),
            expected_compression,
            "compression_vs_fp16_x",
        )

        cold_bw = _require_normal_positive_float(
            self.cold_kv_bw_ceiling_tok_s, "cold_kv_bw_ceiling_tok_s"
        )
        bw_no_emb = _require_normal_positive_float(
            self.total_bw_ceiling_without_fp16_embeddings_tok_s,
            "total_bw_ceiling_without_fp16_embeddings_tok_s",
        )
        bw_with_emb = _require_normal_positive_float(
            self.total_bw_ceiling_with_fp16_embeddings_tok_s,
            "total_bw_ceiling_with_fp16_embeddings_tok_s",
        )
        w4_bytes = w4 * float(BYTES_PER_MIB)
        emb_bytes = emb * float(BYTES_PER_MIB)
        stream_no_emb = w4_bytes + hot_kv_bytes_f + cold_kv_bytes_f
        stream_with_emb = stream_no_emb + emb_bytes
        if (
            not math.isfinite(w4_bytes)
            or not math.isfinite(emb_bytes)
            or not math.isfinite(stream_no_emb)
            or stream_no_emb <= 0.0
            or not math.isfinite(stream_with_emb)
            or stream_with_emb <= 0.0
        ):
            raise ValueError("Bandwidth stream size overflowed or became invalid")
        implied_peak_bps = cold_bw * cold_kv_bytes_f
        if not math.isfinite(implied_peak_bps) or implied_peak_bps < sys.float_info.min:
            raise ValueError(
                f"Implied DRAM bandwidth ({implied_peak_bps!r} B/s) overflowed or underflowed"
            )
        expected_bw_no_emb = cold_bw * (cold_kv_bytes_f / stream_no_emb)
        expected_bw_with_emb = cold_bw * (cold_kv_bytes_f / stream_with_emb)
        _require_close_float(
            bw_no_emb,
            expected_bw_no_emb,
            "total_bw_ceiling_without_fp16_embeddings_tok_s",
            rel_tol=1e-12,
            abs_tol=0.0,
        )
        _require_close_float(
            bw_with_emb,
            expected_bw_with_emb,
            "total_bw_ceiling_with_fp16_embeddings_tok_s",
            rel_tol=1e-12,
            abs_tol=0.0,
        )
        _require_non_empty_str(self.embeddings_disclosure, "embeddings_disclosure")

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["layer_bytes_per_kv"] = list(self.layer_bytes_per_kv)
        return data


@dataclass(frozen=True, slots=True)
class MixedPrecisionResidencyPlan:
    """Complete 512K/768K/1M mixed-precision Tesla T4 residency plan."""

    schema_version: str
    provenance: str
    config: MixedPrecisionResidencyConfig
    context_lengths: tuple[int, ...]
    allocations: tuple[HeteroAllocationPlan, ...]
    rows: tuple[MixedPrecisionResidencyRow, ...]
    recommended_without_fp16_embeddings: tuple[tuple[int, str | None], ...]
    recommended_with_fp16_embeddings: tuple[tuple[int, str | None], ...]
    pareto_recommendations: tuple[tuple[int, str], ...]
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        schema = _require_non_empty_str(self.schema_version, "schema_version")
        if schema != MIXED_PRECISION_RESIDENCY_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {MIXED_PRECISION_RESIDENCY_SCHEMA_VERSION!r}, "
                f"got {schema!r}"
            )
        prov = _require_non_empty_str(self.provenance, "provenance")
        if prov != MIXED_PRECISION_RESIDENCY_PROVENANCE:
            raise ValueError(
                f"provenance must be {MIXED_PRECISION_RESIDENCY_PROVENANCE!r}, "
                f"got {prov!r}"
            )
        cfg = _require_exact_instance(
            self.config, MixedPrecisionResidencyConfig, "config"
        )
        raw_contexts = _require_exact_tuple(self.context_lengths, "context_lengths")
        if len(raw_contexts) == 0:
            raise ValueError(
                "context_lengths must be a non-empty exact tuple of positive ints"
            )
        checked_contexts: list[int] = []
        for idx, ctx in enumerate(raw_contexts):
            checked_ctx = _require_positive_int(ctx, f"context_lengths[{idx}]")
            if checked_ctx > MAX_CONTEXT_LENGTH:
                raise ValueError(
                    f"context_lengths[{idx}] ({checked_ctx}) exceeds uint64 ceiling "
                    f"({MAX_CONTEXT_LENGTH})"
                )
            checked_contexts.append(checked_ctx)
        if len(set(checked_contexts)) != len(checked_contexts):
            raise ValueError("context_lengths must not contain duplicates")

        raw_allocations = _require_exact_tuple(self.allocations, "allocations")
        if len(raw_allocations) == 0:
            raise ValueError("allocations must be a non-empty exact tuple")
        alloc_by_name: dict[str, HeteroAllocationPlan] = {}
        for idx, raw_alloc in enumerate(raw_allocations):
            alloc = _require_exact_instance(
                raw_alloc, HeteroAllocationPlan, f"allocations[{idx}]"
            )
            if alloc.num_layers != cfg.num_layers:
                raise ValueError(
                    f"allocations[{idx}].num_layers ({alloc.num_layers}) != "
                    f"config.num_layers ({cfg.num_layers})"
                )
            if alloc.head_dim != cfg.head_dim:
                raise ValueError(
                    f"allocations[{idx}].head_dim ({alloc.head_dim}) != "
                    f"config.head_dim ({cfg.head_dim})"
                )
            if alloc.schedule_name in alloc_by_name:
                raise ValueError(
                    f"Duplicate schedule_name in allocations: {alloc.schedule_name!r}"
                )
            alloc_by_name[alloc.schedule_name] = alloc

        raw_rows = _require_exact_tuple(self.rows, "rows")
        expected_row_count = len(raw_allocations) * len(checked_contexts)
        if len(raw_rows) != expected_row_count:
            raise ValueError(
                f"rows length ({len(raw_rows)}) != len(allocations) * "
                f"len(context_lengths) ({expected_row_count})"
            )
        rows_by_ctx: dict[int, list[MixedPrecisionResidencyRow]] = {
            ctx: [] for ctx in checked_contexts
        }
        seen_pairs: set[tuple[str, int]] = set()
        for idx, raw_row in enumerate(raw_rows):
            row = _require_exact_instance(
                raw_row, MixedPrecisionResidencyRow, f"rows[{idx}]"
            )
            if row.schedule_name not in alloc_by_name:
                raise ValueError(
                    f"rows[{idx}].schedule_name ({row.schedule_name!r}) not in allocations"
                )
            if row.seq_len not in rows_by_ctx:
                raise ValueError(
                    f"rows[{idx}].seq_len ({row.seq_len}) not in context_lengths"
                )
            pair = (row.schedule_name, row.seq_len)
            if pair in seen_pairs:
                raise ValueError(f"Duplicate residency row for {pair!r}")
            seen_pairs.add(pair)
            expected_row = plan_mixed_precision_residency_row(
                cfg, alloc_by_name[row.schedule_name], row.seq_len
            )
            if row != expected_row:
                raise ValueError(
                    f"rows[{idx}] ({row.schedule_name!r}, seq_len={row.seq_len}) "
                    "does not match exact recomputation from plan config and allocation"
                )
            rows_by_ctx[row.seq_len].append(row)

        for label, raw_entries_obj, require_emb in (
            (
                "recommended_without_fp16_embeddings",
                self.recommended_without_fp16_embeddings,
                False,
            ),
            (
                "recommended_with_fp16_embeddings",
                self.recommended_with_fp16_embeddings,
                True,
            ),
        ):
            raw_entries = _require_exact_tuple(raw_entries_obj, label)
            if len(raw_entries) != len(checked_contexts):
                raise ValueError(f"{label} must align 1-to-1 with context_lengths")
            for idx, (raw_entry, expected_ctx) in enumerate(
                zip(raw_entries, checked_contexts)
            ):
                entry = _require_exact_tuple(raw_entry, f"{label}[{idx}]")
                if len(entry) != 2:
                    raise ValueError(
                        f"{label}[{idx}] must be an exact 2-tuple (int, str | None), "
                        f"got length {len(entry)}"
                    )
                ctx_obj, rec_obj = entry
                if type(ctx_obj) is not int or not isinstance(ctx_obj, int):
                    raise ValueError(
                        f"{label}[{idx}] context key must be an exact int, "
                        f"got {type(ctx_obj).__name__}: {ctx_obj!r}"
                    )
                if ctx_obj != expected_ctx:
                    raise ValueError(
                        f"{label} context key {ctx_obj!r} != expected {expected_ctx}"
                    )
                rec: str | None
                if rec_obj is None:
                    rec = None
                else:
                    rec = _require_non_empty_str(rec_obj, f"{label}[{ctx_obj}]")
                expected_rec = _select_recommended_schedule(
                    rows_by_ctx[ctx_obj], require_fp16_embeddings=require_emb
                )
                if rec != expected_rec:
                    raise ValueError(
                        f"Forged {label}[{ctx_obj}]={rec!r}; expected {expected_rec!r}"
                    )

        raw_pareto = _require_exact_tuple(
            self.pareto_recommendations, "pareto_recommendations"
        )
        if len(raw_pareto) != len(checked_contexts):
            raise ValueError(
                "pareto_recommendations must align 1-to-1 with context_lengths"
            )
        expected_pareto_recs = _compute_pareto_recommendations(
            cfg, checked_contexts, rows_by_ctx
        )
        for idx, (raw_entry, expected_ctx) in enumerate(
            zip(raw_pareto, checked_contexts)
        ):
            entry = _require_exact_tuple(raw_entry, f"pareto_recommendations[{idx}]")
            if len(entry) != 2:
                raise ValueError(
                    f"pareto_recommendations[{idx}] must be an exact 2-tuple "
                    f"(int, str), got length {len(entry)}"
                )
            ctx_obj, msg_obj = entry
            if type(ctx_obj) is not int or not isinstance(ctx_obj, int):
                raise ValueError(
                    f"pareto_recommendations[{idx}] context key must be an exact int, "
                    f"got {type(ctx_obj).__name__}: {ctx_obj!r}"
                )
            if ctx_obj != expected_ctx:
                raise ValueError(
                    f"pareto_recommendations context key {ctx_obj!r} != "
                    f"expected {expected_ctx}"
                )
            _require_non_empty_str(msg_obj, f"pareto_recommendations[{ctx_obj}]")
        if raw_pareto != expected_pareto_recs:
            raise ValueError(
                "Forged pareto_recommendations do not match plan config, "
                "allocations, and rows"
            )

        raw_notes = _require_exact_tuple(self.notes, "notes")
        if len(raw_notes) == 0:
            raise ValueError("notes must be a non-empty exact tuple of disclosure strings")
        checked_notes: list[str] = []
        for idx, note in enumerate(raw_notes):
            checked_notes.append(_require_non_empty_str(note, f"notes[{idx}]"))
        if cfg.embeddings_disclosure not in checked_notes:
            raise ValueError("notes must include config.embeddings_disclosure")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance,
            "config": self.config.as_dict(),
            "context_lengths": list(self.context_lengths),
            "allocations": [a.as_dict() for a in self.allocations],
            "rows": [r.as_dict() for r in self.rows],
            "recommended_without_fp16_embeddings": {
                str(ctx): rec for ctx, rec in self.recommended_without_fp16_embeddings
            },
            "recommended_with_fp16_embeddings": {
                str(ctx): rec for ctx, rec in self.recommended_with_fp16_embeddings
            },
            "pareto_recommendations": {
                str(ctx): msg for ctx, msg in self.pareto_recommendations
            },
            "notes": list(self.notes),
        }


def plan_mixed_precision_residency_row(
    config: MixedPrecisionResidencyConfig,
    allocation: HeteroAllocationPlan,
    seq_len: int,
) -> MixedPrecisionResidencyRow:
    """Compute exact mixed-precision residency for ``(config, allocation, seq_len)``."""
    if type(config) is not MixedPrecisionResidencyConfig or not isinstance(
        config, MixedPrecisionResidencyConfig
    ):
        raise TypeError(
            f"config must be MixedPrecisionResidencyConfig, got {type(config).__name__}"
        )
    if type(allocation) is not HeteroAllocationPlan or not isinstance(
        allocation, HeteroAllocationPlan
    ):
        raise TypeError(
            f"allocation must be HeteroAllocationPlan, got {type(allocation).__name__}"
        )
    if allocation.num_layers != config.num_layers:
        raise ValueError(
            f"allocation.num_layers ({allocation.num_layers}) != "
            f"config.num_layers ({config.num_layers})"
        )
    if allocation.head_dim != config.head_dim:
        raise ValueError(
            f"allocation.head_dim ({allocation.head_dim}) != "
            f"config.head_dim ({config.head_dim})"
        )
    seq = _require_positive_int(seq_len, "seq_len")
    if seq > MAX_CONTEXT_LENGTH:
        raise ValueError(
            f"seq_len ({seq}) exceeds uint64 ceiling ({MAX_CONTEXT_LENGTH})"
        )

    layer_bytes = allocation.layer_bytes_per_kv
    cold_bpt = allocation.total_bytes_per_kv_across_layers * config.num_kv_heads
    cold_kv_bytes = cold_bpt * seq
    try:
        cold_kv_bytes_f = float(cold_kv_bytes)
        cold_kv_mib = cold_kv_bytes / float(BYTES_PER_MIB)
        cold_kv_gib = cold_kv_bytes / float(BYTES_PER_GIB)
    except OverflowError as exc:
        raise ValueError(
            f"Cold KV arithmetic overflowed binary64 for seq_len={seq}"
        ) from exc

    hot_kv_bytes = config.hot_kv_bytes
    hot_kv_mib = config.hot_kv_mib
    tot_no_emb = (
        config.w4_weights_mib + config.runtime_overhead_mib + hot_kv_mib + cold_kv_mib
    )
    tot_with_emb = tot_no_emb + config.untied_fp16_embeddings_mib

    w4_bytes = config.w4_weights_mib * float(BYTES_PER_MIB)
    emb_bytes = config.untied_fp16_embeddings_mib * float(BYTES_PER_MIB)
    stream_no_emb = w4_bytes + float(hot_kv_bytes) + cold_kv_bytes_f
    stream_with_emb = stream_no_emb + emb_bytes
    if (
        not math.isfinite(cold_kv_bytes_f)
        or cold_kv_bytes_f <= 0.0
        or not math.isfinite(stream_no_emb)
        or stream_no_emb <= 0.0
        or not math.isfinite(stream_with_emb)
        or stream_with_emb <= 0.0
    ):
        raise ValueError("Bandwidth stream size overflowed or became invalid")

    peak_bps = config.dram_bw_gb_s * 1e9
    cold_bw = peak_bps / cold_kv_bytes_f
    tot_bw_no_emb = peak_bps / stream_no_emb
    tot_bw_with_emb = peak_bps / stream_with_emb
    if (
        not math.isfinite(cold_bw)
        or cold_bw < sys.float_info.min
        or not math.isfinite(tot_bw_no_emb)
        or tot_bw_no_emb < sys.float_info.min
        or not math.isfinite(tot_bw_with_emb)
        or tot_bw_with_emb < sys.float_info.min
    ):
        raise ValueError("Bandwidth ceiling overflowed or underflowed")

    row = MixedPrecisionResidencyRow(
        schedule_name=allocation.schedule_name,
        seq_len=seq,
        num_layers=config.num_layers,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        layer_bytes_per_kv=layer_bytes,
        avg_bytes_per_kv=allocation.avg_bytes_per_kv,
        cold_bytes_per_token=cold_bpt,
        cold_kv_bytes=cold_kv_bytes,
        cold_kv_mib=cold_kv_mib,
        cold_kv_gib=cold_kv_gib,
        hot_window_tokens=config.hot_window_tokens,
        hot_kv_bytes=hot_kv_bytes,
        hot_kv_mib=hot_kv_mib,
        w4_weights_mib=config.w4_weights_mib,
        untied_fp16_embeddings_mib=config.untied_fp16_embeddings_mib,
        runtime_overhead_mib=config.runtime_overhead_mib,
        total_mib_without_fp16_embeddings=tot_no_emb,
        total_mib_with_fp16_embeddings=tot_with_emb,
        vram_mib=config.vram_mib,
        headroom_mib_without_fp16_embeddings=config.vram_mib - tot_no_emb,
        headroom_mib_with_fp16_embeddings=config.vram_mib - tot_with_emb,
        fits_target_without_fp16_embeddings=tot_no_emb <= config.vram_mib,
        fits_target_with_fp16_embeddings=tot_with_emb <= config.vram_mib,
        fits_t4_without_fp16_embeddings=tot_no_emb <= TESLA_T4_USABLE_VRAM_MIB,
        fits_t4_with_fp16_embeddings=tot_with_emb <= TESLA_T4_USABLE_VRAM_MIB,
        fits_reported_t4_without_fp16_embeddings=tot_no_emb
        <= TESLA_T4_REPORTED_VRAM_MIB,
        fits_reported_t4_with_fp16_embeddings=tot_with_emb
        <= TESLA_T4_REPORTED_VRAM_MIB,
        compression_vs_fp16_x=float(config.head_dim * 4) / allocation.avg_bytes_per_kv,
        cold_kv_bw_ceiling_tok_s=cold_bw,
        total_bw_ceiling_without_fp16_embeddings_tok_s=tot_bw_no_emb,
        total_bw_ceiling_with_fp16_embeddings_tok_s=tot_bw_with_emb,
        embeddings_disclosure=config.embeddings_disclosure,
    )
    _check_finite_recursive(
        row.as_dict(), f"MixedPrecisionResidencyRow({allocation.schedule_name},{seq})"
    )
    return row


def default_analytical_sigma_perp_profile(num_layers: int) -> tuple[float, ...]:
    """Generate a deterministic analytical per-layer ``sigma_perp`` sensitivity profile.

    Models elevated early-layer and late-layer sensitivity (e.g., attention
    sinks in layers 0..1 and output-adjacent layers) for analytical capacity
    planning when model-measured per-layer ``sigma_perp`` scores are not given.
    """
    n = _require_positive_int(num_layers, "num_layers")
    if n == 1:
        return (1.2,)
    profile: list[float] = []
    denom = float(n - 1)
    for idx in range(n):
        t = float(idx) / denom
        # Smooth U-shaped profile: highest at layer 0..1 and final layers,
        # lower across middle layers, strictly positive and deterministic.
        early_bump = 0.85 * math.exp(-float(idx) / 2.5)
        late_bump = 0.35 * (t * t)
        profile.append(round(0.75 + early_bump + late_bump, 6))
    return tuple(profile)


def _select_recommended_schedule(
    ctx_rows: Sequence[MixedPrecisionResidencyRow],
    *,
    require_fp16_embeddings: bool,
) -> str | None:
    """Deterministically select the highest-fidelity fitting schedule from ``ctx_rows``."""
    candidates = [
        r
        for r in ctx_rows
        if (
            r.fits_target_with_fp16_embeddings
            if require_fp16_embeddings
            else r.fits_target_without_fp16_embeddings
        )
    ]
    if not candidates:
        return None
    best = max(
        candidates,
        key=lambda r: (
            Fraction(sum(r.layer_bytes_per_kv), r.num_layers),
            sum(
                1
                for b in r.layer_bytes_per_kv
                if b >= hetero_format_bytes_per_kv(HeteroLayerFormat.K2V2, r.head_dim)
            ),
            r.schedule_name,
        ),
    )
    return best.schedule_name


def _compute_pareto_recommendations(
    config: MixedPrecisionResidencyConfig,
    context_lengths: Sequence[int],
    rows_by_ctx: dict[int, list[MixedPrecisionResidencyRow]],
) -> tuple[tuple[int, str], ...]:
    """Compute exact per-context Pareto guidance consistent with ``recommended_*``."""
    b_k2v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K2V2, config.head_dim)
    emb_mib = config.untied_fp16_embeddings_mib
    k2v2_name = HeteroSchedulePreset.UNIFORM_K2V2.value
    pareto_recs: list[tuple[int, str]] = []

    for ctx in context_lengths:
        ctx_rows = rows_by_ctx[ctx]
        best_no_emb = _select_recommended_schedule(
            ctx_rows, require_fp16_embeddings=False
        )
        best_with_emb = _select_recommended_schedule(
            ctx_rows, require_fp16_embeddings=True
        )
        row_by_name = {r.schedule_name: r for r in ctx_rows}

        # Always compute actual uniform_k2v2 residency from config so custom
        # schedules that omit uniform_k2v2 never falsely claim it OOMs.
        k2v2_cold_bytes = config.num_layers * b_k2v2 * config.num_kv_heads * ctx
        try:
            k2v2_cold_mib = k2v2_cold_bytes / float(BYTES_PER_MIB)
        except OverflowError as exc:
            raise ValueError(
                f"uniform_k2v2 cold KV arithmetic overflowed binary64 for seq_len={ctx}"
            ) from exc
        k2v2_tot_no_emb = (
            config.w4_weights_mib
            + config.runtime_overhead_mib
            + config.hot_kv_mib
            + k2v2_cold_mib
        )
        k2v2_tot_with_emb = k2v2_tot_no_emb + emb_mib
        k2v2_fits_with_emb = k2v2_tot_with_emb <= config.vram_mib
        k2v2_fits_no_emb = k2v2_tot_no_emb <= config.vram_mib
        k2v2_evaluated = k2v2_name in row_by_name

        # Build the exact evaluated recommendation clause so pareto_recommendations
        # ALWAYS agrees verbatim with recommended_with_fp16_embeddings and
        # recommended_without_fp16_embeddings across every schedule subset.
        if best_with_emb is not None and best_no_emb is not None:
            if best_with_emb == best_no_emb:
                rec_clause = (
                    f"recommend {best_with_emb} (highest-fidelity evaluated fitting "
                    f"schedule with and without {emb_mib:.1f} MiB untied FP16 embeddings)"
                )
            else:
                rec_clause = (
                    f"recommend {best_with_emb} with {emb_mib:.1f} MiB untied FP16 "
                    f"embeddings resident, or {best_no_emb} when untied FP16 "
                    "embeddings are offloaded/quantized"
                )
        elif best_no_emb is not None:
            rec_clause = (
                f"no evaluated schedule fits with {emb_mib:.1f} MiB untied FP16 "
                f"embeddings resident; recommend {best_no_emb} when untied FP16 "
                "embeddings are offloaded/quantized"
            )
        else:
            rec_clause = (
                "no evaluated schedule fits target VRAM even without FP16 embeddings"
            )

        rec_sentence = rec_clause[0].upper() + rec_clause[1:]

        if k2v2_fits_with_emb:
            if (
                k2v2_evaluated
                and best_with_emb == k2v2_name
                and best_no_emb == k2v2_name
            ):
                msg = (
                    f"Recommend {k2v2_name} ({b_k2v2} B/kv): highest-fidelity "
                    f"evaluated schedule fitting target VRAM with and without "
                    f"{emb_mib:.1f} MiB untied FP16 embeddings resident."
                )
            elif k2v2_evaluated:
                msg = (
                    f"{rec_sentence}; {k2v2_name} ({b_k2v2} B/kv) also fits target "
                    f"VRAM with and without {emb_mib:.1f} MiB untied FP16 embeddings "
                    "as a lower-footprint 2-bit-key Pareto alternative."
                )
            elif best_with_emb is None:
                msg = (
                    f"{rec_sentence}; note that {k2v2_name} ({b_k2v2} B/kv, not in "
                    f"evaluated schedules) fits target VRAM with {emb_mib:.1f} MiB "
                    "untied FP16 embeddings resident."
                )
            elif Fraction(
                sum(row_by_name[best_with_emb].layer_bytes_per_kv),
                config.num_layers,
            ) > Fraction(b_k2v2):
                msg = (
                    f"{rec_sentence}; note that {k2v2_name} ({b_k2v2} B/kv, not in "
                    f"evaluated schedules) also fits target VRAM with {emb_mib:.1f} "
                    "MiB untied FP16 embeddings resident as a lower-footprint "
                    "2-bit-key Pareto alternative."
                )
            else:
                msg = (
                    f"{rec_sentence}; note that {k2v2_name} ({b_k2v2} B/kv, not in "
                    f"evaluated schedules) fits target VRAM with {emb_mib:.1f} MiB "
                    "untied FP16 embeddings resident and avoids 1-bit key noise."
                )
        elif k2v2_fits_no_emb:
            k2v2_tag = (
                f"{k2v2_name} ({b_k2v2} B/kv)"
                if k2v2_evaluated
                else f"{k2v2_name} ({b_k2v2} B/kv, not in evaluated schedules)"
            )
            msg = (
                f"{rec_sentence}; {k2v2_tag} fits target VRAM only when "
                f"{emb_mib:.1f} MiB untied FP16 embeddings are offloaded/quantized."
            )
        else:
            msg = f"{k2v2_name} ({b_k2v2} B/kv) OOMs; {rec_clause}."

        pareto_recs.append((ctx, msg))

    return tuple(pareto_recs)


def build_mixed_precision_residency_plan(
    sigma_perp_by_layer: Sequence[float] | None = None,
    *,
    config: MixedPrecisionResidencyConfig = LLAMA3_8B_T4_MIXED_PRECISION_CONFIG,
    context_lengths: Sequence[int] = DEFAULT_MIXED_PRECISION_CONTEXTS,
    schedules: Sequence[HeteroSchedulePreset | str] = DEFAULT_PLANNER_SCHEDULES,
) -> MixedPrecisionResidencyPlan:
    """Build a 512K/768K/1M mixed-precision residency plan with explicit FP16 embedding bounds."""
    if type(config) is not MixedPrecisionResidencyConfig or not isinstance(
        config, MixedPrecisionResidencyConfig
    ):
        raise TypeError(
            f"config must be MixedPrecisionResidencyConfig, got {type(config).__name__}"
        )
    if (
        isinstance(context_lengths, (str, bytes, bytearray))
        or not isinstance(context_lengths, Sequence)
        or len(context_lengths) == 0
    ):
        raise ValueError(
            "context_lengths must be a non-empty sequence of positive ints"
        )
    checked_contexts = tuple(
        _require_positive_int(c, f"context_lengths[{i}]")
        for i, c in enumerate(context_lengths)
    )
    for i, c in enumerate(checked_contexts):
        if c > MAX_CONTEXT_LENGTH:
            raise ValueError(
                f"context_lengths[{i}] ({c}) exceeds uint64 ceiling ({MAX_CONTEXT_LENGTH})"
            )
    if len(set(checked_contexts)) != len(checked_contexts):
        raise ValueError("context_lengths must not contain duplicate values")

    if (
        isinstance(schedules, (str, bytes, bytearray))
        or not isinstance(schedules, Sequence)
        or len(schedules) == 0
    ):
        raise ValueError("schedules must be a non-empty sequence of schedule presets")
    resolved_presets: list[HeteroSchedulePreset] = []
    seen_presets: set[HeteroSchedulePreset] = set()
    for raw_sched in schedules:
        preset = _resolve_schedule_preset(raw_sched)
        if preset in seen_presets:
            raise ValueError(f"Duplicate schedule in schedules: {preset.value}")
        seen_presets.add(preset)
        resolved_presets.append(preset)

    used_default_profile = sigma_perp_by_layer is None
    scores = (
        default_analytical_sigma_perp_profile(config.num_layers)
        if sigma_perp_by_layer is None
        else _validate_sigma_perp_scores(
            sigma_perp_by_layer, num_layers=config.num_layers
        )
    )

    allocations = tuple(
        allocate_hetero_layers(
            scores,
            num_layers=config.num_layers,
            schedule=preset,
            head_dim=config.head_dim,
        )
        for preset in resolved_presets
    )

    rows: list[MixedPrecisionResidencyRow] = []
    rows_by_ctx: dict[int, list[MixedPrecisionResidencyRow]] = {
        ctx: [] for ctx in checked_contexts
    }
    for alloc in allocations:
        for ctx in checked_contexts:
            row = plan_mixed_precision_residency_row(config, alloc, ctx)
            rows.append(row)
            rows_by_ctx[ctx].append(row)

    b_k3v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K3V2, config.head_dim)
    b_k2v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K2V2, config.head_dim)
    b_k1v2 = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V2_CN, config.head_dim)
    b_k1v1 = hetero_format_bytes_per_kv(HeteroLayerFormat.K1V1_CN, config.head_dim)
    hetero_low_bpkv = (b_k3v2 + 3 * b_k1v1) // 4
    hetero_high_bpkv = (b_k3v2 + 2 * b_k2v2 + b_k1v1) // 4

    rec_no_emb: list[tuple[int, str | None]] = []
    rec_with_emb: list[tuple[int, str | None]] = []

    for ctx in checked_contexts:
        ctx_rows = rows_by_ctx[ctx]
        best_no_emb = _select_recommended_schedule(
            ctx_rows, require_fp16_embeddings=False
        )
        best_with_emb = _select_recommended_schedule(
            ctx_rows, require_fp16_embeddings=True
        )
        rec_no_emb.append((ctx, best_no_emb))
        rec_with_emb.append((ctx, best_with_emb))

    pareto_recs = _compute_pareto_recommendations(config, checked_contexts, rows_by_ctx)

    notes_list: list[str] = [
        config.embeddings_disclosure,
        (
            f"Pareto guidance: prefer uniform_k2v2 ({b_k2v2} B/kv at "
            f"D={config.head_dim}) whenever >= {b_k2v2} B/kv fits based on "
            "E52 4K PPL and 512K latency measurements; use sigma_perp-guided "
            f"heterogeneous {hetero_low_bpkv}-{hetero_high_bpkv} B/kv (or "
            f"uniform_k1v2_cn {b_k1v2} B/kv) when uniform_k2v2 OOMs."
        ),
        (
            f"Tesla T4 residency flags judge against usable "
            f"{TESLA_T4_USABLE_VRAM_MIB:.1f} MiB VRAM (fits_t4_*) and reported "
            f"{TESLA_T4_REPORTED_VRAM_MIB:.1f} MiB VRAM (fits_reported_t4_*)."
        ),
    ]
    if used_default_profile:
        notes_list.append(
            "Using deterministic analytical default sigma_perp layer profile; "
            "pass model-measured per-layer sigma_perp scores for model-specific "
            "layer ordering."
        )

    report = MixedPrecisionResidencyPlan(
        schema_version=MIXED_PRECISION_RESIDENCY_SCHEMA_VERSION,
        provenance=MIXED_PRECISION_RESIDENCY_PROVENANCE,
        config=config,
        context_lengths=checked_contexts,
        allocations=allocations,
        rows=tuple(rows),
        recommended_without_fp16_embeddings=tuple(rec_no_emb),
        recommended_with_fp16_embeddings=tuple(rec_with_emb),
        pareto_recommendations=pareto_recs,
        notes=tuple(notes_list),
    )
    _check_finite_recursive(report.as_dict(), "MixedPrecisionResidencyPlan")
    return report


# ---------------------------------------------------------------------------
# 4. Self-Test Suite & Fail-Closed CLI
# ---------------------------------------------------------------------------
def run_hetero_selftest(*, seed: int = DEFAULT_SIGN_SEED) -> dict[str, Any]:
    """Run fail-closed self-tests for K1V2-s_cn, hetero allocator, and T4 planner."""
    checked_seed = _require_uint64(seed, "seed")
    tf = SignFWHT128(seed=checked_seed)

    # 1. Exact 52-byte K1V2-s_cn bitplane pack/unpack round-trip
    k_codes = tuple((i * 5 + 1) & 1 for i in range(HEAD_DIM_128))
    v_codes = tuple((i * 11 + 3) & 3 for i in range(HEAD_DIM_128))
    k_scale = 0.375
    v_scale = 1.625
    payload = pack_k1v2_cn_bytes(k_codes, v_codes, k_scale, v_scale)
    if len(payload) != K1V2_CN_BYTES_PER_KV_128:
        raise RuntimeError(f"Expected 52 B K1V2-s_cn payload, got {len(payload)}")
    unpacked = unpack_k1v2_cn_bytes(payload)
    if (
        unpacked.k_codes != k_codes
        or unpacked.v_codes != v_codes
        or unpacked.k_scale != k_scale
        or unpacked.v_scale != v_scale
    ):
        raise RuntimeError("K1V2-s_cn pack->unpack round-trip mismatch")

    # 2. End-to-end K1V2-s_cn & K1V1-s_cn encode/decode with SignFWHT128
    k_vec = tuple(math.sin((i + 1) * 1.37) for i in range(HEAD_DIM_128))
    v_vec = tuple(math.cos((i + 2) * 0.89) for i in range(HEAD_DIM_128))
    enc_52 = encode_k1v2_cn_pair(k_vec, v_vec, gamma=0.85, transform=tf)
    enc_36 = encode_k1v1_cn_pair(k_vec, v_vec, gamma=0.85, transform=tf)
    if (
        len(enc_52) != K1V2_CN_BYTES_PER_KV_128
        or len(enc_36) != K1V1_CN_BYTES_PER_KV_128
    ):
        raise RuntimeError("Encoded K1V2-s_cn / K1V1-s_cn payload length mismatch")
    decode_k1v2_cn_pair(enc_52, transform=tf)
    decode_k1v1_cn_pair(enc_36, transform=tf)

    # 3. Residency checks at 768K (48 B/kv = 9.000 GiB, 52 B/kv = 9.750 GiB)
    plan = build_mixed_precision_residency_plan()
    by_key = {(r.schedule_name, r.seq_len): r for r in plan.rows}
    r_48_768k = by_key[(HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1.value, 786_432)]
    r_52_768k = by_key[(HeteroSchedulePreset.UNIFORM_K1V2_CN.value, 786_432)]
    if not math.isclose(r_48_768k.cold_kv_gib, 9.0, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            f"Expected 9.000 GiB at 48 B/kv 768K, got {r_48_768k.cold_kv_gib}"
        )
    if not math.isclose(r_52_768k.cold_kv_gib, 9.75, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            f"Expected 9.750 GiB at 52 B/kv 768K, got {r_52_768k.cold_kv_gib}"
        )

    result: dict[str, Any] = {
        "schema_version": "boylenet.turing.sm75_hetero_selftest.v1",
        "provenance": MIXED_PRECISION_RESIDENCY_PROVENANCE,
        "seed": checked_seed,
        "k1v2_cn_bytes_per_kv": K1V2_CN_BYTES_PER_KV_128,
        "k1v1_cn_bytes_per_kv": K1V1_CN_BYTES_PER_KV_128,
        "untied_fp16_embeddings_mib": LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB,
        "cold_kv_gib_48b_768k": r_48_768k.cold_kv_gib,
        "cold_kv_gib_52b_768k": r_52_768k.cold_kv_gib,
        "fits_t4_48b_768k_without_fp16_embeddings": r_48_768k.fits_t4_without_fp16_embeddings,
        "fits_t4_48b_768k_with_fp16_embeddings": r_48_768k.fits_t4_with_fp16_embeddings,
        "all_passed": True,
    }
    _check_finite_recursive(result, "hetero_selftest")
    return result


def _format_residency_markdown(plan: MixedPrecisionResidencyPlan) -> str:
    cfg = plan.config
    lines: list[str] = [
        f"# Turing (`sm_75`) Mixed-Precision Tesla T4 Residency Plan — {cfg.model_name}",
        "",
        (
            f"- **Geometry:** `{cfg.num_layers}L`, `{cfg.num_kv_heads}` KV heads, "
            f"`D={cfg.head_dim}`, hot FP16 window `{cfg.hot_window_tokens}` tok "
            f"(`{cfg.hot_kv_mib:.1f} MiB`)"
        ),
        (
            f"- **Static Budgets:** W4 decoder `{cfg.w4_weights_mib:.1f} MiB` + "
            f"runtime `{cfg.runtime_overhead_mib:.1f} MiB` + hot FP16 `{cfg.hot_kv_mib:.1f} MiB` "
            f"= `{cfg.static_mib_without_fp16_embeddings:.1f} MiB` (without FP16 embeddings); "
            f"+ untied FP16 `embed_tokens + lm_head` `{cfg.untied_fp16_embeddings_mib:.1f} MiB` "
            f"= `{cfg.static_mib_with_fp16_embeddings:.1f} MiB` (with FP16 embeddings)"
        ),
        f"- **Embeddings Disclosure:** {cfg.embeddings_disclosure}",
        "",
        "| Schedule | Avg B/kv | Seq Len | Cold KV (GiB) | Total No-Emb (MiB) | Total +FP16-Emb (MiB) | Fits T4 No-Emb | Fits T4 +FP16-Emb |",
        "|---|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for r in plan.rows:
        lines.append(
            f"| `{r.schedule_name}` | `{r.avg_bytes_per_kv:.1f}` | `{r.seq_len}` | "
            f"`{r.cold_kv_gib:.3f}` | `{r.total_mib_without_fp16_embeddings:.1f}` | "
            f"`{r.total_mib_with_fp16_embeddings:.1f}` | "
            f"`{r.fits_t4_without_fp16_embeddings}` | `{r.fits_t4_with_fp16_embeddings}` |"
        )
    lines.append("")
    lines.append("## Pareto Guidance")
    for ctx, guidance in plan.pareto_recommendations:
        lines.append(f"- **`L={ctx}`:** {guidance}")
    return "\n".join(lines) + "\n"


def _parse_float_csv(raw: str, flag_name: str) -> tuple[float, ...]:
    if not raw or not raw.strip():
        raise ValueError(f"{flag_name} must be a non-empty comma-separated list")
    parts = [p.strip() for p in raw.split(",")]
    values: list[float] = []
    for idx, part in enumerate(parts):
        if not part:
            raise ValueError(f"Empty element at position {idx} in {flag_name}")
        try:
            val = float(part)
        except ValueError as exc:
            raise ValueError(f"Invalid float {part!r} in {flag_name}") from exc
        values.append(_require_normal_positive_float(val, f"{flag_name}[{idx}]"))
    return tuple(values)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Turing (sm_75) Zero-Calibration sigma_perp Heterogeneous KV Allocator, "
            "K1V2-s_cn (52 B/kv) Codec, and 512K/768K/1M Tesla T4 Residency Planner"
        )
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Emit the 512K/768K/1M mixed-precision Tesla T4 residency plan",
    )
    parser.add_argument(
        "--allocate",
        action="store_true",
        help="Emit a per-layer heterogeneous KV format allocation plan",
    )
    parser.add_argument(
        "--codec-selftest",
        action="store_true",
        help="Run K1V2-s_cn, hetero allocator, and residency planner self-tests",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict RFC 8259 JSON instead of Markdown summary output",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default=None,
        help="Explicit schedule preset for --allocate (e.g. top25_k3v2_bot75_k1v1)",
    )
    parser.add_argument(
        "--target-bytes-per-kv",
        type=float,
        default=None,
        help="Target average bytes/kv budget for --allocate",
    )
    parser.add_argument(
        "--sigma-perp",
        type=str,
        default=None,
        help="Comma-separated per-layer positive finite sigma_perp scores",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=LLAMA3_8B_T4_MIXED_PRECISION_CONFIG.model_name,
        help="Model label (default: Llama-3-8B)",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=LLAMA3_8B_NUM_LAYERS,
        help="Number of transformer layers (default: 32)",
    )
    parser.add_argument(
        "--num-kv-heads",
        type=int,
        default=LLAMA3_8B_NUM_KV_HEADS,
        help="Number of GQA KV heads per layer (default: 8)",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=LLAMA3_8B_HEAD_DIM,
        help="Attention head dimension divisible by 32 (default: 128)",
    )
    parser.add_argument(
        "--w4-weights-mib",
        type=float,
        default=LLAMA3_8B_W4_DECODER_WEIGHTS_MIB,
        help="W4 decoder weight budget in MiB excluding FP16 embeddings (default: 3536.0)",
    )
    parser.add_argument(
        "--fp16-embeddings-mib",
        type=float,
        default=LLAMA3_8B_UNTIED_FP16_EMBEDDINGS_MIB,
        help=(
            "Untied FP16 embed_tokens + lm_head footprint in MiB "
            "(default: 2004.0 for Llama-3-8B)"
        ),
    )
    parser.add_argument(
        "--hot-window-tokens",
        type=int,
        default=DEFAULT_HOT_WINDOW_TOKENS,
        help="Hot FP16 sliding/sink window tokens (default: 1024)",
    )
    parser.add_argument(
        "--runtime-overhead-mib",
        type=float,
        default=DEFAULT_RUNTIME_OVERHEAD_MIB,
        help="Static CUDA/activation runtime overhead in MiB (default: 512.0)",
    )
    parser.add_argument(
        "--vram-mib",
        type=float,
        default=TESLA_T4_USABLE_VRAM_MIB,
        help="Target GPU VRAM in MiB (default: 15095.1 usable Tesla T4 VRAM)",
    )
    parser.add_argument(
        "--dram-bw-gb-s",
        type=float,
        default=TESLA_T4_PEAK_DRAM_BW_GB_S,
        help="Peak GPU DRAM bandwidth in GB/s (default: 320.0 on Tesla T4)",
    )
    parser.add_argument(
        "--measured-copy-bw-gb-s",
        type=float,
        default=None,
        help="Measured GPU copy bandwidth in GB/s (default: 241.54 on Tesla T4)",
    )
    parser.add_argument(
        "--context-lengths",
        type=str,
        default=",".join(str(c) for c in DEFAULT_MIXED_PRECISION_CONTEXTS),
        help="Comma-separated context lengths (default: 524288,786432,1048576)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SIGN_SEED,
        help="uint64 seed for --codec-selftest (default: 42)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Fail-closed CLI entry point."""
    parser = _build_arg_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if not (args.plan or args.allocate or args.codec_selftest):
        _emit_cli_error(
            "Specify at least one action: --plan, --allocate, or --codec-selftest"
        )
        return 2

    try:
        dram_bw = _require_normal_positive_float(args.dram_bw_gb_s, "--dram-bw-gb-s")
        if args.measured_copy_bw_gb_s is None:
            copy_bw = (
                TESLA_T4_MEASURED_COPY_BW_GB_S
                if dram_bw >= TESLA_T4_MEASURED_COPY_BW_GB_S
                else dram_bw * TESLA_T4_COPY_TO_PEAK_BW_RATIO
            )
        else:
            copy_bw = _require_normal_positive_float(
                args.measured_copy_bw_gb_s, "--measured-copy-bw-gb-s"
            )

        cfg = MixedPrecisionResidencyConfig(
            model_name=args.model_name,
            num_layers=args.num_layers,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            w4_weights_mib=args.w4_weights_mib,
            untied_fp16_embeddings_mib=args.fp16_embeddings_mib,
            hot_window_tokens=args.hot_window_tokens,
            runtime_overhead_mib=args.runtime_overhead_mib,
            vram_mib=args.vram_mib,
            dram_bw_gb_s=dram_bw,
            measured_copy_bw_gb_s=copy_bw,
        )

        scores: tuple[float, ...] | None = None
        if args.sigma_perp is not None:
            scores = _parse_float_csv(args.sigma_perp, "--sigma-perp")

        out_payload: dict[str, Any] = {}
        md_sections: list[str] = []

        if args.codec_selftest:
            st = run_hetero_selftest(seed=args.seed)
            out_payload["codec_selftest"] = st
            md_sections.append(
                "SM75-HETERO-CODEC-SELFTEST-PASS: "
                f"k1v2_cn={st['k1v2_cn_bytes_per_kv']}B "
                f"k1v1_cn={st['k1v1_cn_bytes_per_kv']}B "
                f"fp16_emb={st['untied_fp16_embeddings_mib']:.1f}MiB\n"
            )

        if args.allocate:
            alloc_scores = (
                default_analytical_sigma_perp_profile(cfg.num_layers)
                if scores is None
                else scores
            )
            sched = args.schedule
            target = args.target_bytes_per_kv
            if sched is None and target is None:
                sched = HeteroSchedulePreset.TOP25_K3V2_BOT75_K1V1.value
            alloc = allocate_hetero_layers(
                alloc_scores,
                num_layers=cfg.num_layers,
                target_bytes_per_kv=target,
                schedule=sched,
                head_dim=cfg.head_dim,
            )
            out_payload["allocation"] = alloc.as_dict()
            md_sections.append(
                f"## Allocation `{alloc.schedule_name}` "
                f"(`avg={alloc.avg_bytes_per_kv:.2f} B/kv`, "
                f"counts={alloc.format_counts})\n"
                f"{alloc.pareto_guidance}\n"
            )

        if args.plan:
            contexts = _parse_context_lengths_csv(args.context_lengths)
            plan = build_mixed_precision_residency_plan(
                scores,
                config=cfg,
                context_lengths=contexts,
            )
            out_payload["plan"] = plan.as_dict()
            md_sections.append(_format_residency_markdown(plan))

        if args.json:
            body: Any = (
                next(iter(out_payload.values()))
                if len(out_payload) == 1
                else out_payload
            )
            _check_finite_recursive(body, "cli_output")
            text = json.dumps(body, indent=2, allow_nan=False) + "\n"
        else:
            text = "\n".join(md_sections)
    except (TypeError, ValueError, RuntimeError) as exc:
        _emit_cli_error(str(exc))
        return 2

    return _safe_write_stdout(text)


if __name__ == "__main__":
    raise SystemExit(main())
