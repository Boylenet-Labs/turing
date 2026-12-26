#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turing (sm_75) Unbiased Inner-Product KV-Cache Codec & 32K-1M Regime Planner.

Pure Python standard-library (3.10+), strictly typed, zero-assert, zero-GPU
analytical codec and capacity planner for Turing (Compute Capability 7.5)
long-context GQA inference:

1. Exact normalized 128-point ``SignFWHT128`` transform and inverse
   ``Q = D_s H_128 D_s`` using a deterministic SplitMix64 Rademacher sign
   vector ``s in {-1, +1}^128``. Because ``D_s`` and ``H_128`` are symmetric
   orthogonal involutions, ``Q`` is symmetric, orthogonal (``Q^T Q = I``),
   involutive (``Q^2 = I``, ``Q^{-1} = Q``), preserves Euclidean norms and
   inner products to floating-point precision, and disperses channel outliers
   (kurtosis collapse from ``128.0`` to ``1.0`` on a single-coordinate spike).
2. Exact symmetric odd-grid quantizers for 1-bit ``{-1, +1}``, 2-bit
   ``{-3, -1, +1, +3}``, 3-bit ``{-7, -5, -3, -1, +1, +3, +5, +7}``, 4-bit
   ``{-15, ..., +15}``, and 6-bit ``{-63, ..., +63}`` paired with exact
   L2-MMSE (``s_l2 = <x, u> / ||u||_2^2``) vs Unbiased Inner-Product
   (``s_ip = ||x||_2^2 / <x, u>``) scale solvers. Proves the identity
   ``<s_ip * u, x> == ||x||_2^2`` to floating-point precision whenever
   ``<x, u> > 0``, eliminating the ``cos^2(theta)`` needle-logit shrinkage of
   L2-MMSE scaling, and fails closed with ``ValueError`` on degenerate zero,
   non-positive inner-product, or non-finite inputs.
3. Bit-exact Turing ``sm_75`` self-consistent reference ``uint32`` word and
   byte pack/unpack layouts for all six zero-shuffle bitplane formats at
   ``D=128``:
   - ``K4V6``: 168 B/kv (42 ``uint32``: 16 K4 + 16 V6_hi4 + 8 V6_lo2 + 2 FP32 scales)
   - ``K4V4``: 132 B/kv (33 ``uint32``: 16 K4 + 16 V4 + 1 ``half2`` FP16 scales)
   - ``K2V3``: 84 B/kv  (21 ``uint32``: 8 K2 + 8 V3_hi2 + 4 V3_lo1 + 1 ``half2`` FP16 scales)
   - ``K3V2``: 84 B/kv  (21 ``uint32``: 8 K3_lo2 + 4 K3_hi1 + 8 V2 + 1 ``half2`` FP16 scales)
   - ``K2V2``: 68 B/kv  (17 ``uint32``: 8 K2 + 8 V2 + 1 ``half2`` FP16 scales)
   - ``K1V1``: 36 B/kv  (9 ``uint32``: 4 K1 + 4 V1 + 1 ``half2`` FP16 scales)
4. Exact GQA KV-cache VRAM and GDDR6 bandwidth-ceiling planner supporting
   Llama-3-8B defaults (32 layers, 8 KV heads, ``D=128``, W4A16 weight budget
   of ``4,608 MiB`` assuming quantized or offloaded ``embed_tokens`` +
   ``lm_head`` vs ``~5,540 MiB`` with FP16 ``embed_tokens`` + ``lm_head``, and
   usable ``15,095.1 MiB`` Tesla T4 VRAM matching ``ARCHITECTURE.md`` &
   ``sm75_32k_dual_regime.py`` alongside ``15,360.0 MiB`` reported capacity)
   plus custom model configurations across ``L in {32K, 64K, 128K, 256K, 512K, 1M}``.

``K3V2`` and ``K2V3`` are byte-identical in size. ``K3V2`` spends the third
bitplane on keys (softmax exponentiates key-logit error) with unbiased-IP key
scales and L2-MMSE value scales; ``K2V3`` keeps more value precision. Neither
dominates end to end; see ``docs/sm75_kv_scale_estimators.md``.

Prior-art note: The rotated unbiased inner-product scaling estimator builds on
EDEN (ICML 2022, arXiv:2108.08842), RaBitQ (SIGMOD 2024, arXiv:2405.12497),
RaBitQCache (ICML 2026, arXiv:2606.31519), and TurboQuant (arXiv:2504.19874);
this module is a pure-stdlib Turing ``sm_75`` bitplane codec and capacity
analyzer.
"""

from __future__ import annotations

import argparse
import errno
import io
import json
import math
import os
import select
import struct
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, TypeGuard, TypeVar

# ---------------------------------------------------------------------------
# Architectural & codec constants
# ---------------------------------------------------------------------------
HEAD_DIM_128: Final[int] = 128
SUPPORTED_QUANT_BITS: Final[tuple[int, ...]] = (1, 2, 3, 4, 6)
DEFAULT_SIGN_SEED: Final[int] = 42

TESLA_T4_REPORTED_VRAM_MIB: Final[float] = 15_360.0
TESLA_T4_USABLE_VRAM_MIB: Final[float] = 15_095.1
TESLA_T4_PEAK_DRAM_BW_GB_S: Final[float] = 320.0
TESLA_T4_MEASURED_COPY_BW_GB_S: Final[float] = 241.54
TESLA_T4_COPY_TO_PEAK_BW_RATIO: Final[float] = (
    TESLA_T4_MEASURED_COPY_BW_GB_S / TESLA_T4_PEAK_DRAM_BW_GB_S
)

LLAMA3_8B_NUM_LAYERS: Final[int] = 32
LLAMA3_8B_NUM_KV_HEADS: Final[int] = 8
LLAMA3_8B_HEAD_DIM: Final[int] = 128
LLAMA3_8B_W4A16_WEIGHT_BUDGET_MIB: Final[float] = 4_608.0
LLAMA3_8B_W4A16_WEIGHT_BUDGET_NOTE: Final[str] = (
    "Default 4,608 MiB Llama-3-8B W4A16 weight budget assumes quantized or "
    "offloaded embed_tokens + lm_head (vs ~5,540 MiB with FP16 embed_tokens + lm_head)."
)
DEFAULT_RUNTIME_OVERHEAD_MIB: Final[float] = 512.0

DEFAULT_CONTEXT_LENGTHS: Final[tuple[int, ...]] = (
    32_768,
    65_536,
    131_072,
    262_144,
    524_288,
    1_048_576,
)

FP16_BYTES_PER_KV_128: Final[int] = 512
BYTES_PER_KIB: Final[int] = 1_024
BYTES_PER_MIB: Final[int] = 1_024 * 1_024
BYTES_PER_GIB: Final[int] = 1_024 * 1_024 * 1_024

FP16_MAX_FINITE: Final[float] = 65_504.0
UINT16_MAX: Final[int] = 0xFFFF
UINT32_MAX: Final[int] = 0xFFFFFFFF
UINT64_MAX: Final[int] = 0xFFFFFFFFFFFFFFFF
MAX_CONTEXT_LENGTH: Final[int] = UINT64_MAX
DEFAULT_NONBLOCK_STDOUT_TIMEOUT_S: Final[float] = 10.0

_SPLITMIX64_GAMMA: Final[int] = 0x9E3779B97F4A7C15
_SPLITMIX64_MUL1: Final[int] = 0xBF58476D1CE4E5B9
_SPLITMIX64_MUL2: Final[int] = 0x94D049BB133111EB
_INV_SQRT_128: Final[float] = 1.0 / math.sqrt(float(HEAD_DIM_128))
_SQRT_HALF_PI: Final[float] = math.sqrt(math.pi / 2.0)
_INV_2POW53: Final[float] = 1.0 / float(1 << 53)


# ---------------------------------------------------------------------------
# Strict fail-closed validation helpers (zero bare assert statements)
# ---------------------------------------------------------------------------
_T = TypeVar("_T")


def _is_exact_int(value: object) -> TypeGuard[int]:
    return type(value) is int


def _is_finite_real(value: object) -> TypeGuard[int | float]:
    if type(value) not in (int, float) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # int too large for binary64
        return False


def _require_exact_instance(value: object, expected: type[_T], name: str) -> _T:
    if type(value) is not expected or not isinstance(value, expected):
        raise ValueError(
            f"{name} must be an exact {expected.__name__}, got {type(value).__name__}"
        )
    return value


def _require_exact_bool(value: object, name: str) -> bool:
    return _require_exact_instance(value, bool, name)


def _require_exact_non_empty_str(value: object, name: str) -> str:
    val = _require_exact_instance(value, str, name)
    if not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val


def _require_exact_tuple(value: object, name: str) -> tuple[object, ...]:
    if type(value) is not tuple or not isinstance(value, tuple):
        raise ValueError(f"{name} must be an exact tuple, got {type(value).__name__}")
    return value


def _require_exact_int(value: object, name: str) -> int:
    if not _is_exact_int(value):
        raise ValueError(
            f"{name} must be an exact integer, got {type(value).__name__}: {value!r}"
        )
    return value


def _require_positive_int(value: object, name: str) -> int:
    val = _require_exact_int(value, name)
    if val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val}")
    return val


def _require_non_negative_int(value: object, name: str) -> int:
    val = _require_exact_int(value, name)
    if val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val}")
    return val


def _require_uint64(value: object, name: str) -> int:
    val = _require_exact_int(value, name)
    if val < 0 or val > UINT64_MAX:
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {val}")
    return val


def _require_finite_float(value: object, name: str) -> float:
    if not _is_finite_real(value):
        raise ValueError(
            f"{name} must be a finite real number, "
            f"got {type(value).__name__}: {value!r}"
        )
    return float(value)


def _require_positive_float(value: object, name: str) -> float:
    val = _require_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val}")
    return val


def _require_non_negative_float(value: object, name: str) -> float:
    val = _require_finite_float(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}")
    return val


def _validate_finite_vector(
    vec: Sequence[float],
    name: str,
    *,
    expected_len: int | None = None,
) -> tuple[float, ...]:
    if isinstance(vec, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a numeric sequence, not {type(vec).__name__}")
    if expected_len is not None and len(vec) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(vec)}")
    if len(vec) == 0:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, elem in enumerate(vec):
        if not _is_finite_real(elem):
            raise ValueError(
                f"{name}[{idx}] must be a finite real number, "
                f"got {type(elem).__name__}: {elem!r}"
            )
        out.append(float(elem))
    return tuple(out)


def _check_finite_recursive(value: Any, path: str = "root") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} at {path}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _check_finite_recursive(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_finite_recursive(item, f"{path}[{idx}]")


def _safe_fsum(values: Iterable[float], label: str) -> float:
    """Accurate finite summation that converts binary64 OverflowError into ValueError."""
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed IEEE-754 binary64") from exc
    if not math.isfinite(total):
        raise ValueError(f"{label} produced non-finite value {total!r}")
    return total


# ---------------------------------------------------------------------------
# Deterministic SplitMix64 PRNG (pure stdlib, version-independent)
# ---------------------------------------------------------------------------
def _splitmix64_next(state: int) -> tuple[int, int]:
    next_state = (state + _SPLITMIX64_GAMMA) & UINT64_MAX
    z = next_state
    z = ((z ^ (z >> 30)) * _SPLITMIX64_MUL1) & UINT64_MAX
    z = ((z ^ (z >> 27)) * _SPLITMIX64_MUL2) & UINT64_MAX
    z = (z ^ (z >> 31)) & UINT64_MAX
    return next_state, z


def rademacher_signs_128(seed: int = DEFAULT_SIGN_SEED) -> tuple[int, ...]:
    """Generate a deterministic 128-element Rademacher vector in ``{-1, +1}``."""
    state = _require_uint64(seed, "seed")
    signs: list[int] = []
    for _ in range(HEAD_DIM_128):
        state, z = _splitmix64_next(state)
        signs.append(1 if ((z >> 63) & 1) == 0 else -1)
    return tuple(signs)


def _deterministic_gaussian_vector(
    dim: int, state: int
) -> tuple[int, tuple[float, ...]]:
    """Generate ``dim`` deterministic standard normal samples via Box-Muller."""
    values: list[float] = []
    while len(values) < dim:
        state, z1 = _splitmix64_next(state)
        state, z2 = _splitmix64_next(state)
        u1 = ((z1 >> 11) + 0.5) * _INV_2POW53
        u2 = ((z2 >> 11) + 0.5) * _INV_2POW53
        radius = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        values.append(radius * math.cos(theta))
        if len(values) < dim:
            values.append(radius * math.sin(theta))
    return state, tuple(values)


# ---------------------------------------------------------------------------
# Enums & codec layout specifications
# ---------------------------------------------------------------------------
class ScaleMode(str, Enum):
    """Quantization dequantization scale solver mode."""

    L2_MMSE = "l2_mmse"
    UNBIASED_IP = "unbiased_ip"


class KvCodecFormat(str, Enum):
    """Turing (sm_75) KV-cache formats (FP16 baseline + bitplane codecs)."""

    FP16 = "fp16"
    K4V6 = "k4v6"
    K4V4 = "k4v4"
    K2V3 = "k2v3"
    K3V2 = "k3v2"
    K2V2 = "k2v2"
    K1V2_CN = "k1v2_cn"
    K1V1 = "k1v1"


QUANTIZED_KV_FORMATS: Final[tuple[KvCodecFormat, ...]] = (
    KvCodecFormat.K4V6,
    KvCodecFormat.K4V4,
    KvCodecFormat.K2V3,
    KvCodecFormat.K3V2,
    KvCodecFormat.K2V2,
    KvCodecFormat.K1V1,
)

ALL_PLANNER_KV_FORMATS: Final[tuple[KvCodecFormat, ...]] = (
    KvCodecFormat.FP16,
    KvCodecFormat.K4V6,
    KvCodecFormat.K4V4,
    KvCodecFormat.K2V3,
    KvCodecFormat.K3V2,
    KvCodecFormat.K2V2,
    KvCodecFormat.K1V1,
)


@dataclass(frozen=True, slots=True)
class KvCodecLayoutSpec:
    """Exact Turing ``sm_75`` per-head-token KV layout specification."""

    fmt: KvCodecFormat
    k_bits: int
    v_bits: int
    head_dim: int
    k_plane_bits: tuple[int, ...]
    v_plane_bits: tuple[int, ...]
    k_words: int
    v_words: int
    scale_words: int
    scale_dtype: str
    total_words: int
    bytes_per_kv: int
    zero_shuffle_bitplanes: bool
    compression_vs_fp16_x: float

    def __post_init__(self) -> None:
        _require_exact_instance(self.fmt, KvCodecFormat, "fmt")
        k_bits = _require_positive_int(self.k_bits, "k_bits")
        v_bits = _require_positive_int(self.v_bits, "v_bits")
        head_dim = _require_positive_int(self.head_dim, "head_dim")
        raw_k_planes = _require_exact_tuple(self.k_plane_bits, "k_plane_bits")
        raw_v_planes = _require_exact_tuple(self.v_plane_bits, "v_plane_bits")
        if len(raw_k_planes) == 0 or len(raw_v_planes) == 0:
            raise ValueError("k_plane_bits and v_plane_bits must be non-empty tuples")
        k_planes = tuple(
            _require_positive_int(b, f"k_plane_bits[{i}]")
            for i, b in enumerate(raw_k_planes)
        )
        v_planes = tuple(
            _require_positive_int(b, f"v_plane_bits[{i}]")
            for i, b in enumerate(raw_v_planes)
        )
        if sum(k_planes) != k_bits or sum(v_planes) != v_bits:
            raise ValueError(
                "k_plane_bits/v_plane_bits sums must match k_bits/v_bits"
            )
        k_words = _require_positive_int(self.k_words, "k_words")
        v_words = _require_positive_int(self.v_words, "v_words")
        scale_words = _require_non_negative_int(self.scale_words, "scale_words")
        _require_exact_non_empty_str(self.scale_dtype, "scale_dtype")
        total_words = _require_positive_int(self.total_words, "total_words")
        bytes_per_kv = _require_positive_int(self.bytes_per_kv, "bytes_per_kv")
        if total_words != k_words + v_words + scale_words:
            raise ValueError(
                f"total_words ({total_words}) != k_words + v_words + scale_words "
                f"({k_words + v_words + scale_words})"
            )
        if bytes_per_kv != total_words * 4:
            raise ValueError(
                f"bytes_per_kv ({bytes_per_kv}) != total_words * 4 ({total_words * 4})"
            )
        zero_shuffle = _require_exact_bool(
            self.zero_shuffle_bitplanes, "zero_shuffle_bitplanes"
        )
        expected_zero_shuffle = all(
            b in (1, 2, 4, 16) for b in (*k_planes, *v_planes)
        )
        if zero_shuffle is not expected_zero_shuffle:
            raise ValueError(
                f"zero_shuffle_bitplanes ({zero_shuffle!r}) does not match "
                f"bitplane widths (expected {expected_zero_shuffle!r})"
            )
        comp = _require_positive_float(
            self.compression_vs_fp16_x, "compression_vs_fp16_x"
        )
        expected_comp = (head_dim * 4) / float(bytes_per_kv)
        if not math.isclose(comp, expected_comp, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"compression_vs_fp16_x ({comp!r}) != expected ({expected_comp!r})"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "fmt": self.fmt.value,
            "k_bits": self.k_bits,
            "v_bits": self.v_bits,
            "head_dim": self.head_dim,
            "k_plane_bits": list(self.k_plane_bits),
            "v_plane_bits": list(self.v_plane_bits),
            "k_words": self.k_words,
            "v_words": self.v_words,
            "scale_words": self.scale_words,
            "scale_dtype": self.scale_dtype,
            "total_words": self.total_words,
            "bytes_per_kv": self.bytes_per_kv,
            "zero_shuffle_bitplanes": self.zero_shuffle_bitplanes,
            "compression_vs_fp16_x": self.compression_vs_fp16_x,
        }


def _build_layout_spec(
    fmt: KvCodecFormat,
    k_bits: int,
    v_bits: int,
    k_plane_bits: tuple[int, ...],
    v_plane_bits: tuple[int, ...],
    scale_words: int,
    scale_dtype: str,
    head_dim: int = HEAD_DIM_128,
) -> KvCodecLayoutSpec:
    k_words = sum((head_dim * b) // 32 for b in k_plane_bits)
    v_words = sum((head_dim * b) // 32 for b in v_plane_bits)
    total_words = k_words + v_words + scale_words
    bytes_per_kv = total_words * 4
    fp16_bytes = head_dim * 4
    return KvCodecLayoutSpec(
        fmt=fmt,
        k_bits=k_bits,
        v_bits=v_bits,
        head_dim=head_dim,
        k_plane_bits=k_plane_bits,
        v_plane_bits=v_plane_bits,
        k_words=k_words,
        v_words=v_words,
        scale_words=scale_words,
        scale_dtype=scale_dtype,
        total_words=total_words,
        bytes_per_kv=bytes_per_kv,
        zero_shuffle_bitplanes=all(
            b in (1, 2, 4, 16) for b in (*k_plane_bits, *v_plane_bits)
        ),
        compression_vs_fp16_x=fp16_bytes / float(bytes_per_kv),
    )


KV_CODEC_LAYOUTS: Final[dict[KvCodecFormat, KvCodecLayoutSpec]] = {
    KvCodecFormat.FP16: _build_layout_spec(
        KvCodecFormat.FP16,
        k_bits=16,
        v_bits=16,
        k_plane_bits=(16,),
        v_plane_bits=(16,),
        scale_words=0,
        scale_dtype="none",
    ),
    KvCodecFormat.K4V6: _build_layout_spec(
        KvCodecFormat.K4V6,
        k_bits=4,
        v_bits=6,
        k_plane_bits=(4,),
        v_plane_bits=(4, 2),
        scale_words=2,
        scale_dtype="fp32_float2",
    ),
    KvCodecFormat.K4V4: _build_layout_spec(
        KvCodecFormat.K4V4,
        k_bits=4,
        v_bits=4,
        k_plane_bits=(4,),
        v_plane_bits=(4,),
        scale_words=1,
        scale_dtype="fp16_half2",
    ),
    KvCodecFormat.K2V3: _build_layout_spec(
        KvCodecFormat.K2V3,
        k_bits=2,
        v_bits=3,
        k_plane_bits=(2,),
        v_plane_bits=(2, 1),
        scale_words=1,
        scale_dtype="fp16_half2",
    ),
    KvCodecFormat.K3V2: _build_layout_spec(
        KvCodecFormat.K3V2,
        k_bits=3,
        v_bits=2,
        k_plane_bits=(2, 1),
        v_plane_bits=(2,),
        scale_words=1,
        scale_dtype="fp16_half2",
    ),
    KvCodecFormat.K2V2: _build_layout_spec(
        KvCodecFormat.K2V2,
        k_bits=2,
        v_bits=2,
        k_plane_bits=(2,),
        v_plane_bits=(2,),
        scale_words=1,
        scale_dtype="fp16_half2",
    ),
    KvCodecFormat.K1V2_CN: _build_layout_spec(
        KvCodecFormat.K1V2_CN,
        k_bits=1,
        v_bits=2,
        k_plane_bits=(1,),
        v_plane_bits=(2,),
        scale_words=1,
        scale_dtype="fp16_half2",
    ),
    KvCodecFormat.K1V1: _build_layout_spec(
        KvCodecFormat.K1V1,
        k_bits=1,
        v_bits=1,
        k_plane_bits=(1,),
        v_plane_bits=(1,),
        scale_words=1,
        scale_dtype="fp16_half2",
    ),
}


def get_codec_layout(fmt: KvCodecFormat) -> KvCodecLayoutSpec:
    """Return the ``D=128`` reference bitplane layout specification for ``fmt``."""
    if not isinstance(fmt, KvCodecFormat):
        raise TypeError(f"Expected KvCodecFormat, got {type(fmt).__name__}: {fmt!r}")
    return KV_CODEC_LAYOUTS[fmt]


def codec_bytes_per_kv_head(fmt: KvCodecFormat, head_dim: int = HEAD_DIM_128) -> int:
    """Compute exact hardware-aligned bytes per (K, V) head-token for ``head_dim``."""
    spec = get_codec_layout(fmt)
    dim = _require_positive_int(head_dim, "head_dim")
    if fmt == KvCodecFormat.FP16:
        return dim * 4
    if dim % 32 != 0:
        raise ValueError(
            f"Quantized uint32 bitplane format {fmt.value!r} requires head_dim "
            f"divisible by 32, got {dim}"
        )
    k_words = sum((dim * b) // 32 for b in spec.k_plane_bits)
    v_words = sum((dim * b) // 32 for b in spec.v_plane_bits)
    return (k_words + v_words + spec.scale_words) * 4


# ---------------------------------------------------------------------------
# 1. Exact Normalized 128-point SignFWHT128 Transform & Inverse
# ---------------------------------------------------------------------------
def fwht128_normalized(vec: Sequence[float]) -> tuple[float, ...]:
    """Compute the exact normalized 128-point Sylvester Walsh-Hadamard transform."""
    buf = list(_validate_finite_vector(vec, "vec", expected_len=HEAD_DIM_128))
    step = 1
    while step < HEAD_DIM_128:
        stride = step * 2
        for base in range(0, HEAD_DIM_128, stride):
            for offset in range(step):
                i = base + offset
                j = i + step
                a = buf[i]
                b = buf[j]
                buf[i] = a + b
                buf[j] = a - b
        step = stride
    out = tuple(val * _INV_SQRT_128 for val in buf)
    for idx, val in enumerate(out):
        if not math.isfinite(val):
            raise ValueError(
                f"FWHT output overflowed to non-finite value at index {idx}"
            )
    return out


def vector_l2_norm(vec: Sequence[float]) -> float:
    """Compute the exact Euclidean norm ``||vec||_2`` (fail closed on non-finite)."""
    vals = _validate_finite_vector(vec, "vec")
    try:
        norm = math.hypot(*vals)
    except OverflowError as exc:
        raise ValueError("Vector L2 norm overflowed to non-finite value") from exc
    if not math.isfinite(norm):
        raise ValueError("Vector L2 norm overflowed to non-finite value")
    return norm


def vector_dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute the inner product ``<a, b>`` using ``math.fsum`` for accuracy."""
    va = _validate_finite_vector(a, "a")
    vb = _validate_finite_vector(b, "b", expected_len=len(va))
    return _safe_fsum((x * y for x, y in zip(va, vb)), "Inner product")


def vector_kurtosis(vec: Sequence[float]) -> float:
    """Compute raw fourth-moment kurtosis ``D * sum(x_i^4) / (sum(x_i^2))^2``.

    For a single-coordinate spike in ``R^128`` this equals ``128.0``; for a
    uniform-magnitude Rademacher vector it equals ``1.0``; for standard normal
    coordinates its expectation is ``3.0``.
    """
    vals = _validate_finite_vector(vec, "vec")
    try:
        sum_sq = _safe_fsum((v * v for v in vals), "Kurtosis sum of squares")
    except ValueError as exc:
        raise ValueError(
            "Cannot compute kurtosis of a zero or overflowing vector"
        ) from exc
    if sum_sq <= 0.0:
        raise ValueError("Cannot compute kurtosis of a zero or overflowing vector")
    sum_fourth = _safe_fsum(
        ((v * v) * (v * v) for v in vals),
        "Fourth-moment kurtosis computation",
    )
    denom = sum_sq * sum_sq
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("Fourth-moment kurtosis computation overflowed or underflowed")
    kurt = float(len(vals)) * (sum_fourth / denom)
    if not math.isfinite(kurt):
        raise ValueError("Kurtosis result is non-finite")
    return kurt


@dataclass(frozen=True, slots=True)
class SignFWHT128ProofReport:
    """Exact verification report for ``SignFWHT128`` orthogonality & involution."""

    seed: int | None
    dimension: int
    basis_vectors_checked: int
    max_involution_abs_err: float
    max_inverse_abs_err: float
    max_orthogonality_err: float
    max_norm_rel_err: float
    spike_kurtosis_before: float
    spike_kurtosis_after: float
    outlier_kurtosis_before: float
    outlier_kurtosis_after: float
    all_passed: bool

    def __post_init__(self) -> None:
        if self.seed is not None:
            _require_uint64(self.seed, "seed")
        _require_positive_int(self.dimension, "dimension")
        _require_positive_int(self.basis_vectors_checked, "basis_vectors_checked")
        _require_non_negative_float(
            self.max_involution_abs_err, "max_involution_abs_err"
        )
        _require_non_negative_float(self.max_inverse_abs_err, "max_inverse_abs_err")
        _require_non_negative_float(self.max_orthogonality_err, "max_orthogonality_err")
        _require_non_negative_float(self.max_norm_rel_err, "max_norm_rel_err")
        _require_positive_float(self.spike_kurtosis_before, "spike_kurtosis_before")
        _require_positive_float(self.spike_kurtosis_after, "spike_kurtosis_after")
        _require_positive_float(self.outlier_kurtosis_before, "outlier_kurtosis_before")
        _require_positive_float(self.outlier_kurtosis_after, "outlier_kurtosis_after")
        _require_exact_bool(self.all_passed, "all_passed")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SignFWHT128:
    """Exact normalized 128-point symmetric randomized Walsh-Hadamard transform.

    Defines ``Q = D_s H_128 D_s`` where ``D_s = diag(s)`` with deterministic
    Rademacher signs ``s in {-1, +1}^128`` and ``H_128 = H_2^{ox 7} / sqrt(128)``.
    Because ``D_s`` and ``H_128`` are symmetric orthogonal involutions:
    - ``Q^T = Q`` (symmetric)
    - ``Q^T Q = I_128`` (exact L2 norm and inner-product preservation)
    - ``Q^2 = I_128`` (exact involution, so ``inverse(y) == forward(y)``)
    """

    __slots__ = ("_seed", "_signs")

    def __init__(
        self,
        *,
        seed: int = DEFAULT_SIGN_SEED,
        signs: Sequence[int] | None = None,
    ) -> None:
        if signs is not None:
            if isinstance(signs, (str, bytes, bytearray)):
                raise ValueError("signs must be a sequence of -1/+1 integers")
            if len(signs) != HEAD_DIM_128:
                raise ValueError(
                    f"signs must have length {HEAD_DIM_128}, got {len(signs)}"
                )
            validated: list[int] = []
            for idx, val in enumerate(signs):
                iv = _require_exact_int(val, f"signs[{idx}]")
                if iv not in (-1, 1):
                    raise ValueError(f"signs[{idx}] must be -1 or +1, got {iv}")
                validated.append(iv)
            self._seed: int | None = None
            self._signs: tuple[int, ...] = tuple(validated)
        else:
            checked_seed = _require_uint64(seed, "seed")
            self._seed = checked_seed
            self._signs = rademacher_signs_128(checked_seed)

    @property
    def seed(self) -> int | None:
        return self._seed

    @property
    def signs(self) -> tuple[int, ...]:
        return self._signs

    @property
    def dimension(self) -> int:
        return HEAD_DIM_128

    def forward(self, vec: Sequence[float]) -> tuple[float, ...]:
        """Apply ``y = D_s H_128 D_s x`` to a finite 128-element vector."""
        vals = _validate_finite_vector(vec, "vec", expected_len=HEAD_DIM_128)
        pre_signed = [s * v for s, v in zip(self._signs, vals)]
        rotated = fwht128_normalized(pre_signed)
        return tuple(s * v for s, v in zip(self._signs, rotated))

    def inverse(self, vec: Sequence[float]) -> tuple[float, ...]:
        """Apply ``x = Q^{-1} y = D_s H_128 D_s y`` (exact self-inverse)."""
        return self.forward(vec)

    def verify_properties(self, *, tol: float = 1e-12) -> SignFWHT128ProofReport:
        """Exhaustively prove orthogonality, involution, norm & kurtosis properties."""
        checked_tol = _require_positive_float(tol, "tol")
        columns: list[tuple[float, ...]] = []
        max_involution_err = 0.0
        max_inverse_err = 0.0
        max_norm_rel_err = 0.0

        for idx in range(HEAD_DIM_128):
            basis = [0.0] * HEAD_DIM_128
            basis[idx] = 1.0
            col = self.forward(basis)
            columns.append(col)

            norm_err = abs(vector_l2_norm(col) - 1.0)
            max_norm_rel_err = max(max_norm_rel_err, norm_err)

            back_involution = self.forward(col)
            back_inverse = self.inverse(col)
            for k in range(HEAD_DIM_128):
                expected = 1.0 if k == idx else 0.0
                err_inv = abs(back_involution[k] - expected)
                err_rev = abs(back_inverse[k] - expected)
                max_involution_err = max(max_involution_err, err_inv)
                max_inverse_err = max(max_inverse_err, err_rev)

        max_ortho_err = 0.0
        for i in range(HEAD_DIM_128):
            col_i = columns[i]
            for j in range(i, HEAD_DIM_128):
                expected_dot = 1.0 if i == j else 0.0
                err = abs(vector_dot(col_i, columns[j]) - expected_dot)
                max_ortho_err = max(max_ortho_err, err)

        # Check norm preservation and kurtosis collapse on a 1-hot spike and outlier vector.
        spike = [0.0] * HEAD_DIM_128
        spike[7] = 16.0
        spike_rot = self.forward(spike)
        spike_norm_err = abs(
            vector_l2_norm(spike_rot) - vector_l2_norm(spike)
        ) / vector_l2_norm(spike)
        max_norm_rel_err = max(max_norm_rel_err, spike_norm_err)
        spike_k_before = vector_kurtosis(spike)
        spike_k_after = vector_kurtosis(spike_rot)

        outlier = [0.25 * (1.0 if (i % 2 == 0) else -1.0) for i in range(HEAD_DIM_128)]
        outlier[3] = 24.0
        outlier[71] = -18.0
        outlier_rot = self.forward(outlier)
        outlier_norm_err = abs(
            vector_l2_norm(outlier_rot) - vector_l2_norm(outlier)
        ) / vector_l2_norm(outlier)
        max_norm_rel_err = max(max_norm_rel_err, outlier_norm_err)
        outlier_k_before = vector_kurtosis(outlier)
        outlier_k_after = vector_kurtosis(outlier_rot)

        all_passed = (
            max_involution_err <= checked_tol
            and max_inverse_err <= checked_tol
            and max_ortho_err <= checked_tol
            and max_norm_rel_err <= checked_tol
            and spike_k_after < spike_k_before
            and outlier_k_after < outlier_k_before
        )
        return SignFWHT128ProofReport(
            seed=self._seed,
            dimension=HEAD_DIM_128,
            basis_vectors_checked=HEAD_DIM_128,
            max_involution_abs_err=max_involution_err,
            max_inverse_abs_err=max_inverse_err,
            max_orthogonality_err=max_ortho_err,
            max_norm_rel_err=max_norm_rel_err,
            spike_kurtosis_before=spike_k_before,
            spike_kurtosis_after=spike_k_after,
            outlier_kurtosis_before=outlier_k_before,
            outlier_kurtosis_after=outlier_k_after,
            all_passed=all_passed,
        )


# ---------------------------------------------------------------------------
# 2. Exact Symmetric Odd-Grid Quantizers & L2-MMSE vs Unbiased-IP Solvers
# ---------------------------------------------------------------------------
def _validate_quant_bits(bits: object) -> int:
    b = _require_exact_int(bits, "bits")
    if b not in SUPPORTED_QUANT_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_QUANT_BITS}, got {b}")
    return b


def symmetric_odd_grid(bits: int) -> tuple[int, ...]:
    """Return the exact symmetric odd quantization grid for ``bits in {1,2,3,4,6}``.

    For ``b`` bits, returns the ``2^b`` odd integers
    ``(-(2^b - 1), -(2^b - 3), ..., -1, +1, ..., +(2^b - 1))``.
    """
    b = _validate_quant_bits(bits)
    max_level = (1 << b) - 1
    return tuple(2 * code - max_level for code in range(1 << b))


def codes_to_odd_levels(codes: Sequence[int], bits: int) -> tuple[int, ...]:
    """Convert unsigned ``b``-bit codes ``0..2^b-1`` to symmetric odd levels."""
    b = _validate_quant_bits(bits)
    if isinstance(codes, (str, bytes, bytearray)):
        raise TypeError("codes must be a sequence of integers")
    if len(codes) == 0:
        raise ValueError("codes must be non-empty")
    max_code = (1 << b) - 1
    levels: list[int] = []
    for idx, raw in enumerate(codes):
        c = _require_exact_int(raw, f"codes[{idx}]")
        if c < 0 or c > max_code:
            raise ValueError(
                f"codes[{idx}]={c} out of range [0, {max_code}] for {b}-bit grid"
            )
        levels.append(2 * c - max_code)
    return tuple(levels)


def odd_levels_to_codes(levels: Sequence[int], bits: int) -> tuple[int, ...]:
    """Convert symmetric odd levels back to unsigned ``b``-bit integer codes."""
    b = _validate_quant_bits(bits)
    if isinstance(levels, (str, bytes, bytearray)):
        raise TypeError("levels must be a sequence of integers")
    if len(levels) == 0:
        raise ValueError("levels must be non-empty")
    max_level = (1 << b) - 1
    codes: list[int] = []
    for idx, raw in enumerate(levels):
        lvl = _require_exact_int(raw, f"levels[{idx}]")
        if lvl < -max_level or lvl > max_level or (lvl & 1) == 0:
            raise ValueError(
                f"levels[{idx}]={lvl} is not on the {b}-bit symmetric odd grid "
                f"[{-max_level}..+{max_level}]"
            )
        codes.append((lvl + max_level) >> 1)
    return tuple(codes)


@dataclass(frozen=True, slots=True)
class QuantizationScaleSolution:
    """Comparison of L2-MMSE vs Unbiased Inner-Product scaling for ``(x, u)``."""

    x_norm_sq: float
    u_norm_sq: float
    dot_xu: float
    cos_sq_theta: float
    s_l2: float
    s_ip: float
    scale_ratio_ip_over_l2: float
    dot_q_l2_x: float
    dot_q_ip_x: float
    l2_self_ip_rel_bias: float
    ip_self_ip_rel_err: float
    l2_mse: float
    ip_mse: float

    def __post_init__(self) -> None:
        _require_positive_float(self.x_norm_sq, "x_norm_sq")
        _require_positive_float(self.u_norm_sq, "u_norm_sq")
        _require_positive_float(self.dot_xu, "dot_xu")
        cos_sq = _require_non_negative_float(self.cos_sq_theta, "cos_sq_theta")
        if cos_sq > 1.0:
            raise ValueError(f"cos_sq_theta must be in [0, 1], got {cos_sq}")
        _require_positive_float(self.s_l2, "s_l2")
        _require_positive_float(self.s_ip, "s_ip")
        _require_positive_float(
            self.scale_ratio_ip_over_l2, "scale_ratio_ip_over_l2"
        )
        _require_finite_float(self.dot_q_l2_x, "dot_q_l2_x")
        _require_finite_float(self.dot_q_ip_x, "dot_q_ip_x")
        _require_finite_float(self.l2_self_ip_rel_bias, "l2_self_ip_rel_bias")
        _require_non_negative_float(self.ip_self_ip_rel_err, "ip_self_ip_rel_err")
        _require_non_negative_float(self.l2_mse, "l2_mse")
        _require_non_negative_float(self.ip_mse, "ip_mse")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def solve_quantization_scales(
    x: Sequence[float],
    u: Sequence[float],
) -> QuantizationScaleSolution:
    """Solve both L2-MMSE and Unbiased Inner-Product scales for ``(x, u)``.

    Computes:
    - ``s_l2 = <x, u> / ||u||_2^2`` (minimizes ``||x - s * u||_2^2``)
    - ``s_ip = ||x||_2^2 / <x, u>`` (satisfies ``<s_ip * u, x> == ||x||_2^2``)

    Fails closed with ``ValueError`` if ``x`` or ``u`` is empty, mismatched,
    non-finite, zero-norm, overflowing, or satisfies ``<x, u> <= 0``.
    """
    vx = _validate_finite_vector(x, "x")
    vu = _validate_finite_vector(u, "u", expected_len=len(vx))

    x_norm_sq = _safe_fsum((val * val for val in vx), "Degenerate vector x: ||x||_2^2")
    u_norm_sq = _safe_fsum(
        (val * val for val in vu), "Degenerate quantizer vector u: ||u||_2^2"
    )
    dot_xu = _safe_fsum(
        (a * b for a, b in zip(vx, vu)), "Degenerate inner product <x, u>"
    )

    if x_norm_sq <= 0.0:
        raise ValueError(
            f"Degenerate vector x: ||x||_2^2 must be finite and > 0, got {x_norm_sq!r}"
        )
    if u_norm_sq <= 0.0:
        raise ValueError(
            f"Degenerate quantizer vector u: ||u||_2^2 must be finite and > 0, "
            f"got {u_norm_sq!r}"
        )
    if dot_xu <= 0.0:
        raise ValueError(
            f"Degenerate inner product <x, u>={dot_xu!r}: unbiased IP scale "
            "requires strictly positive <x, u> > 0"
        )

    s_l2 = dot_xu / u_norm_sq
    s_ip = x_norm_sq / dot_xu
    if not (math.isfinite(s_l2) and s_l2 > 0.0 and math.isfinite(s_ip) and s_ip > 0.0):
        raise ValueError(
            f"Non-finite or non-positive solved scales (s_l2={s_l2!r}, s_ip={s_ip!r})"
        )

    dot_sq = dot_xu * dot_xu
    denom_cos = x_norm_sq * u_norm_sq
    if not math.isfinite(denom_cos) or denom_cos <= 0.0 or not math.isfinite(dot_sq):
        cos_val = (dot_xu / math.sqrt(x_norm_sq)) / math.sqrt(u_norm_sq)
        cos_sq = cos_val * cos_val
    else:
        cos_sq = dot_sq / denom_cos
    cos_sq = min(1.0, max(0.0, cos_sq))
    scale_ratio = s_ip / s_l2

    dot_q_l2_x = _safe_fsum(((s_l2 * ui) * xi for xi, ui in zip(vx, vu)), "dot_q_l2_x")
    dot_q_ip_x = _safe_fsum(((s_ip * ui) * xi for xi, ui in zip(vx, vu)), "dot_q_ip_x")
    l2_rel_bias = (dot_q_l2_x - x_norm_sq) / x_norm_sq
    ip_rel_err = abs(dot_q_ip_x - x_norm_sq) / x_norm_sq

    dim_f = float(len(vx))
    l2_mse = (
        _safe_fsum(
            ((xi - s_l2 * ui) * (xi - s_l2 * ui) for xi, ui in zip(vx, vu)),
            "l2_mse",
        )
        / dim_f
    )
    ip_mse = (
        _safe_fsum(
            ((xi - s_ip * ui) * (xi - s_ip * ui) for xi, ui in zip(vx, vu)),
            "ip_mse",
        )
        / dim_f
    )

    solution = QuantizationScaleSolution(
        x_norm_sq=x_norm_sq,
        u_norm_sq=u_norm_sq,
        dot_xu=dot_xu,
        cos_sq_theta=cos_sq,
        s_l2=s_l2,
        s_ip=s_ip,
        scale_ratio_ip_over_l2=scale_ratio,
        dot_q_l2_x=dot_q_l2_x,
        dot_q_ip_x=dot_q_ip_x,
        l2_self_ip_rel_bias=l2_rel_bias,
        ip_self_ip_rel_err=ip_rel_err,
        l2_mse=l2_mse,
        ip_mse=ip_mse,
    )
    _check_finite_recursive(solution.as_dict(), "QuantizationScaleSolution")
    return solution


@dataclass(frozen=True, slots=True)
class QuantizedVector:
    """Symmetric odd-grid quantized vector with L2-MMSE and Unbiased-IP scales."""

    bits: int
    codes: tuple[int, ...]
    levels: tuple[int, ...]
    scales: QuantizationScaleSolution

    def __post_init__(self) -> None:
        b = _validate_quant_bits(self.bits)
        raw_codes = _require_exact_tuple(self.codes, "codes")
        raw_levels = _require_exact_tuple(self.levels, "levels")
        if len(raw_codes) == 0:
            raise ValueError("codes must be a non-empty tuple")
        if len(raw_levels) != len(raw_codes):
            raise ValueError(
                f"levels length ({len(raw_levels)}) must match codes length ({len(raw_codes)})"
            )
        max_code = (1 << b) - 1
        for idx, (raw_c, raw_lvl) in enumerate(zip(raw_codes, raw_levels)):
            c = _require_exact_int(raw_c, f"codes[{idx}]")
            if c < 0 or c > max_code:
                raise ValueError(
                    f"codes[{idx}]={c} out of range [0, {max_code}] for {b}-bit grid"
                )
            lvl = _require_exact_int(raw_lvl, f"levels[{idx}]")
            expected_lvl = 2 * c - max_code
            if lvl != expected_lvl:
                raise ValueError(
                    f"levels[{idx}]={lvl} != expected odd level {expected_lvl} for code {c}"
                )
        _require_exact_instance(self.scales, QuantizationScaleSolution, "scales")

    def scale_for(self, mode: ScaleMode) -> float:
        if mode == ScaleMode.UNBIASED_IP:
            return self.scales.s_ip
        if mode == ScaleMode.L2_MMSE:
            return self.scales.s_l2
        raise ValueError(f"Unsupported ScaleMode: {mode!r}")

    def dequantize(self, mode: ScaleMode = ScaleMode.UNBIASED_IP) -> tuple[float, ...]:
        scale = self.scale_for(mode)
        return tuple(scale * float(level) for level in self.levels)


def _assign_odd_codes(
    vals: Sequence[float],
    bits: int,
    step: float,
) -> tuple[int, ...]:
    """Map finite values onto unsigned ``b``-bit odd-grid codes for step ``step``."""
    num_levels = 1 << bits
    max_code = num_levels - 1
    half_levels = num_levels >> 1
    codes: list[int] = []
    if bits == 1:
        for v in vals:
            codes.append(1 if v >= 0.0 else 0)
        return tuple(codes)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(f"Degenerate quantization step {step!r}")
    for v in vals:
        # Even boundaries at ..., -4, -2, 0, +2, +4, ... separate odd centers.
        # Non-negative values always map to c >= half_levels (u >= +1);
        # strictly negative values always map to c < half_levels (u <= -1).
        z = v / step
        if not math.isfinite(z):
            raise ValueError(
                f"Quantization scaling overflowed for value={v!r}, step={step!r}"
            )
        half_z = 0.5 * z
        if not math.isfinite(half_z):
            raise ValueError(
                f"Quantization half-step scaling overflowed for value={v!r}, step={step!r}"
            )
        idx = math.floor(half_z) + half_levels
        if idx < 0:
            idx = 0
        elif idx > max_code:
            idx = max_code
        codes.append(idx)
    return tuple(codes)


def quantize_symmetric_odd(
    x: Sequence[float],
    bits: int,
    *,
    refine_steps: int = 0,
) -> QuantizedVector:
    """Quantize a non-zero finite vector onto the ``b``-bit symmetric odd grid.

    Computes both ``s_l2`` and ``s_ip``. Optional ``refine_steps > 0`` performs
    alternating coordinate-descent updates of the odd-grid step toward the
    L2-optimal step before solving the final ``(s_l2, s_ip)`` pair.
    """
    b = _validate_quant_bits(bits)
    steps = _require_non_negative_int(refine_steps, "refine_steps")
    vals = _validate_finite_vector(x, "x")

    max_abs = max(abs(v) for v in vals)
    if max_abs <= 0.0:
        raise ValueError("Cannot quantize an all-zero vector (degenerate norm)")

    num_levels = 1 << b
    step = max_abs / float(num_levels)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(
            f"Degenerate quantization step {step!r} from max_abs={max_abs!r}"
        )

    codes = _assign_odd_codes(vals, b, step)
    levels = codes_to_odd_levels(codes, b)
    scales = solve_quantization_scales(vals, [float(u) for u in levels])

    if b > 1 and steps > 0:
        for _ in range(steps):
            next_codes = _assign_odd_codes(vals, b, scales.s_l2)
            if next_codes == codes:
                break
            next_levels = codes_to_odd_levels(next_codes, b)
            next_scales = solve_quantization_scales(
                vals, [float(u) for u in next_levels]
            )
            codes = next_codes
            levels = next_levels
            scales = next_scales

    return QuantizedVector(bits=b, codes=codes, levels=levels, scales=scales)


@dataclass(frozen=True, slots=True)
class NeedleSoftmaxComparison:
    """Needle-in-a-haystack softmax L1 comparison: L2-MMSE vs Unbiased-IP."""

    bits: int
    num_keys: int
    needle_index: int
    rotated: bool
    ref_needle_logit: float
    l2_needle_logit: float
    ip_needle_logit: float
    ref_needle_prob: float
    l2_needle_prob: float
    ip_needle_prob: float
    l2_softmax_l1_error: float
    ip_softmax_l1_error: float
    l1_error_reduction_ratio: float | None
    ip_improves_l1: bool

    def __post_init__(self) -> None:
        _validate_quant_bits(self.bits)
        n_keys = _require_positive_int(self.num_keys, "num_keys")
        if n_keys < 2:
            raise ValueError(f"num_keys must be >= 2, got {n_keys}")
        n_idx = _require_non_negative_int(self.needle_index, "needle_index")
        if n_idx >= n_keys:
            raise ValueError(f"needle_index ({n_idx}) must be < num_keys ({n_keys})")
        _require_exact_bool(self.rotated, "rotated")
        _require_finite_float(self.ref_needle_logit, "ref_needle_logit")
        _require_finite_float(self.l2_needle_logit, "l2_needle_logit")
        _require_finite_float(self.ip_needle_logit, "ip_needle_logit")
        for label, prob in (
            ("ref_needle_prob", self.ref_needle_prob),
            ("l2_needle_prob", self.l2_needle_prob),
            ("ip_needle_prob", self.ip_needle_prob),
        ):
            p_val = _require_non_negative_float(prob, label)
            if p_val > 1.0:
                raise ValueError(f"{label} must be in [0, 1], got {p_val}")
        l2_l1 = _require_non_negative_float(
            self.l2_softmax_l1_error, "l2_softmax_l1_error"
        )
        ip_l1 = _require_non_negative_float(
            self.ip_softmax_l1_error, "ip_softmax_l1_error"
        )
        if self.l1_error_reduction_ratio is not None:
            _require_non_negative_float(
                self.l1_error_reduction_ratio, "l1_error_reduction_ratio"
            )
        improves = _require_exact_bool(self.ip_improves_l1, "ip_improves_l1")
        if improves is not (ip_l1 < l2_l1):
            raise ValueError(
                f"ip_improves_l1 ({improves!r}) conflicts with "
                f"ip_softmax_l1_error ({ip_l1}) < l2_softmax_l1_error ({l2_l1})"
            )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
    vals = _validate_finite_vector(logits, "logits")
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    denom = _safe_fsum(exps, "Softmax normalization")
    if denom <= 0.0:
        raise ValueError("Softmax normalization failed")
    return tuple(e / denom for e in exps)


def evaluate_needle_softmax_accuracy(
    bits: int,
    *,
    num_keys: int = 64,
    needle_index: int = 17,
    query_scale: float = 0.7,
    seed: int = DEFAULT_SIGN_SEED,
    rotate: bool = True,
) -> NeedleSoftmaxComparison:
    """Evaluate attention softmax L1 error on a planted needle key at ``D=128``.

    Constructs ``num_keys`` deterministic unit-variance keys in ``R^128`` with a
    planted needle at ``needle_index`` aligned to ``query = query_scale * k_needle``.
    Because L2-MMSE shrinks the needle logit by ``cos^2(theta)`` while
    Unbiased-IP preserves ``<q_ip, k_needle> == ||k_needle||_2^2`` exactly,
    Unbiased-IP eliminates needle probability collapse at low bit-widths.
    """
    b = _validate_quant_bits(bits)
    n_keys = _require_positive_int(num_keys, "num_keys")
    if n_keys < 2:
        raise ValueError(f"num_keys must be >= 2, got {n_keys}")
    n_idx = _require_non_negative_int(needle_index, "needle_index")
    if n_idx >= n_keys:
        raise ValueError(f"needle_index ({n_idx}) must be < num_keys ({n_keys})")
    q_scale = _require_positive_float(query_scale, "query_scale")
    checked_seed = _require_uint64(seed, "seed")
    if not isinstance(rotate, bool):
        raise TypeError(f"rotate must be a bool, got {type(rotate).__name__}")

    target_norm = math.sqrt(float(HEAD_DIM_128))
    state = checked_seed ^ 0xA5A5A5A55A5A5A5A
    keys: list[tuple[float, ...]] = []
    for _ in range(n_keys):
        state, raw = _deterministic_gaussian_vector(HEAD_DIM_128, state)
        norm = vector_l2_norm(raw)
        scale = target_norm / norm
        keys.append(tuple(v * scale for v in raw))

    needle_key = keys[n_idx]
    query = tuple(q_scale * v for v in needle_key)

    transform = SignFWHT128(seed=checked_seed) if rotate else None
    q_eff = transform.forward(query) if transform is not None else query

    ref_logits: list[float] = []
    l2_logits: list[float] = []
    ip_logits: list[float] = []
    inv_sqrt_d = _INV_SQRT_128

    for key in keys:
        k_eff = transform.forward(key) if transform is not None else key
        qv = quantize_symmetric_odd(k_eff, b)
        k_l2 = qv.dequantize(ScaleMode.L2_MMSE)
        k_ip = qv.dequantize(ScaleMode.UNBIASED_IP)
        ref_logits.append(vector_dot(q_eff, k_eff) * inv_sqrt_d)
        l2_logits.append(vector_dot(q_eff, k_l2) * inv_sqrt_d)
        ip_logits.append(vector_dot(q_eff, k_ip) * inv_sqrt_d)

    p_ref = _softmax(ref_logits)
    p_l2 = _softmax(l2_logits)
    p_ip = _softmax(ip_logits)

    l2_l1 = _safe_fsum((abs(a - c) for a, c in zip(p_l2, p_ref)), "l2_softmax_l1_error")
    ip_l1 = _safe_fsum((abs(a - c) for a, c in zip(p_ip, p_ref)), "ip_softmax_l1_error")
    ratio: float | None = None
    if ip_l1 > 0.0:
        cand = l2_l1 / ip_l1
        if math.isfinite(cand):
            ratio = cand

    return NeedleSoftmaxComparison(
        bits=b,
        num_keys=n_keys,
        needle_index=n_idx,
        rotated=rotate,
        ref_needle_logit=ref_logits[n_idx],
        l2_needle_logit=l2_logits[n_idx],
        ip_needle_logit=ip_logits[n_idx],
        ref_needle_prob=p_ref[n_idx],
        l2_needle_prob=p_l2[n_idx],
        ip_needle_prob=p_ip[n_idx],
        l2_softmax_l1_error=l2_l1,
        ip_softmax_l1_error=ip_l1,
        l1_error_reduction_ratio=ratio,
        ip_improves_l1=ip_l1 < l2_l1,
    )


# ---------------------------------------------------------------------------
# 3. Bit-Exact SM75 Reference uint32 Bitplane Pack / Unpack Codecs
# ---------------------------------------------------------------------------
def _pack_fp16_u16(value: float, name: str) -> int:
    val = _require_positive_float(value, name)
    if val > FP16_MAX_FINITE:
        raise ValueError(
            f"{name}={val!r} exceeds IEEE-754 binary16 finite ceiling {FP16_MAX_FINITE}"
        )
    try:
        raw = struct.pack("<e", val)
    except OverflowError as exc:
        raise ValueError(f"{name}={val!r} overflows IEEE-754 binary16") from exc
    (bits,) = struct.unpack("<H", raw)
    (roundtrip,) = struct.unpack("<e", raw)
    if not math.isfinite(roundtrip) or roundtrip <= 0.0:
        raise ValueError(
            f"{name}={val!r} underflowed or became non-finite in IEEE-754 binary16"
        )
    return int(bits)


def _unpack_fp16_u16(bits: int, name: str) -> float:
    b = _require_exact_int(bits, name)
    if b < 0 or b > UINT16_MAX:
        raise ValueError(f"{name} must be a uint16 in [0, 65535], got {b}")
    (val,) = struct.unpack("<e", struct.pack("<H", b))
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Decoded {name} from 0x{b:04x} is non-finite or non-positive ({val!r})"
        )
    return float(val)


def _pack_half2_u32(k_scale: float, v_scale: float) -> int:
    lo = _pack_fp16_u16(k_scale, "k_scale")
    hi = _pack_fp16_u16(v_scale, "v_scale")
    return lo | (hi << 16)


def _unpack_half2_u32(word: int) -> tuple[float, float]:
    w = _require_exact_int(word, "scale_word")
    if w < 0 or w > UINT32_MAX:
        raise ValueError(f"scale_word must be a uint32, got {w}")
    k_scale = _unpack_fp16_u16(w & UINT16_MAX, "k_scale")
    v_scale = _unpack_fp16_u16((w >> 16) & UINT16_MAX, "v_scale")
    return k_scale, v_scale


def _pack_fp32_u32(value: float, name: str) -> int:
    val = _require_positive_float(value, name)
    try:
        raw = struct.pack("<f", val)
    except OverflowError as exc:
        raise ValueError(f"{name}={val!r} overflows IEEE-754 binary32") from exc
    (bits,) = struct.unpack("<I", raw)
    (roundtrip,) = struct.unpack("<f", raw)
    if not math.isfinite(roundtrip) or roundtrip <= 0.0:
        raise ValueError(
            f"{name}={val!r} underflowed or became non-finite in IEEE-754 binary32"
        )
    return int(bits)


def _unpack_fp32_u32(word: int, name: str) -> float:
    w = _require_exact_int(word, name)
    if w < 0 or w > UINT32_MAX:
        raise ValueError(f"{name} must be a uint32, got {w}")
    (val,) = struct.unpack("<f", struct.pack("<I", w))
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Decoded {name} from 0x{w:08x} is non-finite or non-positive ({val!r})"
        )
    return float(val)


def _pack_bitplane_u32(
    codes: Sequence[int], plane_bits: int, label: str
) -> tuple[int, ...]:
    """Pack 128 elements of width ``plane_bits in {1, 2, 4}`` into exact ``uint32`` words."""
    if plane_bits not in (1, 2, 4):
        raise ValueError(
            f"Zero-shuffle bitplane width must be 1, 2, or 4, got {plane_bits}"
        )
    if len(codes) != HEAD_DIM_128:
        raise ValueError(f"{label} must have length {HEAD_DIM_128}, got {len(codes)}")
    mask = (1 << plane_bits) - 1
    elems_per_word = 32 // plane_bits
    num_words = HEAD_DIM_128 // elems_per_word
    words: list[int] = []
    for w_idx in range(num_words):
        base = w_idx * elems_per_word
        word = 0
        for slot in range(elems_per_word):
            c = _require_exact_int(codes[base + slot], f"{label}[{base + slot}]")
            if c < 0 or c > mask:
                raise ValueError(
                    f"{label}[{base + slot}]={c} out of range [0, {mask}] "
                    f"for {plane_bits}-bit plane"
                )
            word |= c << (slot * plane_bits)
        words.append(word)
    return tuple(words)


def _unpack_bitplane_u32(
    words: Sequence[int],
    plane_bits: int,
    label: str,
) -> tuple[int, ...]:
    """Unpack exact ``uint32`` words into 128 elements of width ``plane_bits in {1, 2, 4}``."""
    if plane_bits not in (1, 2, 4):
        raise ValueError(
            f"Zero-shuffle bitplane width must be 1, 2, or 4, got {plane_bits}"
        )
    elems_per_word = 32 // plane_bits
    expected_words = HEAD_DIM_128 // elems_per_word
    if len(words) != expected_words:
        raise ValueError(
            f"{label} expects {expected_words} uint32 words, got {len(words)}"
        )
    mask = (1 << plane_bits) - 1
    out: list[int] = []
    for w_idx, raw in enumerate(words):
        word = _require_exact_int(raw, f"{label}[{w_idx}]")
        if word < 0 or word > UINT32_MAX:
            raise ValueError(f"{label}[{w_idx}]={word} out of uint32 range")
        for slot in range(elems_per_word):
            out.append((word >> (slot * plane_bits)) & mask)
    return tuple(out)


def _require_quantized_format(fmt: KvCodecFormat) -> KvCodecLayoutSpec:
    spec = get_codec_layout(fmt)
    if fmt == KvCodecFormat.FP16:
        raise ValueError(
            "Bitplane pack/unpack codecs only accept quantized formats "
            "(K4V6, K4V4, K2V3, K3V2, K2V2, K1V2_CN, K1V1), not FP16"
        )
    return spec


@dataclass(frozen=True, slots=True)
class UnpackedKvRecord:
    """Decoded integer codes, symmetric odd levels, and scales for one KV head-token."""

    fmt: KvCodecFormat
    k_codes: tuple[int, ...]
    v_codes: tuple[int, ...]
    k_levels: tuple[int, ...]
    v_levels: tuple[int, ...]
    k_scale: float
    v_scale: float

    def __post_init__(self) -> None:
        fmt = _require_exact_instance(self.fmt, KvCodecFormat, "fmt")
        if fmt == KvCodecFormat.FP16:
            raise ValueError("UnpackedKvRecord requires a quantized format, not FP16")
        spec = KV_CODEC_LAYOUTS[fmt]
        raw_k_codes = _require_exact_tuple(self.k_codes, "k_codes")
        raw_v_codes = _require_exact_tuple(self.v_codes, "v_codes")
        raw_k_levels = _require_exact_tuple(self.k_levels, "k_levels")
        raw_v_levels = _require_exact_tuple(self.v_levels, "v_levels")
        for label, seq in (
            ("k_codes", raw_k_codes),
            ("v_codes", raw_v_codes),
            ("k_levels", raw_k_levels),
            ("v_levels", raw_v_levels),
        ):
            if len(seq) != HEAD_DIM_128:
                raise ValueError(
                    f"{label} must have length {HEAD_DIM_128}, got {len(seq)}"
                )
        k_max = (1 << spec.k_bits) - 1
        v_max = (1 << spec.v_bits) - 1
        for idx in range(HEAD_DIM_128):
            kc = _require_exact_int(raw_k_codes[idx], f"k_codes[{idx}]")
            if kc < 0 or kc > k_max:
                raise ValueError(
                    f"k_codes[{idx}]={kc} out of range [0, {k_max}] for {fmt.value}"
                )
            kl = _require_exact_int(raw_k_levels[idx], f"k_levels[{idx}]")
            if kl != 2 * kc - k_max:
                raise ValueError(
                    f"k_levels[{idx}]={kl} != expected odd level {2 * kc - k_max}"
                )
            vc = _require_exact_int(raw_v_codes[idx], f"v_codes[{idx}]")
            if vc < 0 or vc > v_max:
                raise ValueError(
                    f"v_codes[{idx}]={vc} out of range [0, {v_max}] for {fmt.value}"
                )
            vl = _require_exact_int(raw_v_levels[idx], f"v_levels[{idx}]")
            if vl != 2 * vc - v_max:
                raise ValueError(
                    f"v_levels[{idx}]={vl} != expected odd level {2 * vc - v_max}"
                )
        _require_positive_float(self.k_scale, "k_scale")
        _require_positive_float(self.v_scale, "v_scale")

    def as_dict(self) -> dict[str, Any]:
        return {
            "fmt": self.fmt.value,
            "k_codes": list(self.k_codes),
            "v_codes": list(self.v_codes),
            "k_levels": list(self.k_levels),
            "v_levels": list(self.v_levels),
            "k_scale": self.k_scale,
            "v_scale": self.v_scale,
        }


def pack_kv_words(
    fmt: KvCodecFormat,
    k_codes: Sequence[int],
    v_codes: Sequence[int],
    k_scale: float,
    v_scale: float,
) -> tuple[int, ...]:
    """Pack one ``D=128`` quantized (K, V) pair into exact SM75 ``uint32`` words."""
    spec = _require_quantized_format(fmt)
    if isinstance(k_codes, (str, bytes, bytearray)) or isinstance(
        v_codes, (str, bytes, bytearray)
    ):
        raise TypeError("k_codes and v_codes must be integer sequences")
    if len(k_codes) != HEAD_DIM_128:
        raise ValueError(f"k_codes must have length {HEAD_DIM_128}, got {len(k_codes)}")
    if len(v_codes) != HEAD_DIM_128:
        raise ValueError(f"v_codes must have length {HEAD_DIM_128}, got {len(v_codes)}")

    k_max = (1 << spec.k_bits) - 1
    v_max = (1 << spec.v_bits) - 1
    checked_k = [_require_exact_int(c, f"k_codes[{i}]") for i, c in enumerate(k_codes)]
    checked_v = [_require_exact_int(c, f"v_codes[{i}]") for i, c in enumerate(v_codes)]
    for i, c in enumerate(checked_k):
        if c < 0 or c > k_max:
            raise ValueError(
                f"k_codes[{i}]={c} out of range [0, {k_max}] for {fmt.value}"
            )
    for i, c in enumerate(checked_v):
        if c < 0 or c > v_max:
            raise ValueError(
                f"v_codes[{i}]={c} out of range [0, {v_max}] for {fmt.value}"
            )

    words: list[int] = []
    # Key bitplanes (single plane for 1/2/4-bit, zero-shuffle lo2+hi1 for K3V2).
    if fmt == KvCodecFormat.K3V2:
        k_lo2 = [c & 0x3 for c in checked_k]
        k_hi1 = [(c >> 2) & 0x1 for c in checked_k]
        words.extend(_pack_bitplane_u32(k_lo2, 2, "k3v2.k_lo2"))
        words.extend(_pack_bitplane_u32(k_hi1, 1, "k3v2.k_hi1"))
    else:
        words.extend(_pack_bitplane_u32(checked_k, spec.k_bits, f"{fmt.value}.k"))

    # Value bitplanes (single plane for 1/2/4-bit, zero-shuffle hi+lo planes for 3/6-bit).
    if fmt == KvCodecFormat.K4V6:
        v_hi4 = [(c >> 2) & 0xF for c in checked_v]
        v_lo2 = [c & 0x3 for c in checked_v]
        words.extend(_pack_bitplane_u32(v_hi4, 4, "k4v6.v_hi4"))
        words.extend(_pack_bitplane_u32(v_lo2, 2, "k4v6.v_lo2"))
        words.append(_pack_fp32_u32(k_scale, "k_scale"))
        words.append(_pack_fp32_u32(v_scale, "v_scale"))
    elif fmt == KvCodecFormat.K2V3:
        v_hi2 = [(c >> 1) & 0x3 for c in checked_v]
        v_lo1 = [c & 0x1 for c in checked_v]
        words.extend(_pack_bitplane_u32(v_hi2, 2, "k2v3.v_hi2"))
        words.extend(_pack_bitplane_u32(v_lo1, 1, "k2v3.v_lo1"))
        words.append(_pack_half2_u32(k_scale, v_scale))
    else:
        words.extend(_pack_bitplane_u32(checked_v, spec.v_bits, f"{fmt.value}.v"))
        words.append(_pack_half2_u32(k_scale, v_scale))

    if len(words) != spec.total_words:
        raise RuntimeError(
            f"Internal layout mismatch for {fmt.value}: packed {len(words)} words, "
            f"expected {spec.total_words}"
        )
    return tuple(words)


def unpack_kv_words(
    fmt: KvCodecFormat,
    words: Sequence[int],
) -> UnpackedKvRecord:
    """Unpack exact SM75 ``uint32`` words back into codes, odd levels, and scales."""
    spec = _require_quantized_format(fmt)
    if isinstance(words, (str, bytes, bytearray)):
        raise TypeError("words must be a sequence of uint32 integers")
    if len(words) != spec.total_words:
        raise ValueError(
            f"{fmt.value} requires exactly {spec.total_words} uint32 words, "
            f"got {len(words)}"
        )

    offset = 0
    k_words = words[offset : offset + spec.k_words]
    offset += spec.k_words
    if fmt == KvCodecFormat.K3V2:
        k_lo2 = _unpack_bitplane_u32(k_words[:8], 2, "k3v2.k_lo2")
        k_hi1 = _unpack_bitplane_u32(k_words[8:], 1, "k3v2.k_hi1")
        k_codes = tuple((hi << 2) | lo for hi, lo in zip(k_hi1, k_lo2))
    else:
        k_codes = _unpack_bitplane_u32(k_words, spec.k_bits, f"{fmt.value}.k")

    if fmt == KvCodecFormat.K4V6:
        v_hi4 = _unpack_bitplane_u32(words[offset : offset + 16], 4, "k4v6.v_hi4")
        offset += 16
        v_lo2 = _unpack_bitplane_u32(words[offset : offset + 8], 2, "k4v6.v_lo2")
        offset += 8
        v_codes = tuple((hi << 2) | lo for hi, lo in zip(v_hi4, v_lo2))
        k_scale = _unpack_fp32_u32(words[offset], "k_scale")
        v_scale = _unpack_fp32_u32(words[offset + 1], "v_scale")
    elif fmt == KvCodecFormat.K2V3:
        v_hi2 = _unpack_bitplane_u32(words[offset : offset + 8], 2, "k2v3.v_hi2")
        offset += 8
        v_lo1 = _unpack_bitplane_u32(words[offset : offset + 4], 1, "k2v3.v_lo1")
        offset += 4
        v_codes = tuple((hi << 1) | lo for hi, lo in zip(v_hi2, v_lo1))
        k_scale, v_scale = _unpack_half2_u32(words[offset])
    else:
        v_codes = _unpack_bitplane_u32(
            words[offset : offset + spec.v_words],
            spec.v_bits,
            f"{fmt.value}.v",
        )
        offset += spec.v_words
        k_scale, v_scale = _unpack_half2_u32(words[offset])

    return UnpackedKvRecord(
        fmt=fmt,
        k_codes=k_codes,
        v_codes=v_codes,
        k_levels=codes_to_odd_levels(k_codes, spec.k_bits),
        v_levels=codes_to_odd_levels(v_codes, spec.v_bits),
        k_scale=k_scale,
        v_scale=v_scale,
    )


def pack_kv_bytes(
    fmt: KvCodecFormat,
    k_codes: Sequence[int],
    v_codes: Sequence[int],
    k_scale: float,
    v_scale: float,
) -> bytes:
    """Pack one ``D=128`` quantized (K, V) pair into exact little-endian bytes."""
    spec = _require_quantized_format(fmt)
    words = pack_kv_words(fmt, k_codes, v_codes, k_scale, v_scale)
    payload = struct.pack(f"<{len(words)}I", *words)
    if len(payload) != spec.bytes_per_kv:
        raise RuntimeError(
            f"Internal byte-length mismatch for {fmt.value}: got {len(payload)}, "
            f"expected {spec.bytes_per_kv}"
        )
    return payload


def unpack_kv_bytes(
    fmt: KvCodecFormat,
    payload: bytes | bytearray | memoryview,
) -> UnpackedKvRecord:
    """Unpack a little-endian byte buffer into an ``UnpackedKvRecord``."""
    spec = _require_quantized_format(fmt)
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
    raw = bytes(payload)
    if len(raw) != spec.bytes_per_kv:
        raise ValueError(
            f"{fmt.value} requires exactly {spec.bytes_per_kv} bytes, got {len(raw)}"
        )
    words = struct.unpack(f"<{spec.total_words}I", raw)
    return unpack_kv_words(fmt, words)


def _scale_k1_cn_scaled_norm(
    k_mc: Sequence[float],
    *,
    gamma: float = 1.0,
) -> float:
    """Compute damped single-L2-norm 1-bit key scale ``s_cn`` via max-abs scaling.

    Formula:
        ``s_cn = gamma * sqrt(pi / 2) * ||k_mc||_2 / sqrt(D)``

    Uses the exact same ``max_abs``-scaled Euclidean norm arithmetic as Rust
    ``mag_roce_kv::hetero_bitplane::scale_k1_cn_f64``:
        ``max_abs * (norm_factor / sqrt(D)) * (gamma * sqrt(pi / 2))``
    with zero alignment dot-product division (``<k, c>`` is never divided by),
    rejecting only when the final ``s_cn`` is non-finite or ``< sys.float_info.min``.
    """
    vec = _validate_finite_vector(k_mc, "k_mc")
    g = _require_positive_float(gamma, "gamma")
    if g < sys.float_info.min or g > 1.0:
        raise ValueError(f"gamma must be a finite normal float in (0, 1], got {g!r}")

    max_abs = max(abs(x) for x in vec)
    if max_abs == 0.0:
        raise ValueError("k_mc must be non-zero (got all-zero vector)")

    sum_sq = 0.0
    for x in vec:
        r = x / max_abs
        sum_sq += r * r
    norm_factor = math.sqrt(sum_sq)
    factor = g * _SQRT_HALF_PI
    dim = len(vec)
    if dim >= 2:
        scaled_norm = max_abs * (norm_factor / math.sqrt(float(dim)))
        scale = scaled_norm * factor
    else:
        scale = (max_abs * norm_factor) * factor
    if not math.isfinite(scale) or scale < sys.float_info.min:
        raise ValueError(f"s_cn overflowed or underflowed: {scale!r}")
    return scale


def encode_kv_pair(
    k: Sequence[float],
    v: Sequence[float],
    fmt: KvCodecFormat,
    *,
    transform: SignFWHT128 | None = None,
    scale_mode: ScaleMode = ScaleMode.UNBIASED_IP,
    v_scale_mode: ScaleMode | None = None,
) -> bytes:
    """Rotate (optional ``SignFWHT128``), quantize, and pack a ``D=128`` (K, V) pair.

    ``scale_mode`` sets the key scale for every format except ``K1V2_CN``.
    For ``KvCodecFormat.K1V2_CN``, keys always use 1-bit sign codes with the
    bounded constant-norm scale ``s_cn = sqrt(pi / 2) * ||k_mc||_2 / sqrt(D)``
    (zero ``<k, c>`` division, matching ``encode_k1v2_cn_pair(..., gamma=1.0)``
    byte-for-byte). ``v_scale_mode`` sets the value scale; when omitted it
    defaults to ``L2_MMSE`` for ``K3V2`` and ``K1V2_CN`` (values enter the
    output linearly, so 2-bit reconstruction error matters more than self
    inner product) and ``scale_mode`` for every other format.
    """
    spec = _require_quantized_format(fmt)
    k_vec = _validate_finite_vector(k, "k", expected_len=HEAD_DIM_128)
    v_vec = _validate_finite_vector(v, "v", expected_len=HEAD_DIM_128)
    if not isinstance(scale_mode, ScaleMode):
        raise TypeError(
            f"scale_mode must be a ScaleMode, got {type(scale_mode).__name__}: {scale_mode!r}"
        )
    if v_scale_mode is None:
        v_scale_mode = (
            ScaleMode.L2_MMSE
            if fmt in (KvCodecFormat.K3V2, KvCodecFormat.K1V2_CN)
            else scale_mode
        )
    elif not isinstance(v_scale_mode, ScaleMode):
        raise TypeError(
            f"v_scale_mode must be a ScaleMode or None, "
            f"got {type(v_scale_mode).__name__}: {v_scale_mode!r}"
        )
    if transform is not None and type(transform) is not SignFWHT128:
        raise TypeError(
            f"transform must be SignFWHT128 or None, got {type(transform).__name__}"
        )
    k_work = transform.forward(k_vec) if transform is not None else k_vec
    v_work = transform.forward(v_vec) if transform is not None else v_vec
    qv = quantize_symmetric_odd(v_work, spec.v_bits)
    if fmt == KvCodecFormat.K1V2_CN:
        k_codes = tuple(1 if x >= 0.0 else 0 for x in k_work)
        k_scale = _scale_k1_cn_scaled_norm(k_work, gamma=1.0)
        return pack_kv_bytes(
            fmt,
            k_codes,
            qv.codes,
            k_scale,
            qv.scale_for(v_scale_mode),
        )
    qk = quantize_symmetric_odd(k_work, spec.k_bits)
    return pack_kv_bytes(
        fmt,
        qk.codes,
        qv.codes,
        qk.scale_for(scale_mode),
        qv.scale_for(v_scale_mode),
    )


def decode_kv_pair(
    payload: bytes | bytearray | memoryview,
    fmt: KvCodecFormat,
    *,
    transform: SignFWHT128 | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Unpack, dequantize, and unrotate (if ``transform`` supplied) a (K, V) pair."""
    if transform is not None and type(transform) is not SignFWHT128:
        raise TypeError(
            f"transform must be SignFWHT128 or None, got {type(transform).__name__}"
        )
    rec = unpack_kv_bytes(fmt, payload)
    k_rec = tuple(rec.k_scale * float(u) for u in rec.k_levels)
    v_rec = tuple(rec.v_scale * float(u) for u in rec.v_levels)
    if transform is not None:
        return transform.inverse(k_rec), transform.inverse(v_rec)
    return k_rec, v_rec


# ---------------------------------------------------------------------------
# 4. Exact GQA KV-Cache VRAM & Bandwidth Regime Planner
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ModelKvConfig:
    """GQA model and GPU memory/bandwidth configuration for KV-cache planning.

    Defaults model Llama-3-8B on Tesla T4 using usable ECC-enabled GDDR6
    capacity (``15,095.1 MiB``, matching ``ARCHITECTURE.md`` and
    ``sm75_32k_dual_regime.py``, vs ``15,360.0 MiB`` reported). The default
    ``4,608 MiB`` W4A16 weight budget assumes quantized or offloaded
    ``embed_tokens`` + ``lm_head`` (vs ``~5,540 MiB`` with FP16
    ``embed_tokens`` + ``lm_head``).
    """

    model_name: str = "Llama-3-8B"
    num_layers: int = LLAMA3_8B_NUM_LAYERS
    num_kv_heads: int = LLAMA3_8B_NUM_KV_HEADS
    head_dim: int = LLAMA3_8B_HEAD_DIM
    weight_budget_mib: float = LLAMA3_8B_W4A16_WEIGHT_BUDGET_MIB
    runtime_overhead_mib: float = DEFAULT_RUNTIME_OVERHEAD_MIB
    vram_mib: float = TESLA_T4_USABLE_VRAM_MIB
    dram_bw_gb_s: float = TESLA_T4_PEAK_DRAM_BW_GB_S
    measured_copy_bw_gb_s: float = TESLA_T4_MEASURED_COPY_BW_GB_S
    weight_budget_note: str = LLAMA3_8B_W4A16_WEIGHT_BUDGET_NOTE

    def __post_init__(self) -> None:
        _require_exact_non_empty_str(self.model_name, "model_name")
        _require_exact_non_empty_str(self.weight_budget_note, "weight_budget_note")
        _require_positive_int(self.num_layers, "num_layers")
        _require_positive_int(self.num_kv_heads, "num_kv_heads")
        _require_positive_int(self.head_dim, "head_dim")
        weight_mib = _require_non_negative_float(
            self.weight_budget_mib, "weight_budget_mib"
        )
        runtime_mib = _require_non_negative_float(
            self.runtime_overhead_mib, "runtime_overhead_mib"
        )
        vram_mib = _require_positive_float(self.vram_mib, "vram_mib")
        dram_bw = _require_positive_float(self.dram_bw_gb_s, "dram_bw_gb_s")
        copy_bw = _require_positive_float(
            self.measured_copy_bw_gb_s, "measured_copy_bw_gb_s"
        )
        if copy_bw > dram_bw:
            raise ValueError(
                f"measured_copy_bw_gb_s ({copy_bw}) cannot exceed "
                f"dram_bw_gb_s ({dram_bw})"
            )
        if not math.isfinite(weight_mib + runtime_mib):
            raise ValueError(
                "weight_budget_mib + runtime_overhead_mib overflowed IEEE-754 binary64"
            )
        if not math.isfinite(weight_mib * float(BYTES_PER_MIB)):
            raise ValueError(
                f"weight_budget_mib ({weight_mib!r}) overflows byte conversion"
            )
        if not math.isfinite(runtime_mib * float(BYTES_PER_MIB)):
            raise ValueError(
                f"runtime_overhead_mib ({runtime_mib!r}) overflows byte conversion"
            )
        if not math.isfinite(vram_mib * float(BYTES_PER_MIB)):
            raise ValueError(f"vram_mib ({vram_mib!r}) overflows byte conversion")
        if not math.isfinite(dram_bw * 1e9) or (dram_bw * 1e9) <= 0.0:
            raise ValueError(
                f"dram_bw_gb_s ({dram_bw!r}) overflows or underflows bytes/s conversion"
            )
        if not math.isfinite(copy_bw * 1e9) or (copy_bw * 1e9) <= 0.0:
            raise ValueError(
                f"measured_copy_bw_gb_s ({copy_bw!r}) overflows or underflows "
                "bytes/s conversion"
            )

    @property
    def static_non_kv_mib(self) -> float:
        return self.weight_budget_mib + self.runtime_overhead_mib

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "static_non_kv_mib": self.static_non_kv_mib,
            "tesla_t4_usable_vram_mib": TESLA_T4_USABLE_VRAM_MIB,
            "tesla_t4_reported_vram_mib": TESLA_T4_REPORTED_VRAM_MIB,
        }


LLAMA3_8B_T4_CONFIG: Final[ModelKvConfig] = ModelKvConfig()


@dataclass(frozen=True, slots=True)
class KvRegimePlanRow:
    """Exact KV capacity and decode bandwidth-ceiling row for ``(fmt, L)``."""

    fmt: KvCodecFormat
    context_length: int
    bytes_per_kv_head: int
    bytes_per_token: int
    kv_bytes: int
    kv_mib: float
    kv_gib: float
    weight_budget_mib: float
    runtime_overhead_mib: float
    total_mib: float
    total_gib: float
    vram_mib: float
    vram_pct: float
    vram_pct_of_usable_t4: float
    vram_pct_of_reported_t4: float
    headroom_mib: float
    fits_target_vram: bool
    fits_16gb_t4: bool
    fits_reported_16gb_t4: bool
    compression_vs_fp16_x: float
    kv_bw_ceiling_tok_s: float
    total_bw_ceiling_tok_s: float
    measured_copy_total_bw_ceiling_tok_s: float

    def __post_init__(self) -> None:
        _require_exact_instance(self.fmt, KvCodecFormat, "fmt")
        _require_positive_int(self.context_length, "context_length")
        _require_positive_int(self.bytes_per_kv_head, "bytes_per_kv_head")
        _require_positive_int(self.bytes_per_token, "bytes_per_token")
        _require_positive_int(self.kv_bytes, "kv_bytes")
        _require_positive_float(self.kv_mib, "kv_mib")
        _require_positive_float(self.kv_gib, "kv_gib")
        _require_non_negative_float(self.weight_budget_mib, "weight_budget_mib")
        _require_non_negative_float(self.runtime_overhead_mib, "runtime_overhead_mib")
        _require_positive_float(self.total_mib, "total_mib")
        _require_positive_float(self.total_gib, "total_gib")
        _require_positive_float(self.vram_mib, "vram_mib")
        _require_positive_float(self.vram_pct, "vram_pct")
        _require_positive_float(self.vram_pct_of_usable_t4, "vram_pct_of_usable_t4")
        _require_positive_float(
            self.vram_pct_of_reported_t4, "vram_pct_of_reported_t4"
        )
        _require_finite_float(self.headroom_mib, "headroom_mib")
        _require_exact_bool(self.fits_target_vram, "fits_target_vram")
        _require_exact_bool(self.fits_16gb_t4, "fits_16gb_t4")
        _require_exact_bool(self.fits_reported_16gb_t4, "fits_reported_16gb_t4")
        _require_positive_float(self.compression_vs_fp16_x, "compression_vs_fp16_x")
        _require_positive_float(self.kv_bw_ceiling_tok_s, "kv_bw_ceiling_tok_s")
        _require_positive_float(self.total_bw_ceiling_tok_s, "total_bw_ceiling_tok_s")
        _require_positive_float(
            self.measured_copy_total_bw_ceiling_tok_s,
            "measured_copy_total_bw_ceiling_tok_s",
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fmt"] = self.fmt.value
        return data


@dataclass(frozen=True, slots=True)
class CodecCapacitySummary:
    """Per-codec byte footprint and maximum context capacity summary."""

    fmt: KvCodecFormat
    bytes_per_kv_head: int
    bytes_per_token: int
    compression_vs_fp16_x: float
    max_context_tokens_target_vram: int
    max_context_tokens_16gb_t4: int
    max_context_tokens_reported_16gb_t4: int
    highest_grid_context_fitting_target: int | None
    highest_grid_context_fitting_t4: int | None
    highest_grid_context_fitting_reported_t4: int | None

    def __post_init__(self) -> None:
        _require_exact_instance(self.fmt, KvCodecFormat, "fmt")
        _require_positive_int(self.bytes_per_kv_head, "bytes_per_kv_head")
        _require_positive_int(self.bytes_per_token, "bytes_per_token")
        _require_positive_float(self.compression_vs_fp16_x, "compression_vs_fp16_x")
        _require_non_negative_int(
            self.max_context_tokens_target_vram, "max_context_tokens_target_vram"
        )
        _require_non_negative_int(
            self.max_context_tokens_16gb_t4, "max_context_tokens_16gb_t4"
        )
        _require_non_negative_int(
            self.max_context_tokens_reported_16gb_t4,
            "max_context_tokens_reported_16gb_t4",
        )
        for label, val in (
            (
                "highest_grid_context_fitting_target",
                self.highest_grid_context_fitting_target,
            ),
            ("highest_grid_context_fitting_t4", self.highest_grid_context_fitting_t4),
            (
                "highest_grid_context_fitting_reported_t4",
                self.highest_grid_context_fitting_reported_t4,
            ),
        ):
            if val is not None:
                _require_positive_int(val, label)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fmt"] = self.fmt.value
        return data


def _compute_available_vram_bytes(config: ModelKvConfig) -> tuple[int, int, int]:
    available_target_mib = max(0.0, config.vram_mib - config.static_non_kv_mib)
    available_usable_t4_mib = max(
        0.0, TESLA_T4_USABLE_VRAM_MIB - config.static_non_kv_mib
    )
    available_reported_t4_mib = max(
        0.0, TESLA_T4_REPORTED_VRAM_MIB - config.static_non_kv_mib
    )
    try:
        available_target_bytes = math.floor(available_target_mib * float(BYTES_PER_MIB))
        available_usable_t4_bytes = math.floor(
            available_usable_t4_mib * float(BYTES_PER_MIB)
        )
        available_reported_t4_bytes = math.floor(
            available_reported_t4_mib * float(BYTES_PER_MIB)
        )
    except OverflowError as exc:
        raise ValueError(
            "Available VRAM byte budget overflowed IEEE-754 binary64"
        ) from exc
    return (
        available_target_bytes,
        available_usable_t4_bytes,
        available_reported_t4_bytes,
    )


def _build_codec_capacity_summary(
    fmt: KvCodecFormat,
    fmt_rows: Sequence[KvRegimePlanRow],
    available_target_bytes: int,
    available_usable_t4_bytes: int,
    available_reported_t4_bytes: int,
) -> CodecCapacitySummary:
    bpt = fmt_rows[0].bytes_per_token
    fitting_target = [r.context_length for r in fmt_rows if r.fits_target_vram]
    fitting_t4 = [r.context_length for r in fmt_rows if r.fits_16gb_t4]
    fitting_reported_t4 = [
        r.context_length for r in fmt_rows if r.fits_reported_16gb_t4
    ]
    return CodecCapacitySummary(
        fmt=fmt,
        bytes_per_kv_head=fmt_rows[0].bytes_per_kv_head,
        bytes_per_token=bpt,
        compression_vs_fp16_x=fmt_rows[0].compression_vs_fp16_x,
        max_context_tokens_target_vram=available_target_bytes // bpt,
        max_context_tokens_16gb_t4=available_usable_t4_bytes // bpt,
        max_context_tokens_reported_16gb_t4=available_reported_t4_bytes // bpt,
        highest_grid_context_fitting_target=(
            max(fitting_target) if fitting_target else None
        ),
        highest_grid_context_fitting_t4=max(fitting_t4) if fitting_t4 else None,
        highest_grid_context_fitting_reported_t4=(
            max(fitting_reported_t4) if fitting_reported_t4 else None
        ),
    )


def _select_recommended_codec(
    rows_for_ctx: Sequence[KvRegimePlanRow],
) -> str | None:
    candidates = [r for r in rows_for_ctx if r.fits_target_vram]
    if not candidates:
        return None
    best = max(candidates, key=lambda r: r.bytes_per_kv_head)
    return best.fmt.value


@dataclass(frozen=True, slots=True)
class KvRegimePlanReport:
    """Full GQA KV-cache VRAM and bandwidth regime plan across ``(format, L)``."""

    schema_version: str
    provenance: str
    config: ModelKvConfig
    context_lengths: tuple[int, ...]
    formats: tuple[KvCodecFormat, ...]
    codec_summaries: tuple[CodecCapacitySummary, ...]
    rows: tuple[KvRegimePlanRow, ...]
    recommended_by_context: Mapping[int, str | None]
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_exact_non_empty_str(self.schema_version, "schema_version")
        _require_exact_non_empty_str(self.provenance, "provenance")
        cfg = _require_exact_instance(self.config, ModelKvConfig, "config")
        raw_contexts = _require_exact_tuple(self.context_lengths, "context_lengths")
        if len(raw_contexts) == 0:
            raise ValueError("context_lengths must be a non-empty exact tuple")
        checked_contexts: list[int] = []
        for idx, ctx in enumerate(raw_contexts):
            checked_ctx = _require_positive_int(ctx, f"context_lengths[{idx}]")
            if checked_ctx > MAX_CONTEXT_LENGTH:
                raise ValueError(
                    f"context_lengths[{idx}] ({checked_ctx}) exceeds maximum "
                    f"supported uint64 length ({MAX_CONTEXT_LENGTH})"
                )
            checked_contexts.append(checked_ctx)
        if len(set(checked_contexts)) != len(checked_contexts):
            raise ValueError("context_lengths must not contain duplicate values")

        raw_formats = _require_exact_tuple(self.formats, "formats")
        if len(raw_formats) == 0:
            raise ValueError("formats must be a non-empty exact tuple")
        checked_formats: list[KvCodecFormat] = []
        for idx, fmt in enumerate(raw_formats):
            checked_formats.append(
                _require_exact_instance(fmt, KvCodecFormat, f"formats[{idx}]")
            )
        if len(set(checked_formats)) != len(checked_formats):
            raise ValueError("formats must not contain duplicate values")

        raw_rows = _require_exact_tuple(self.rows, "rows")
        expected_row_count = len(checked_formats) * len(checked_contexts)
        if len(raw_rows) != expected_row_count:
            raise ValueError(
                f"rows length ({len(raw_rows)}) != len(formats) * "
                f"len(context_lengths) ({expected_row_count})"
            )
        format_set = set(checked_formats)
        context_set = set(checked_contexts)
        row_by_pair: dict[tuple[KvCodecFormat, int], KvRegimePlanRow] = {}
        for idx, raw_row in enumerate(raw_rows):
            row = _require_exact_instance(raw_row, KvRegimePlanRow, f"rows[{idx}]")
            if row.fmt not in format_set:
                raise ValueError(f"rows[{idx}].fmt ({row.fmt.value!r}) not in formats")
            if row.context_length not in context_set:
                raise ValueError(
                    f"rows[{idx}].context_length ({row.context_length}) not in "
                    "context_lengths"
                )
            pair = (row.fmt, row.context_length)
            if pair in row_by_pair:
                raise ValueError(
                    f"Duplicate KV regime plan row for "
                    f"({row.fmt.value!r}, {row.context_length})"
                )
            expected_row = plan_kv_regime_row(cfg, row.fmt, row.context_length)
            if row != expected_row:
                raise ValueError(
                    f"rows[{idx}] ({row.fmt.value!r}, "
                    f"context_length={row.context_length}) does not match exact "
                    "recomputation from config"
                )
            row_by_pair[pair] = row

        raw_summaries = _require_exact_tuple(self.codec_summaries, "codec_summaries")
        if len(raw_summaries) != len(checked_formats):
            raise ValueError(
                f"codec_summaries length ({len(raw_summaries)}) != "
                f"len(formats) ({len(checked_formats)})"
            )
        (
            available_target_bytes,
            available_usable_t4_bytes,
            available_reported_t4_bytes,
        ) = _compute_available_vram_bytes(cfg)
        seen_summary_fmts: set[KvCodecFormat] = set()
        for idx, raw_summary in enumerate(raw_summaries):
            summary = _require_exact_instance(
                raw_summary, CodecCapacitySummary, f"codec_summaries[{idx}]"
            )
            if summary.fmt not in format_set:
                raise ValueError(
                    f"codec_summaries[{idx}].fmt ({summary.fmt.value!r}) not in formats"
                )
            if summary.fmt in seen_summary_fmts:
                raise ValueError(
                    f"Duplicate codec_summaries entry for {summary.fmt.value!r}"
                )
            seen_summary_fmts.add(summary.fmt)
            fmt_rows = [row_by_pair[(summary.fmt, ctx)] for ctx in checked_contexts]
            expected_summary = _build_codec_capacity_summary(
                summary.fmt,
                fmt_rows,
                available_target_bytes,
                available_usable_t4_bytes,
                available_reported_t4_bytes,
            )
            if summary != expected_summary:
                raise ValueError(
                    f"codec_summaries[{idx}] ({summary.fmt.value!r}) does not match "
                    "exact recomputation from config and rows"
                )

        raw_rec: object = self.recommended_by_context
        if type(raw_rec) not in (dict, MappingProxyType) or not isinstance(
            raw_rec, (dict, MappingProxyType)
        ):
            raise ValueError(
                "recommended_by_context must be an exact dict or MappingProxyType, "
                f"got {type(raw_rec).__name__}"
            )
        checked_rec: dict[int, str | None] = {}
        for ctx, rec in raw_rec.items():
            checked_ctx = _require_positive_int(ctx, "recommended_by_context key")
            if checked_ctx in checked_rec:
                raise ValueError(
                    f"Duplicate context key in recommended_by_context: {checked_ctx}"
                )
            checked_val = (
                None
                if rec is None
                else _require_exact_non_empty_str(
                    rec, f"recommended_by_context[{checked_ctx}]"
                )
            )
            try:
                lookup_val: object = raw_rec[checked_ctx]
            except KeyError as exc:
                raise ValueError(
                    f"recommended_by_context[{checked_ctx}] missing on direct lookup"
                ) from exc
            if type(lookup_val) is not type(checked_val) or lookup_val != checked_val:
                raise ValueError(
                    f"recommended_by_context[{checked_ctx}] lookup value disagrees "
                    "with items()"
                )
            checked_rec[checked_ctx] = checked_val
        if len(checked_rec) != len(raw_rec):
            raise ValueError(
                "recommended_by_context length does not match enumerated items"
            )
        if set(checked_rec.keys()) != context_set:
            raise ValueError(
                "recommended_by_context keys must exactly match context_lengths"
            )
        canonical_rec: dict[int, str | None] = {}
        for ctx in checked_contexts:
            ctx_rows = [row_by_pair[(fmt, ctx)] for fmt in checked_formats]
            expected_rec = _select_recommended_codec(ctx_rows)
            actual_rec = checked_rec[ctx]
            if actual_rec != expected_rec:
                raise ValueError(
                    f"Forged recommended_by_context[{ctx}]={actual_rec!r}; "
                    f"expected {expected_rec!r}"
                )
            canonical_rec[ctx] = actual_rec
        object.__setattr__(
            self, "recommended_by_context", MappingProxyType(canonical_rec)
        )
        raw_notes = _require_exact_tuple(self.notes, "notes")
        for idx, note in enumerate(raw_notes):
            _require_exact_non_empty_str(note, f"notes[{idx}]")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance,
            "config": self.config.as_dict(),
            "context_lengths": list(self.context_lengths),
            "formats": [f.value for f in self.formats],
            "codec_summaries": [s.as_dict() for s in self.codec_summaries],
            "rows": [r.as_dict() for r in self.rows],
            "recommended_by_context": {
                str(ctx): rec for ctx, rec in self.recommended_by_context.items()
            },
            "notes": list(self.notes),
        }


def plan_kv_regime_row(
    config: ModelKvConfig,
    fmt: KvCodecFormat,
    context_length: int,
) -> KvRegimePlanRow:
    """Compute exact VRAM footprint and theoretical decode bandwidth ceiling."""
    if type(config) is not ModelKvConfig or not isinstance(config, ModelKvConfig):
        raise TypeError(f"config must be ModelKvConfig, got {type(config).__name__}")
    ctx = _require_positive_int(context_length, "context_length")
    if ctx > MAX_CONTEXT_LENGTH:
        raise ValueError(
            f"context_length ({ctx}) exceeds maximum supported uint64 length "
            f"({MAX_CONTEXT_LENGTH})"
        )

    bytes_per_kv = codec_bytes_per_kv_head(fmt, config.head_dim)
    fp16_bytes_per_kv = codec_bytes_per_kv_head(KvCodecFormat.FP16, config.head_dim)
    bytes_per_token = config.num_layers * config.num_kv_heads * bytes_per_kv
    kv_bytes = ctx * bytes_per_token

    try:
        kv_bytes_f = float(kv_bytes)
        kv_mib = kv_bytes / float(BYTES_PER_MIB)
        kv_gib = kv_bytes / float(BYTES_PER_GIB)
        compression_vs_fp16_x = fp16_bytes_per_kv / float(bytes_per_kv)
    except OverflowError as exc:
        raise ValueError(
            f"KV capacity arithmetic overflowed IEEE-754 binary64 for "
            f"fmt={fmt.value}, context_length={ctx}"
        ) from exc

    total_mib = config.weight_budget_mib + config.runtime_overhead_mib + kv_mib
    total_gib = total_mib / 1024.0
    vram_pct = (total_mib / config.vram_mib) * 100.0
    vram_pct_usable = (total_mib / TESLA_T4_USABLE_VRAM_MIB) * 100.0
    vram_pct_reported = (total_mib / TESLA_T4_REPORTED_VRAM_MIB) * 100.0
    headroom_mib = config.vram_mib - total_mib

    weight_bytes = config.weight_budget_mib * float(BYTES_PER_MIB)
    total_stream_bytes = weight_bytes + kv_bytes_f
    if (
        not math.isfinite(kv_bytes_f)
        or kv_bytes_f <= 0.0
        or not math.isfinite(weight_bytes)
        or not math.isfinite(total_stream_bytes)
        or total_stream_bytes <= 0.0
    ):
        raise ValueError(
            f"Byte stream size overflowed or became invalid for "
            f"fmt={fmt.value}, context_length={ctx}"
        )

    kv_bw_ceiling = (config.dram_bw_gb_s * 1e9) / kv_bytes_f
    total_bw_ceiling = (config.dram_bw_gb_s * 1e9) / total_stream_bytes
    copy_bw_ceiling = (config.measured_copy_bw_gb_s * 1e9) / total_stream_bytes
    if (
        not math.isfinite(kv_bw_ceiling)
        or kv_bw_ceiling <= 0.0
        or not math.isfinite(total_bw_ceiling)
        or total_bw_ceiling <= 0.0
        or not math.isfinite(copy_bw_ceiling)
        or copy_bw_ceiling <= 0.0
    ):
        raise ValueError(
            "Bandwidth ceiling overflowed or underflowed to zero "
            f"(kv_bw={kv_bw_ceiling!r}, total_bw={total_bw_ceiling!r}, "
            f"copy_bw={copy_bw_ceiling!r})"
        )

    row = KvRegimePlanRow(
        fmt=fmt,
        context_length=ctx,
        bytes_per_kv_head=bytes_per_kv,
        bytes_per_token=bytes_per_token,
        kv_bytes=kv_bytes,
        kv_mib=kv_mib,
        kv_gib=kv_gib,
        weight_budget_mib=config.weight_budget_mib,
        runtime_overhead_mib=config.runtime_overhead_mib,
        total_mib=total_mib,
        total_gib=total_gib,
        vram_mib=config.vram_mib,
        vram_pct=vram_pct,
        vram_pct_of_usable_t4=vram_pct_usable,
        vram_pct_of_reported_t4=vram_pct_reported,
        headroom_mib=headroom_mib,
        fits_target_vram=total_mib <= config.vram_mib,
        fits_16gb_t4=total_mib <= TESLA_T4_USABLE_VRAM_MIB,
        fits_reported_16gb_t4=total_mib <= TESLA_T4_REPORTED_VRAM_MIB,
        compression_vs_fp16_x=compression_vs_fp16_x,
        kv_bw_ceiling_tok_s=kv_bw_ceiling,
        total_bw_ceiling_tok_s=total_bw_ceiling,
        measured_copy_total_bw_ceiling_tok_s=copy_bw_ceiling,
    )
    _check_finite_recursive(row.as_dict(), f"KvRegimePlanRow({fmt.value},{ctx})")
    return row


def build_kv_regime_plan(
    config: ModelKvConfig = LLAMA3_8B_T4_CONFIG,
    *,
    context_lengths: Sequence[int] = DEFAULT_CONTEXT_LENGTHS,
    formats: Sequence[KvCodecFormat] | None = None,
) -> KvRegimePlanReport:
    """Build a complete GQA KV-cache VRAM & bandwidth plan across formats and lengths."""
    if type(config) is not ModelKvConfig or not isinstance(config, ModelKvConfig):
        raise TypeError(f"config must be ModelKvConfig, got {type(config).__name__}")
    if (
        isinstance(context_lengths, (str, bytes, bytearray))
        or len(context_lengths) == 0
    ):
        raise ValueError(
            "context_lengths must be a non-empty sequence of positive integers"
        )
    checked_contexts = tuple(
        _require_positive_int(c, f"context_lengths[{i}]")
        for i, c in enumerate(context_lengths)
    )
    for i, c in enumerate(checked_contexts):
        if c > MAX_CONTEXT_LENGTH:
            raise ValueError(
                f"context_lengths[{i}] ({c}) exceeds maximum supported uint64 "
                f"length ({MAX_CONTEXT_LENGTH})"
            )
    if len(set(checked_contexts)) != len(checked_contexts):
        raise ValueError("context_lengths must not contain duplicate values")

    active_formats: tuple[KvCodecFormat, ...]
    if formats is None:
        active_formats = ALL_PLANNER_KV_FORMATS
    else:
        if len(formats) == 0:
            raise ValueError("formats must be non-empty when specified")
        seen: set[KvCodecFormat] = set()
        validated_fmts: list[KvCodecFormat] = []
        for fmt in formats:
            get_codec_layout(fmt)
            if fmt in seen:
                raise ValueError(f"Duplicate format in formats: {fmt.value}")
            seen.add(fmt)
            validated_fmts.append(fmt)
        active_formats = tuple(validated_fmts)

    rows: list[KvRegimePlanRow] = []
    summaries: list[CodecCapacitySummary] = []

    (
        available_target_bytes,
        available_usable_t4_bytes,
        available_reported_t4_bytes,
    ) = _compute_available_vram_bytes(config)

    rows_by_ctx: dict[int, list[KvRegimePlanRow]] = {
        ctx: [] for ctx in checked_contexts
    }

    for fmt in active_formats:
        fmt_rows = [plan_kv_regime_row(config, fmt, ctx) for ctx in checked_contexts]
        rows.extend(fmt_rows)
        for row in fmt_rows:
            rows_by_ctx[row.context_length].append(row)

        summaries.append(
            _build_codec_capacity_summary(
                fmt,
                fmt_rows,
                available_target_bytes,
                available_usable_t4_bytes,
                available_reported_t4_bytes,
            )
        )

    # Highest-fidelity codec fitting target VRAM at each context length
    # (ranked by bytes_per_kv_head descending; byte-size ties such as
    # k2v3/k3v2 resolve to whichever comes first in ``active_formats``).
    recommended: dict[int, str | None] = {
        ctx: _select_recommended_codec(rows_by_ctx[ctx]) for ctx in checked_contexts
    }

    notes: tuple[str, ...] = (
        config.weight_budget_note,
        (
            f"Tesla T4 default --vram-mib and fits_16gb_t4 judge against usable "
            f"{TESLA_T4_USABLE_VRAM_MIB:.1f} MiB VRAM (matching ARCHITECTURE.md and "
            f"sm75_32k_dual_regime.py); fits_reported_16gb_t4 judges against "
            f"{TESLA_T4_REPORTED_VRAM_MIB:.1f} MiB reported VRAM."
        ),
    )

    if {KvCodecFormat.K2V3, KvCodecFormat.K3V2} <= set(active_formats):
        tradeoff_note = (
            "k2v3 and k3v2 are byte-identical in size (84 B/kv at D=128). k3v2 "
            "favours key precision, k2v3 value precision; neither dominates end "
            "to end, and equal-size ties in recommended_by_context follow "
            "format order."
        )
        notes += (tradeoff_note,)

    report = KvRegimePlanReport(
        schema_version="boylenet.turing.sm75_unbiased_kv_codec_planner.v1",
        provenance="analytical_sm75_model",
        config=config,
        context_lengths=checked_contexts,
        formats=active_formats,
        codec_summaries=tuple(summaries),
        rows=tuple(rows),
        recommended_by_context=recommended,
        notes=notes,
    )
    _check_finite_recursive(report.as_dict(), "KvRegimePlanReport")
    return report


# ---------------------------------------------------------------------------
# 5. Fail-closed Codec Self-Test Suite
# ---------------------------------------------------------------------------
def run_codec_selftest(*, seed: int = DEFAULT_SIGN_SEED) -> dict[str, Any]:
    """Run exhaustive fail-closed self-tests across transform, quantizers, and codecs."""
    checked_seed = _require_uint64(seed, "seed")
    transform = SignFWHT128(seed=checked_seed)
    fwht_report = transform.verify_properties(tol=1e-12)
    if not fwht_report.all_passed:
        raise RuntimeError(f"SignFWHT128 proof failed: {fwht_report.as_dict()}")

    state = checked_seed ^ 0x123456789ABCDEF0
    state, test_vec = _deterministic_gaussian_vector(HEAD_DIM_128, state)
    rotated_vec = transform.forward(test_vec)

    quantizer_checks: dict[str, Any] = {}
    needle_checks: dict[str, Any] = {}
    for bits in SUPPORTED_QUANT_BITS:
        qv = quantize_symmetric_odd(rotated_vec, bits)
        if qv.scales.ip_self_ip_rel_err > 1e-12:
            raise RuntimeError(
                f"{bits}-bit Unbiased-IP self inner-product identity failed: "
                f"rel_err={qv.scales.ip_self_ip_rel_err}"
            )
        if qv.scales.s_ip < qv.scales.s_l2:
            raise RuntimeError(
                f"{bits}-bit invariant violated: s_ip ({qv.scales.s_ip}) < "
                f"s_l2 ({qv.scales.s_l2})"
            )
        quantizer_checks[f"{bits}bit"] = {
            "bits": bits,
            "grid_levels": len(symmetric_odd_grid(bits)),
            "cos_sq_theta": qv.scales.cos_sq_theta,
            "s_l2": qv.scales.s_l2,
            "s_ip": qv.scales.s_ip,
            "l2_self_ip_rel_bias": qv.scales.l2_self_ip_rel_bias,
            "ip_self_ip_rel_err": qv.scales.ip_self_ip_rel_err,
        }
        needle = evaluate_needle_softmax_accuracy(bits, seed=checked_seed)
        needle_logit_tol = 1e-11
        if abs(needle.ip_needle_logit - needle.ref_needle_logit) > needle_logit_tol:
            raise RuntimeError(
                f"{bits}-bit Unbiased-IP needle logit mismatch: "
                f"ip={needle.ip_needle_logit!r}, ref={needle.ref_needle_logit!r}"
            )
        if not (needle.l2_needle_logit < needle.ref_needle_logit):
            raise RuntimeError(
                f"{bits}-bit L2-MMSE needle shrinkage theorem violated: "
                f"l2={needle.l2_needle_logit!r} >= ref={needle.ref_needle_logit!r}"
            )
        # Strict single-sample L1 gating applies at low bit-widths (bits <= 2)
        # where L2 shrinkage strictly dominates distractor noise; higher bit-widths
        # remain reported without failing on single-draw distractor variance.
        if bits <= 2 and not needle.ip_improves_l1:
            raise RuntimeError(
                f"{bits}-bit Unbiased-IP failed to improve needle softmax L1 error "
                f"(ip={needle.ip_softmax_l1_error}, l2={needle.l2_softmax_l1_error})"
            )
        needle_checks[f"{bits}bit"] = needle.as_dict()

    codec_checks: dict[str, Any] = {}
    for fmt in QUANTIZED_KV_FORMATS:
        spec = get_codec_layout(fmt)
        k_mask = (1 << spec.k_bits) - 1
        v_mask = (1 << spec.v_bits) - 1
        k_codes = tuple(((i * 7 + 3) & k_mask) for i in range(HEAD_DIM_128))
        v_codes = tuple(((i * 11 + 5) & v_mask) for i in range(HEAD_DIM_128))
        k_scale = 0.375
        v_scale = 1.625

        words = pack_kv_words(fmt, k_codes, v_codes, k_scale, v_scale)
        payload = pack_kv_bytes(fmt, k_codes, v_codes, k_scale, v_scale)
        if len(words) != spec.total_words or len(payload) != spec.bytes_per_kv:
            raise RuntimeError(
                f"{fmt.value} size mismatch: words={len(words)}/{spec.total_words}, "
                f"bytes={len(payload)}/{spec.bytes_per_kv}"
            )
        rec = unpack_kv_bytes(fmt, payload)
        if rec.k_codes != k_codes or rec.v_codes != v_codes:
            raise RuntimeError(f"{fmt.value} integer pack->unpack round-trip mismatch")
        if rec.k_scale != k_scale or rec.v_scale != v_scale:
            raise RuntimeError(f"{fmt.value} exact binary scale round-trip mismatch")
        codec_checks[fmt.value] = {
            "bytes_per_kv": spec.bytes_per_kv,
            "total_words": spec.total_words,
            "k_plane_bits": list(spec.k_plane_bits),
            "v_plane_bits": list(spec.v_plane_bits),
            "scale_dtype": spec.scale_dtype,
            "roundtrip_exact": True,
        }

    result: dict[str, Any] = {
        "schema_version": "boylenet.turing.sm75_unbiased_kv_codec_selftest.v1",
        "provenance": "analytical_sm75_model",
        "seed": checked_seed,
        "sign_fwht128": fwht_report.as_dict(),
        "quantizers": quantizer_checks,
        "needle_softmax": needle_checks,
        "bitplane_codecs": codec_checks,
        "all_passed": True,
    }
    _check_finite_recursive(result, "selftest")
    return result


# ---------------------------------------------------------------------------
# 6. Markdown Formatting & Fail-Closed CLI
# ---------------------------------------------------------------------------
def _format_plan_markdown(plan: KvRegimePlanReport) -> str:
    cfg = plan.config
    custom_target = not math.isclose(
        cfg.vram_mib, TESLA_T4_USABLE_VRAM_MIB, rel_tol=0.0, abs_tol=1e-9
    )
    lines: list[str] = [
        f"# Turing (`sm_75`) GQA KV-Cache VRAM & Bandwidth Plan — {cfg.model_name}",
        "",
        (
            f"- **Model:** `{cfg.num_layers}L`, `{cfg.num_kv_heads}` KV heads, "
            f"`D={cfg.head_dim}`, W4A16 weights `{cfg.weight_budget_mib:.1f} MiB` + "
            f"runtime `{cfg.runtime_overhead_mib:.1f} MiB` = `{cfg.static_non_kv_mib:.1f} MiB`"
        ),
        (
            f"- **Target GPU:** `{cfg.vram_mib:.1f} MiB` (`{cfg.vram_mib / 1024.0:.2f} GiB`), "
            f"peak DRAM `{cfg.dram_bw_gb_s:.1f} GB/s`, "
            f"measured copy `{cfg.measured_copy_bw_gb_s:.2f} GB/s` "
            f"(Tesla T4 ceiling: `{TESLA_T4_USABLE_VRAM_MIB:.1f} MiB` usable / "
            f"`{TESLA_T4_REPORTED_VRAM_MIB:.1f} MiB` reported)"
        ),
        f"- **Weight Budget Note:** {cfg.weight_budget_note}",
        "",
    ]
    if custom_target:
        lines.extend(
            [
                "| Format | B/kv | B/tok | L | KV GiB | Total MiB | VRAM % | Fits Target | Fits T4 (Usable) | Peak BW (tok/s) |",
                "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|",
            ]
        )
        for r in plan.rows:
            lines.append(
                f"| `{r.fmt.value}` | `{r.bytes_per_kv_head}` | `{r.bytes_per_token}` | "
                f"`{r.context_length}` | `{r.kv_gib:.3f}` | `{r.total_mib:.1f}` | "
                f"`{r.vram_pct:.2f}%` | `{r.fits_target_vram}` | `{r.fits_16gb_t4}` | "
                f"`{r.total_bw_ceiling_tok_s:.2f}` |"
            )
    else:
        lines.extend(
            [
                "| Format | B/kv | B/tok | L | KV GiB | Total MiB | VRAM % | Fits T4 (Usable) | Peak BW (tok/s) |",
                "|---|---:|---:|---:|---:|---:|---:|:---:|---:|",
            ]
        )
        for r in plan.rows:
            lines.append(
                f"| `{r.fmt.value}` | `{r.bytes_per_kv_head}` | `{r.bytes_per_token}` | "
                f"`{r.context_length}` | `{r.kv_gib:.3f}` | `{r.total_mib:.1f}` | "
                f"`{r.vram_pct:.2f}%` | `{r.fits_16gb_t4}` | `{r.total_bw_ceiling_tok_s:.2f}` |"
            )
    return "\n".join(lines) + "\n"


def _format_selftest_markdown(selftest: Mapping[str, Any]) -> str:
    fw = selftest["sign_fwht128"]
    lines: list[str] = [
        "# Turing (`sm_75`) Unbiased KV Codec Self-Test",
        "",
        (
            f"- **SignFWHT128 (seed={selftest['seed']}):** "
            f"`max_involution_err={fw['max_involution_abs_err']:.2e}`, "
            f"`max_ortho_err={fw['max_orthogonality_err']:.2e}`, "
            f"`spike_kurtosis={fw['spike_kurtosis_before']:.1f}->{fw['spike_kurtosis_after']:.1f}`"
        ),
        "",
        "| Bits | cos^2(theta) | L2 Rel Bias | IP Rel Err | Needle L2 L1 | Needle IP L1 | Improves |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for bits in SUPPORTED_QUANT_BITS:
        key = f"{bits}bit"
        q = selftest["quantizers"][key]
        n = selftest["needle_softmax"][key]
        lines.append(
            f"| `{bits}` | `{q['cos_sq_theta']:.5f}` | `{q['l2_self_ip_rel_bias']:+.5f}` | "
            f"`{q['ip_self_ip_rel_err']:.2e}` | `{n['l2_softmax_l1_error']:.5f}` | "
            f"`{n['ip_softmax_l1_error']:.5f}` | `{n['ip_improves_l1']}` |"
        )
    lines.append("")
    lines.append(
        "SM75-UNBIASED-KV-CODEC-SELFTEST-PASS: "
        f"formats={len(selftest['bitplane_codecs'])} "
        f"quantizers={len(selftest['quantizers'])} "
        f"fwht_basis={fw['basis_vectors_checked']}"
    )
    return "\n".join(lines) + "\n"


def _parse_context_lengths_csv(raw: str) -> tuple[int, ...]:
    if not raw or not raw.strip():
        raise ValueError(
            "--context-lengths must be a non-empty comma-separated integer list"
        )
    parts = [p.strip() for p in raw.split(",")]
    values: list[int] = []
    for idx, part in enumerate(parts):
        if not part:
            raise ValueError(f"Empty element at position {idx} in --context-lengths")
        try:
            parsed = int(part, 10)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {part!r} in --context-lengths") from exc
        if parsed <= 0:
            raise ValueError(
                f"--context-lengths entries must be positive, got {parsed}"
            )
        if parsed > MAX_CONTEXT_LENGTH:
            raise ValueError(
                f"--context-lengths entry {parsed} exceeds maximum supported "
                f"uint64 length ({MAX_CONTEXT_LENGTH})"
            )
        values.append(parsed)
    if len(set(values)) != len(values):
        raise ValueError("--context-lengths must not contain duplicates")
    return tuple(values)


def _emit_cli_error(message: str) -> None:
    try:
        sys.stderr.write(f"error: {message}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _safe_write_stdout(
    text: str,
    *,
    nonblock_timeout_s: float = DEFAULT_NONBLOCK_STDOUT_TIMEOUT_S,
) -> int:
    """Write ``text`` to stdout safely under ``O_NONBLOCK``, ``/dev/full``, and ``EPIPE``.

    When ``sys.stdout`` is backed by a real OS file descriptor, writes raw
    encoded bytes via ``os.write`` + ``select.select`` so partial non-blocking
    writes complete without truncating JSON and ``ENOSPC`` (``/dev/full``)
    fails closed with exit code 2 without leaving buffered bytes that trigger
    shutdown tracebacks. ``BrokenPipeError`` / ``EPIPE`` exits 0 cleanly.
    """
    fd: int | None = None
    try:
        cand = sys.stdout.fileno()
        if isinstance(cand, int) and cand >= 0:
            fd = cand
    except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
        fd = None

    if fd is not None:
        try:
            sys.stdout.flush()
        except BrokenPipeError:
            return 0
        except OSError as exc:
            if exc.errno == errno.EPIPE:
                return 0
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                _emit_cli_error(f"stdout flush failed: {exc}")
                return 2

        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        errors = getattr(sys.stdout, "errors", None) or "strict"
        try:
            payload = text.encode(encoding, errors=errors)
        except UnicodeEncodeError as exc:
            _emit_cli_error(f"stdout encoding failed ({encoding}): {exc}")
            return 2
        view = memoryview(payload)
        total_written = 0
        total_len = len(view)
        deadline: float | None = None

        while total_written < total_len:
            try:
                written = os.write(fd, view[total_written:])
            except InterruptedError:
                continue
            except BrokenPipeError:
                return 0
            except OSError as exc:
                if exc.errno == errno.EPIPE:
                    return 0
                if isinstance(exc, BlockingIOError) or exc.errno in (
                    errno.EAGAIN,
                    errno.EWOULDBLOCK,
                ):
                    now = time.monotonic()
                    if deadline is None:
                        deadline = now + nonblock_timeout_s
                    remaining = deadline - now
                    if remaining <= 0.0:
                        _emit_cli_error(
                            f"stdout write timed out after {nonblock_timeout_s:.1f}s "
                            f"under O_NONBLOCK ({total_written}/{total_len} bytes written)"
                        )
                        return 2
                    try:
                        _, writable, _ = select.select([], [fd], [], remaining)
                    except InterruptedError:
                        continue
                    except (OSError, ValueError) as sel_exc:
                        if (
                            isinstance(sel_exc, OSError)
                            and sel_exc.errno == errno.EPIPE
                        ):
                            return 0
                        _emit_cli_error(
                            f"stdout wait failed under O_NONBLOCK: {sel_exc}"
                        )
                        return 2
                    if not writable:
                        _emit_cli_error(
                            f"stdout write timed out after {nonblock_timeout_s:.1f}s "
                            f"under O_NONBLOCK ({total_written}/{total_len} bytes written)"
                        )
                        return 2
                    continue
                _emit_cli_error(f"stdout write failed: {exc}")
                return 2
            if written <= 0:
                _emit_cli_error(
                    f"stdout short/zero write ({total_written}/{total_len} bytes written)"
                )
                return 2
            total_written += written
            deadline = None
        return 0

    pos = 0
    text_len = len(text)
    while pos < text_len:
        try:
            written_chars = sys.stdout.write(text[pos:])
        except BrokenPipeError:
            try:
                sys.stdout.close()
            except OSError:
                pass
            return 0
        except BlockingIOError as exc:
            chars = getattr(exc, "characters_written", 0)
            if isinstance(chars, int) and chars > 0:
                pos += chars
                continue
            _emit_cli_error(f"stdout write blocked on non-fd stream: {exc}")
            return 2
        except OSError as exc:
            if exc.errno == errno.EPIPE:
                return 0
            _emit_cli_error(f"stdout write failed: {exc}")
            return 2
        if not isinstance(written_chars, int) or written_chars <= 0:
            _emit_cli_error(
                f"stdout short/zero write ({pos}/{text_len} characters written)"
            )
            return 2
        pos += written_chars

    try:
        sys.stdout.flush()
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except OSError:
            pass
        return 0
    except OSError as exc:
        if exc.errno == errno.EPIPE:
            return 0
        _emit_cli_error(f"stdout flush failed: {exc}")
        return 2
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Turing (sm_75) SignFWHT128 Unbiased Inner-Product KV-Cache Codec "
            "& 32K-1M GQA VRAM/Bandwidth Regime Planner"
        )
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Emit the GQA KV-cache VRAM and GDDR6 bandwidth regime plan",
    )
    parser.add_argument(
        "--codec-selftest",
        action="store_true",
        help="Run fail-closed SignFWHT128, Unbiased-IP, needle-softmax, and bitplane codec self-tests",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict RFC 8259 JSON instead of Markdown summary output",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=LLAMA3_8B_T4_CONFIG.model_name,
        help="Model label for planner output (default: Llama-3-8B)",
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
        help="Attention head dimension (default: 128; multiple of 32 for bitplane codecs)",
    )
    parser.add_argument(
        "--weight-budget-mib",
        type=float,
        default=LLAMA3_8B_W4A16_WEIGHT_BUDGET_MIB,
        help=(
            "Static model weight budget in MiB (default: 4608.0 for W4A16 "
            "Llama-3-8B assuming quantized or offloaded embed_tokens + lm_head; "
            "~5540 MiB with FP16 embed_tokens + lm_head)"
        ),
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
        help=(
            "Target GPU VRAM budget in MiB (default: 15095.1 usable Tesla T4 "
            "VRAM matching ARCHITECTURE.md; 15360.0 MiB reported)"
        ),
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
        help=(
            "Measured sustained GPU copy bandwidth in GB/s (default: 241.54 on "
            "Tesla T4; if omitted and --dram-bw-gb-s < 241.54, scaled "
            "proportionally by 241.54/320.0 so it never exceeds --dram-bw-gb-s)"
        ),
    )
    parser.add_argument(
        "--context-lengths",
        type=str,
        default=",".join(str(c) for c in DEFAULT_CONTEXT_LENGTHS),
        help="Comma-separated positive context lengths (default: 32K..1M)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SIGN_SEED,
        help="Deterministic uint64 seed for SignFWHT128 self-test (default: 42)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.plan and not args.codec_selftest:
        parser.error("At least one of --plan or --codec-selftest is required")

    try:
        checked_seed = _require_uint64(args.seed, "seed")
        contexts = _parse_context_lengths_csv(args.context_lengths)
        dram_bw_gb_s = _require_positive_float(args.dram_bw_gb_s, "dram_bw_gb_s")
        if args.measured_copy_bw_gb_s is not None:
            measured_copy_bw_gb_s = _require_positive_float(
                args.measured_copy_bw_gb_s, "measured_copy_bw_gb_s"
            )
        elif dram_bw_gb_s < TESLA_T4_MEASURED_COPY_BW_GB_S:
            measured_copy_bw_gb_s = dram_bw_gb_s * TESLA_T4_COPY_TO_PEAK_BW_RATIO
        else:
            measured_copy_bw_gb_s = TESLA_T4_MEASURED_COPY_BW_GB_S

        config = ModelKvConfig(
            model_name=args.model_name,
            num_layers=args.num_layers,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            weight_budget_mib=args.weight_budget_mib,
            runtime_overhead_mib=args.runtime_overhead_mib,
            vram_mib=args.vram_mib,
            dram_bw_gb_s=dram_bw_gb_s,
            measured_copy_bw_gb_s=measured_copy_bw_gb_s,
        )
        plan_report = (
            build_kv_regime_plan(config, context_lengths=contexts)
            if args.plan
            else None
        )
        selftest_report = (
            run_codec_selftest(seed=checked_seed) if args.codec_selftest else None
        )

        if args.json:
            payload: dict[str, Any]
            if plan_report is not None and selftest_report is not None:
                payload = {
                    "schema_version": "boylenet.turing.sm75_unbiased_kv_codec_combined.v1",
                    "plan": plan_report.as_dict(),
                    "codec_selftest": selftest_report,
                }
            elif plan_report is not None:
                payload = plan_report.as_dict()
            elif selftest_report is not None:
                payload = selftest_report
            else:
                parser.error("No output mode selected")
            _check_finite_recursive(payload, "cli_json")
            output_text = (
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        else:
            chunks: list[str] = []
            if selftest_report is not None:
                chunks.append(_format_selftest_markdown(selftest_report))
            if plan_report is not None:
                chunks.append(_format_plan_markdown(plan_report))
            output_text = "\n".join(chunks)
    except (ValueError, RuntimeError) as exc:
        _emit_cli_error(str(exc))
        return 2

    return _safe_write_stdout(output_text)


if __name__ == "__main__":
    raise SystemExit(main())
