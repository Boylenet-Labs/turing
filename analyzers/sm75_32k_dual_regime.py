#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turing (sm_75) 32K Dual-Regime Occupancy, XOR-Swizzle Bank-Conflict Prover &
Regime-Switch Analyzer.

Pure Python standard-library, strictly typed, zero-GPU-required analytical
verifier covering five coupled Turing (Compute Capability 7.5) microarchitectural
properties:

1. Exact 64 KiB shared-memory and 65,536-register occupancy modeling on sm_75
   (4 warp schedulers/SM, 256-byte SMEM granularity, 256-reg/warp allocation
   granularity, 48 KiB static / 64 KiB opt-in per-CTA ceilings), cross-checked
   against ``benchmarks/receipts/p0c_occupancy_ptxas.json``.
2. Exhaustive 32-lane warp bank-conflict prover for the involutive XOR swizzle
   ``phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)`` across 16-byte ``STS.128``
   stores (stride-1 contiguous, E35 stride-2 INT8->FP16 unpack, half-split,
   and 4-quarter layouts) and ``ldmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans]``,
   paired with positive controls (unswizzled 8-way / 2-way conflicts and simple
   row-XOR 2-way / 4-way conflicts).
3. Exhaustive bit-exact IEEE-754 binary16 ``0x6400`` magic-bias unpack proofs
   for all 256 signed INT8 values ``[-128, 127]`` (E35) and all 16 unsigned
   4-bit nibbles ``[0, 15] -> [-8, 7]`` (E28/E29).
4. Multi-token KV re-read amplification model comparing per-(token, Q-head)
   SIMT, per-token GQA-grouped SIMT, GQA-grouped M-shared ``m16n8k8`` Tensor
   Core INT8-KV (``BMG=16``), and single-pass GQA-grouped shared-FP16
   (``BM=64``) at 32K context.
5. Verified analytical crossover boundary between E35 (``BMG=16`` 2x-occupancy
   INT8-KV) and single-pass shared-FP16 attention evaluated on a dense integer
   ``M = 1..16`` grid (exact byte parity and equal-BW loss at ``M = 5``,
   window ``(4, 5)``; under an optimistic 2x-occ E35 BW-efficiency edge
   ``0.85/0.80``, dense loss at ``M = 9`` / window ``(8, 9)`` and powers-of-two
   window ``(8, 16)``) plus dual-regime linear/attention dispatch policy.

Provenance discipline:
- Hardware ceiling constants and ``p0c_occupancy_ptxas.json`` cross-checks are
  grounded in checked-in receipts.
- E35 occupancy, swizzle, unpack, and crossover metrics are first-principles
  analytical proofs (explicitly tagged ``analytical_sm75_model``; no unrun
  silicon latency receipt is fabricated).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Final, TypeGuard

# ---------------------------------------------------------------------------
# Turing (sm_75) architectural constants (Compute Capability 7.5)
# ---------------------------------------------------------------------------
SM75_WARP_SIZE: Final[int] = 32
SM75_SCHEDULERS_PER_SM: Final[int] = 4
SM75_MAX_WARPS_PER_SM: Final[int] = 32
SM75_MAX_THREADS_PER_SM: Final[int] = 1024
SM75_MAX_THREADS_PER_BLOCK: Final[int] = 1024
SM75_MAX_BLOCKS_PER_SM: Final[int] = 16

SM75_MAX_REGS_PER_SM: Final[int] = 65_536
SM75_MAX_REGS_PER_SUBPARTITION: Final[int] = 16_384
SM75_MAX_REGS_PER_BLOCK: Final[int] = 65_536
SM75_MAX_REGS_PER_THREAD: Final[int] = 255
SM75_REG_ALLOC_UNIT_PER_WARP: Final[int] = 256
SM75_REG_ROUNDING_PER_THREAD: Final[int] = (
    SM75_REG_ALLOC_UNIT_PER_WARP // SM75_WARP_SIZE
)

SM75_MAX_SMEM_PER_SM_BYTES: Final[int] = 65_536
SM75_MIN_SMEM_CARVEOUT_BYTES: Final[int] = 32_768
SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES: Final[int] = 49_152
SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES: Final[int] = 65_536
SM75_SMEM_GRANULARITY_BYTES: Final[int] = 256
SM75_SMEM_NUM_BANKS: Final[int] = 32
SM75_SMEM_BANK_WIDTH_BYTES: Final[int] = 4
SM75_CHUNK16_BYTES: Final[int] = 16
SM75_CHUNK16_BANKS: Final[int] = SM75_CHUNK16_BYTES // SM75_SMEM_BANK_WIDTH_BYTES
SM75_BANK_GROUPS_16B: Final[int] = SM75_SMEM_NUM_BANKS // SM75_CHUNK16_BANKS
SM75_FULL_XOR_MAX_ROW_CHUNKS16: Final[int] = SM75_BANK_GROUPS_16B * SM75_BANK_GROUPS_16B

DEFAULT_DENSE_M_GRID: Final[tuple[int, ...]] = tuple(range(1, 17))

SM75_MMA_M: Final[int] = 16
SM75_MMA_N: Final[int] = 8
SM75_MMA_K: Final[int] = 8

ALLOWED_CARVEOUTS_BYTES: Final[frozenset[int]] = frozenset(
    {SM75_MIN_SMEM_CARVEOUT_BYTES, SM75_MAX_SMEM_PER_SM_BYTES}
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant in receipt: {token!r}")


def _is_exact_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _require_exact_int(value: object, field_name: str) -> int:
    if not _is_exact_int(value):
        raise ValueError(
            f"{field_name} must be an exact integer, "
            f"got {type(value).__name__}: {value!r}"
        )
    return value


def _require_receipt_int(attrs: Mapping[str, Any], key: str, context: str) -> int:
    if key not in attrs:
        raise ValueError(
            f"Receipt entry {context} missing required integer field {key!r}"
        )
    return _require_exact_int(attrs[key], f"Receipt entry {context}.{key}")


def _require_receipt_number(attrs: Mapping[str, Any], key: str, context: str) -> float:
    if key not in attrs:
        raise ValueError(
            f"Receipt entry {context} missing required numeric field {key!r}"
        )
    val = attrs[key]
    if not _is_finite_real_number(val):
        raise ValueError(
            f"Receipt entry {context}.{key} must be a finite number, "
            f"got {type(val).__name__}: {val!r}"
        )
    return float(val)


def _ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"Divisor must be positive, got {b}")
    return (a + b - 1) // b


def _round_up(value: int, granularity: int) -> int:
    if value < 0:
        raise ValueError(f"Value must be non-negative, got {value}")
    if value == 0:
        return 0
    return _ceil_div(value, granularity) * granularity


# ---------------------------------------------------------------------------
# Hardware profiles & enums
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TuringHardwareProfile:
    """Public hardware specification for a Turing (sm_75) GPU SKU."""

    name: str
    compute_capability: tuple[int, int]
    num_sms: int
    peak_dram_gb_s: float
    measured_copy_bw_gb_s: float
    fp16_f32acc_tflops: float
    fp16_f16acc_rate_multiplier: float
    rated_tdp_w: float
    l2_cache_mib: float
    vram_mib: float

    @property
    def fp16_f16acc_tflops(self) -> float:
        return self.fp16_f32acc_tflops * self.fp16_f16acc_rate_multiplier

    @property
    def ridge_point_f32acc_flops_per_byte(self) -> float:
        return (self.fp16_f32acc_tflops * 1e3) / self.peak_dram_gb_s

    @property
    def ridge_point_copy_bw_flops_per_byte(self) -> float:
        return (self.fp16_f32acc_tflops * 1e3) / self.measured_copy_bw_gb_s


TESLA_T4_SM75: Final[TuringHardwareProfile] = TuringHardwareProfile(
    name="NVIDIA Tesla T4",
    compute_capability=(7, 5),
    num_sms=40,
    peak_dram_gb_s=320.0,
    measured_copy_bw_gb_s=241.54,
    fp16_f32acc_tflops=65.0,
    fp16_f16acc_rate_multiplier=1.0,
    rated_tdp_w=70.0,
    l2_cache_mib=4.0,
    vram_mib=15_095.1,
)

RTX_2080_TI_SM75: Final[TuringHardwareProfile] = TuringHardwareProfile(
    name="NVIDIA GeForce RTX 2080 Ti",
    compute_capability=(7, 5),
    num_sms=68,
    peak_dram_gb_s=616.0,
    measured_copy_bw_gb_s=480.0,
    fp16_f32acc_tflops=53.8,
    fp16_f16acc_rate_multiplier=2.0,
    rated_tdp_w=250.0,
    l2_cache_mib=5.5,
    vram_mib=11_263.6,
)


class SwizzleScheme(str, Enum):
    """16-byte chunk column-swizzle schemes inside 32-bank shared memory."""

    NONE = "none"
    SIMPLE_ROW_XOR = "simple_row_xor"
    FULL_COL16_XOR = "full_col16_xor"


class LinearRegime(str, Enum):
    """Dual-regime W4A16 linear-stack kernel selection on Turing sm_75."""

    E28_LDG128_SIMT_M1 = "E28_LDG128_SIMT"
    E29_WMMA_TC_SK2 = "E29_WMMA_TC_SK2"


class AttentionRegime(str, Enum):
    """32K decode/verification attention regime selection on Turing sm_75."""

    E17_SPLITK_SIMT_M1 = "E17_SPLITK_SIMT_M1"
    E35_INT8_KV_2XOCC_XOR_SWIZZLE = "E35_CUDA_0X6400_INT8_WMMA_2XOCC"
    SHARED_FP16_SINGLE_PASS = "SHARED_FP16_BM64_SINGLE_PASS"


# ---------------------------------------------------------------------------
# Subsystem 1: Exact Turing sm_75 64 KiB SMEM & Register Occupancy Engine
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SmemBreakdown:
    """Exact byte-level shared-memory layout breakdown for a CTA."""

    kernel_name: str
    regions_bytes: tuple[tuple[str, int], ...]
    unaligned_total_bytes: int
    allocated_bytes_256b: int
    optin_required: bool
    max_ctas_by_smem_64k: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "regions_bytes": dict(self.regions_bytes),
            "unaligned_total_bytes": self.unaligned_total_bytes,
            "allocated_bytes_256b": self.allocated_bytes_256b,
            "optin_required": self.optin_required,
            "max_ctas_by_smem_64k": self.max_ctas_by_smem_64k,
        }


def _build_smem_breakdown(
    kernel_name: str,
    regions: Sequence[tuple[str, int]],
) -> SmemBreakdown:
    total = sum(size for _, size in regions)
    if any(size < 0 for _, size in regions):
        raise ValueError(f"Negative SMEM region size in {kernel_name}")
    allocated = _round_up(total, SM75_SMEM_GRANULARITY_BYTES)
    optin = total > SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES
    if total > SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES:
        max_ctas = 0
    elif allocated == 0:
        max_ctas = SM75_MAX_BLOCKS_PER_SM
    else:
        max_ctas = min(SM75_MAX_BLOCKS_PER_SM, SM75_MAX_SMEM_PER_SM_BYTES // allocated)
    return SmemBreakdown(
        kernel_name=kernel_name,
        regions_bytes=tuple(regions),
        unaligned_total_bytes=total,
        allocated_bytes_256b=allocated,
        optin_required=optin,
        max_ctas_by_smem_64k=max_ctas,
    )


def compute_e33_smem_breakdown(
    bmg: int = 16,
    block_s: int = 64,
    head_dim: int = 128,
    pad_elems: int = 8,
    num_warps: int = 4,
) -> SmemBreakdown:
    """Compute exact static SMEM layout for E33 (``BMG=16, BS=64``, 1 CTA/SM)."""
    d_pad = head_dim + pad_elems
    s_pad = block_s + pad_elems
    regions: tuple[tuple[str, int], ...] = (
        ("sQ_fp16", bmg * d_pad * 2),
        ("sKV_fp16", block_s * d_pad * 2),
        ("sS_fp32", bmg * s_pad * 4),
        ("sP_fp16", bmg * s_pad * 2),
        ("sScale_fp32", block_s * 4),
        ("sM_sL_sAlpha_fp32", 3 * bmg * 4),
        ("sAcc_fp32", bmg * d_pad * 4),
        ("sOut_wmma_fp32", num_warps * 16 * 16 * 4),
    )
    return _build_smem_breakdown(f"E33_BMG{bmg}_BS{block_s}_pad{pad_elems}", regions)


def compute_e35_smem_breakdown(
    bmg: int = 16,
    block_s: int = 32,
    head_dim: int = 128,
    use_xor_swizzle: bool = False,
    register_accum_oacc: bool = False,
    num_warps: int = 4,
) -> SmemBreakdown:
    """Compute exact static SMEM layout for E35 (``BMG=16, BS=32``, 2 CTAs/SM).

    When ``use_xor_swizzle=True``, bank-conflict-avoiding ``+8`` half row
    padding on ``sQ``, ``sKV``, and ``sAcc`` is eliminated via
    ``phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)``.
    When ``register_accum_oacc=True``, ``sAcc`` and ``sOut`` move into warp
    registers (``m16n8k8`` inline-PTX style), quantifying SMEM headroom for
    wider ``BMG`` tiles.
    """
    d_stride = head_dim if use_xor_swizzle else head_dim + 8
    s_stride = block_s if (use_xor_swizzle and register_accum_oacc) else block_s + 8
    regions: list[tuple[str, int]] = [
        ("sQ_fp16", bmg * d_stride * 2),
        ("sKV_fp16", block_s * d_stride * 2),
        ("sS_fp32", bmg * s_stride * 4),
        ("sP_fp16", bmg * s_stride * 2),
        ("sScale_fp32", block_s * 4),
        ("sM_sL_sAlpha_fp32", 3 * bmg * 4),
    ]
    if not register_accum_oacc:
        regions.append(("sAcc_fp32", bmg * d_stride * 4))
        regions.append(("sOut_wmma_fp32", num_warps * 16 * 16 * 4))
    suffix = (
        "xor_regacc"
        if (use_xor_swizzle and register_accum_oacc)
        else ("xor_swizzle" if use_xor_swizzle else "padded")
    )
    return _build_smem_breakdown(f"E35_BMG{bmg}_BS{block_s}_{suffix}", regions)


def compute_qsa_sm75_tc_smem_breakdown(
    bm: int = 64,
    bn: int = 16,
    head_dim: int = 256,
) -> SmemBreakdown:
    """Compute exact static SMEM layout for ``kernels/qsa_sm75_tc`` (32 KiB, 2 CTAs/SM).

    Note: ``kernels/qsa_sm75_tc/qsa_sm75_tc.cuh`` uses ``c ^ (r & 7)``
    (``SIMPLE_ROW_XOR``) rather than ``FULL_COL16_XOR``.
    """
    regions: tuple[tuple[str, int], ...] = (
        ("sK_fp16_xor", bn * head_dim * 2),
        ("sV_fp16_xor", bn * head_dim * 2),
        ("QH_upper_fp16_xor", bm * (head_dim // 2) * 2),
    )
    return _build_smem_breakdown(f"qsa_sm75_tc_BM{bm}_BN{bn}_HD{head_dim}", regions)


def compute_e29_wmma_smem_breakdown(
    bm: int = 16,
    bn: int = 64,
    bk: int = 64,
    pad_elems: int = 8,
    num_warps: int = 4,
) -> SmemBreakdown:
    """Compute exact static SMEM layout for E29 W4A16 WMMA Split-K linear kernel."""
    bk_pad = bk + pad_elems
    regions: tuple[tuple[str, int], ...] = (
        ("sX_fp16", bm * bk_pad * 2),
        ("sW_fp16", bn * bk_pad * 2),
        ("sOut_wmma_fp32", num_warps * 16 * 16 * 4),
    )
    return _build_smem_breakdown(f"E29_WMMA_BM{bm}_BN{bn}_BK{bk}", regions)


@dataclass(frozen=True, slots=True)
class KernelLaunchSpec:
    """Resource footprint of a CUDA kernel CTA targeting Turing sm_75."""

    name: str
    threads_per_block: int
    regs_per_thread: int
    static_smem_bytes: int = 0
    dynamic_smem_bytes: int = 0
    optin_dynamic_smem: bool = False
    smem_carveout_bytes: int = SM75_MAX_SMEM_PER_SM_BYTES
    notes: str = ""

    def __post_init__(self) -> None:
        _require_exact_int(self.threads_per_block, "threads_per_block")
        _require_exact_int(self.regs_per_thread, "regs_per_thread")
        _require_exact_int(self.static_smem_bytes, "static_smem_bytes")
        _require_exact_int(self.dynamic_smem_bytes, "dynamic_smem_bytes")
        _require_exact_int(self.smem_carveout_bytes, "smem_carveout_bytes")
        if type(self.optin_dynamic_smem) is not bool:
            raise ValueError(
                "optin_dynamic_smem must be a bool, "
                f"got {type(self.optin_dynamic_smem).__name__}: {self.optin_dynamic_smem!r}"
            )


@dataclass(frozen=True, slots=True)
class OccupancyReport:
    """Exact Turing sm_75 occupancy breakdown matching CUDA Occupancy Calculator."""

    kernel_name: str
    legal: bool
    illegality_reasons: tuple[str, ...]
    threads_per_block: int
    warps_per_block: int
    regs_per_thread_requested: int
    regs_per_thread_rounded_turing: int
    regs_per_warp: int
    regs_per_block: int
    static_smem_bytes: int
    dynamic_smem_bytes: int
    smem_requested_bytes: int
    smem_allocated_bytes: int
    smem_carveout_bytes: int
    blocks_limit_by_warps: int
    blocks_limit_by_regs: int
    blocks_limit_by_smem: int
    blocks_limit_by_hw_max: int
    max_active_blocks_per_sm: int
    max_active_warps_per_sm: int
    occupancy_pct: float
    warps_per_scheduler_4sched: float
    single_block_smem_pct_of_sm: float
    active_smem_pct_of_sm: float
    single_block_regs_pct_of_sm: float
    active_regs_pct_of_sm: float
    smem_headroom_per_sm_bytes: int
    limiting_factors: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_sm75_occupancy(spec: KernelLaunchSpec) -> OccupancyReport:
    """Compute exact Turing (sm_75) active CTAs/SM, warp occupancy, and bottlenecks."""
    if spec.threads_per_block <= 0:
        raise ValueError(f"threads_per_block must be > 0, got {spec.threads_per_block}")
    if spec.regs_per_thread < 0:
        raise ValueError(f"regs_per_thread must be >= 0, got {spec.regs_per_thread}")
    if spec.static_smem_bytes < 0 or spec.dynamic_smem_bytes < 0:
        raise ValueError("Shared memory byte counts must be non-negative")
    if spec.smem_carveout_bytes not in ALLOWED_CARVEOUTS_BYTES:
        raise ValueError(
            f"Turing sm_75 SMEM carveout must be one of {sorted(ALLOWED_CARVEOUTS_BYTES)}, "
            f"got {spec.smem_carveout_bytes}"
        )

    warps_per_block = _ceil_div(spec.threads_per_block, SM75_WARP_SIZE)
    smem_req = spec.static_smem_bytes + spec.dynamic_smem_bytes
    smem_alloc = _round_up(smem_req, SM75_SMEM_GRANULARITY_BYTES)

    regs_per_thread_rounded = _round_up(
        spec.regs_per_thread, SM75_REG_ROUNDING_PER_THREAD
    )
    regs_per_warp = regs_per_thread_rounded * SM75_WARP_SIZE
    regs_per_block = regs_per_warp * warps_per_block
    warps_per_block_per_subpart = _ceil_div(warps_per_block, SM75_SCHEDULERS_PER_SM)
    regs_per_block_per_subpart = warps_per_block_per_subpart * regs_per_warp

    reasons: list[str] = []
    if spec.threads_per_block > SM75_MAX_THREADS_PER_BLOCK:
        reasons.append(
            f"threads_per_block={spec.threads_per_block} exceeds sm_75 limit "
            f"{SM75_MAX_THREADS_PER_BLOCK}"
        )
    if spec.regs_per_thread > SM75_MAX_REGS_PER_THREAD:
        reasons.append(
            f"regs_per_thread={spec.regs_per_thread} exceeds sm_75 limit "
            f"{SM75_MAX_REGS_PER_THREAD}"
        )
    if regs_per_block > SM75_MAX_REGS_PER_BLOCK:
        reasons.append(
            f"regs_per_block={regs_per_block} exceeds sm_75 limit {SM75_MAX_REGS_PER_BLOCK}"
        )
    elif (
        spec.regs_per_thread <= SM75_MAX_REGS_PER_THREAD
        and regs_per_block_per_subpart > SM75_MAX_REGS_PER_SUBPARTITION
    ):
        reasons.append(
            f"regs_per_block_per_subpartition={regs_per_block_per_subpart} "
            f"({warps_per_block_per_subpart} warps/subpart * {regs_per_warp} "
            f"regs/warp) exceeds sm_75 subpartition limit "
            f"{SM75_MAX_REGS_PER_SUBPARTITION}"
        )
    if spec.static_smem_bytes > SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES:
        reasons.append(
            f"static_smem_bytes={spec.static_smem_bytes} exceeds sm_75 48 KiB static cap "
            f"{SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES}"
        )

    per_block_smem_cap = (
        SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES
        if spec.optin_dynamic_smem
        else SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES
    )
    effective_smem_cap = min(per_block_smem_cap, spec.smem_carveout_bytes)
    if smem_req > SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES:
        reasons.append(
            f"total_smem_bytes={smem_req} exceeds sm_75 64 KiB hardware ceiling "
            f"{SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES}"
        )
    elif smem_req > effective_smem_cap:
        reasons.append(
            f"total_smem_bytes={smem_req} exceeds active per-block cap "
            f"{effective_smem_cap} (optin_dynamic_smem={spec.optin_dynamic_smem}, "
            f"carveout={spec.smem_carveout_bytes})"
        )

    # Individual resource limits (computed even when another resource fails,
    # matching cudaOccupancyMaxActiveBlocksPerMultiprocessor diagnostic output).
    blocks_by_warps = (
        0
        if spec.threads_per_block > SM75_MAX_THREADS_PER_BLOCK
        else min(SM75_MAX_BLOCKS_PER_SM, SM75_MAX_WARPS_PER_SM // warps_per_block)
    )

    if (
        spec.regs_per_thread > SM75_MAX_REGS_PER_THREAD
        or regs_per_block > SM75_MAX_REGS_PER_BLOCK
    ):
        blocks_by_regs = 0
    elif regs_per_warp == 0:
        blocks_by_regs = SM75_MAX_BLOCKS_PER_SM
    else:
        # On Turing (sm_75), warps of a CTA are allocated across the 4 SM
        # subpartitions in warpAllocationGranularity=4 units, so each block
        # reserves ceil(warps_per_block / 4) warp slots per subpartition.
        warps_per_subpart = SM75_MAX_REGS_PER_SUBPARTITION // regs_per_warp
        blocks_by_regs = min(
            SM75_MAX_BLOCKS_PER_SM,
            warps_per_subpart // warps_per_block_per_subpart,
        )

    if (
        spec.static_smem_bytes > SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES
        or smem_req > effective_smem_cap
    ):
        blocks_by_smem = 0
    elif smem_alloc == 0:
        blocks_by_smem = SM75_MAX_BLOCKS_PER_SM
    else:
        blocks_by_smem = min(
            SM75_MAX_BLOCKS_PER_SM, spec.smem_carveout_bytes // smem_alloc
        )

    legal = len(reasons) == 0
    if not legal:
        active_blocks = 0
    else:
        active_blocks = min(
            SM75_MAX_BLOCKS_PER_SM,
            blocks_by_warps,
            blocks_by_regs,
            blocks_by_smem,
        )

    active_warps = active_blocks * warps_per_block
    occupancy_pct = round(100.0 * active_warps / SM75_MAX_WARPS_PER_SM, 4)
    warps_per_sched = round(active_warps / SM75_SCHEDULERS_PER_SM, 4)

    single_smem_pct = round(100.0 * smem_req / spec.smem_carveout_bytes, 2)
    active_smem_bytes = active_blocks * smem_alloc
    active_smem_pct = round(100.0 * active_smem_bytes / spec.smem_carveout_bytes, 2)
    single_regs_pct = round(100.0 * regs_per_block / SM75_MAX_REGS_PER_SM, 2)
    active_regs_pct = round(
        100.0 * (active_blocks * regs_per_block) / SM75_MAX_REGS_PER_SM, 2
    )
    headroom = max(0, spec.smem_carveout_bytes - active_smem_bytes)

    limiting: list[str] = []
    if not legal:
        limiting.append("illegal_launch")
    else:
        if blocks_by_smem == active_blocks:
            limiting.append("smem")
        if blocks_by_regs == active_blocks:
            limiting.append("registers")
        if blocks_by_warps == active_blocks:
            limiting.append("warps")
        if SM75_MAX_BLOCKS_PER_SM == active_blocks:
            limiting.append("max_blocks_per_sm")

    return OccupancyReport(
        kernel_name=spec.name,
        legal=legal,
        illegality_reasons=tuple(reasons),
        threads_per_block=spec.threads_per_block,
        warps_per_block=warps_per_block,
        regs_per_thread_requested=spec.regs_per_thread,
        regs_per_thread_rounded_turing=regs_per_thread_rounded,
        regs_per_warp=regs_per_warp,
        regs_per_block=regs_per_block,
        static_smem_bytes=spec.static_smem_bytes,
        dynamic_smem_bytes=spec.dynamic_smem_bytes,
        smem_requested_bytes=smem_req,
        smem_allocated_bytes=smem_alloc,
        smem_carveout_bytes=spec.smem_carveout_bytes,
        blocks_limit_by_warps=blocks_by_warps,
        blocks_limit_by_regs=blocks_by_regs,
        blocks_limit_by_smem=blocks_by_smem,
        blocks_limit_by_hw_max=SM75_MAX_BLOCKS_PER_SM,
        max_active_blocks_per_sm=active_blocks,
        max_active_warps_per_sm=active_warps,
        occupancy_pct=occupancy_pct,
        warps_per_scheduler_4sched=warps_per_sched,
        single_block_smem_pct_of_sm=single_smem_pct,
        active_smem_pct_of_sm=active_smem_pct,
        single_block_regs_pct_of_sm=single_regs_pct,
        active_regs_pct_of_sm=active_regs_pct,
        smem_headroom_per_sm_bytes=headroom,
        limiting_factors=tuple(limiting),
    )


def verify_against_p0c_occupancy_receipt(receipt_path: Path) -> list[dict[str, Any]]:
    """Cross-validate ``analyze_sm75_occupancy`` against ``p0c_occupancy_ptxas.json``.

    Raises ``ValueError`` if the receipt is malformed, has missing/empty
    ``kernel_attrs``, contains non-integer/boolean values for integer fields
    (no silent float truncation), contains non-finite/non-numeric values for
    percentage fields, or if any receipt attribute (driver/ptxas attributes and
    receipt-recorded per-resource limits) differs from the analytical sm_75
    occupancy model.
    """
    raw = json.loads(
        receipt_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"Receipt root must be a non-empty JSON object, got {type(raw).__name__}"
        )
    if raw.get("schema") != "p0c_occupancy_ptxas_v1":
        raise ValueError(f"Unexpected receipt schema: {raw.get('schema')!r}")

    devices = raw.get("devices")
    if not isinstance(devices, dict) or not devices:
        raise ValueError("Receipt missing non-empty 'devices' mapping")

    verified_rows: list[dict[str, Any]] = []
    for dev_key, dev_payload in sorted(devices.items()):
        if not isinstance(dev_payload, dict) or not dev_payload:
            raise ValueError(
                f"Receipt device {dev_key!r} payload must be a non-empty mapping"
            )
        attrs_map = dev_payload.get("kernel_attrs")
        if not isinstance(attrs_map, dict) or not attrs_map:
            raise ValueError(
                f"Receipt device {dev_key!r} missing non-empty 'kernel_attrs' mapping"
            )
        for cfg_name, attrs in sorted(attrs_map.items()):
            entry_ctx = f"{dev_key}:{cfg_name}"
            if not isinstance(attrs, dict) or not attrs:
                raise ValueError(
                    f"Receipt entry {entry_ctx} must be a non-empty mapping"
                )
            spec = KernelLaunchSpec(
                name=entry_ctx,
                threads_per_block=_require_receipt_int(
                    attrs, "threads_per_block", entry_ctx
                ),
                regs_per_thread=_require_receipt_int(attrs, "num_regs", entry_ctx),
                static_smem_bytes=_require_receipt_int(
                    attrs, "shared_size_bytes_static", entry_ctx
                ),
                dynamic_smem_bytes=_require_receipt_int(
                    attrs, "dynamic_smem_req", entry_ctx
                ),
                optin_dynamic_smem=True,
                smem_carveout_bytes=_require_receipt_int(
                    attrs, "max_smem_per_sm", entry_ctx
                ),
            )
            rep = analyze_sm75_occupancy(spec)
            expected_legal = _require_receipt_int(attrs, "set_attr_err", entry_ctx) == 0
            checks: tuple[tuple[str, Any, Any], ...] = (
                ("legal", rep.legal, expected_legal),
                (
                    "regs_per_thread_rounded_turing",
                    rep.regs_per_thread_rounded_turing,
                    _require_receipt_int(
                        attrs, "regs_per_thread_rounded_turing", entry_ctx
                    ),
                ),
                (
                    "regs_per_block",
                    rep.regs_per_block,
                    _require_receipt_int(attrs, "regs_per_block", entry_ctx),
                ),
                (
                    "warps_per_block",
                    rep.warps_per_block,
                    _require_receipt_int(attrs, "warps_per_block", entry_ctx),
                ),
                (
                    "blocks_limit_by_regs",
                    rep.blocks_limit_by_regs,
                    _require_receipt_int(attrs, "blocks_limit_by_regs", entry_ctx),
                ),
                (
                    "blocks_limit_by_smem",
                    rep.blocks_limit_by_smem,
                    _require_receipt_int(attrs, "blocks_limit_by_smem", entry_ctx),
                ),
                (
                    "blocks_limit_by_warps",
                    rep.blocks_limit_by_warps,
                    _require_receipt_int(attrs, "blocks_limit_by_warps", entry_ctx),
                ),
                (
                    "max_active_blocks_per_sm",
                    rep.max_active_blocks_per_sm,
                    _require_receipt_int(attrs, "max_active_blocks_per_sm", entry_ctx),
                ),
                (
                    "max_active_warps_per_sm",
                    rep.max_active_warps_per_sm,
                    _require_receipt_int(attrs, "max_active_warps_per_sm", entry_ctx),
                ),
                (
                    "occupancy_pct",
                    rep.occupancy_pct,
                    _require_receipt_number(attrs, "occupancy_pct", entry_ctx),
                ),
                (
                    "warps_per_scheduler_4sched",
                    rep.warps_per_scheduler_4sched,
                    _require_receipt_number(
                        attrs, "warps_per_scheduler_4sched", entry_ctx
                    ),
                ),
                (
                    "smem_pct_of_sm",
                    rep.single_block_smem_pct_of_sm,
                    _require_receipt_number(attrs, "smem_pct_of_sm", entry_ctx),
                ),
                (
                    "regs_pct_of_sm",
                    rep.single_block_regs_pct_of_sm,
                    _require_receipt_number(attrs, "regs_pct_of_sm", entry_ctx),
                ),
            )
            for field_name, actual, expected in checks:
                if actual != expected:
                    raise ValueError(
                        f"Occupancy mismatch on {entry_ctx}.{field_name}: "
                        f"model={actual!r} != receipt={expected!r}"
                    )
            verified_rows.append(
                {
                    "device": dev_key,
                    "config": cfg_name,
                    "legal": rep.legal,
                    "max_active_blocks_per_sm": rep.max_active_blocks_per_sm,
                    "occupancy_pct": rep.occupancy_pct,
                    "limiting_factors": list(rep.limiting_factors),
                    "provenance": "verified_against_checked_in_receipt",
                }
            )
    if not verified_rows:
        raise ValueError("Receipt verified zero kernel_attrs entries")
    return verified_rows


# ---------------------------------------------------------------------------
# Subsystem 2: Exhaustive 32-Lane XOR-Swizzle Bank-Conflict Prover
# ---------------------------------------------------------------------------
def swizzle_col16(
    row: int,
    col16: int,
    scheme: SwizzleScheme = SwizzleScheme.FULL_COL16_XOR,
) -> int:
    """Map logical 16-byte chunk column ``col16`` at row ``row`` to physical column.

    For ``SwizzleScheme.FULL_COL16_XOR``:
        ``phys_col16 = col16 ^ (row & 7) ^ (col16 >> 3)``
    """
    if row < 0 or col16 < 0:
        raise ValueError(f"row and col16 must be non-negative, got ({row}, {col16})")
    if scheme is SwizzleScheme.NONE:
        return col16
    if scheme is SwizzleScheme.SIMPLE_ROW_XOR:
        return col16 ^ (row & 7)
    if scheme is SwizzleScheme.FULL_COL16_XOR:
        return col16 ^ (row & 7) ^ (col16 >> 3)
    raise ValueError(f"Unsupported swizzle scheme: {scheme!r}")


@dataclass(frozen=True, slots=True)
class SwizzleBijectionProof:
    """Result of exhaustively verifying bijection & involution of a swizzle map."""

    scheme: str
    row_chunks16: int
    num_rows_checked: int
    is_closed_in_range: bool
    is_bijection: bool
    is_involution: bool
    high_group_preserved: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def prove_swizzle_bijection_and_involution(
    row_chunks16: int,
    num_rows: int = 64,
    scheme: SwizzleScheme = SwizzleScheme.FULL_COL16_XOR,
) -> SwizzleBijectionProof:
    """Exhaustively prove range closure, bijection, and self-inverse property."""
    if row_chunks16 <= 0 or (row_chunks16 % 8) != 0:
        raise ValueError(
            f"row_chunks16 must be a positive multiple of 8, got {row_chunks16}"
        )
    if num_rows <= 0:
        raise ValueError(f"num_rows must be positive, got {num_rows}")

    closed = True
    bijection = True
    involution = True
    high_preserved = True
    expected_set = set(range(row_chunks16))

    for r in range(num_rows):
        mapped = [swizzle_col16(r, c, scheme) for c in range(row_chunks16)]
        if any(m < 0 or m >= row_chunks16 for m in mapped):
            closed = False
        if set(mapped) != expected_set:
            bijection = False
        for c, m in enumerate(mapped):
            if (m >> 3) != (c >> 3):
                high_preserved = False
            if m >= 0 and swizzle_col16(r, m, scheme) != c:
                involution = False

    return SwizzleBijectionProof(
        scheme=scheme.value,
        row_chunks16=row_chunks16,
        num_rows_checked=num_rows,
        is_closed_in_range=closed,
        is_bijection=bijection,
        is_involution=involution,
        high_group_preserved=high_preserved,
    )


@dataclass(frozen=True, slots=True)
class BankConflictReport:
    """Exact 32-bank Turing SMEM contention report across 16-byte warp lanes."""

    pattern_name: str
    scheme: str
    row_chunks16: int
    active_lanes: int
    quarters_evaluated: int
    quarter_max_ways: tuple[int, ...]
    max_way_conflict: int
    ideal_wavefronts: int
    actual_wavefronts: int
    extra_conflict_wavefronts: int
    conflict_free: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_warp_16b_transaction(
    lane_rc: Sequence[tuple[int, int] | None],
    row_chunks16: int,
    scheme: SwizzleScheme = SwizzleScheme.FULL_COL16_XOR,
    pattern_name: str = "custom",
    base_offset_bytes: int = 0,
) -> BankConflictReport:
    """Simulate a 32-lane Turing shared-memory 16-byte transaction (STS.128 / ldmatrix).

    On Turing sm_75, 32 shared-memory banks (4 bytes each = 128 B/cycle) split
    a 32-lane 16-byte transaction (512 B total) into 4 sequential 8-lane
    quarters (lanes ``0..7``, ``8..15``, ``16..23``, ``24..31``). Within each
    quarter, distinct 4-byte word addresses landing in the same bank serialize;
    identical 4-byte word addresses broadcast without conflict.
    """
    if len(lane_rc) != SM75_WARP_SIZE:
        raise ValueError(
            f"Expected exactly {SM75_WARP_SIZE} warp lanes, got {len(lane_rc)}"
        )
    if row_chunks16 <= 0:
        raise ValueError(f"row_chunks16 must be positive, got {row_chunks16}")
    if scheme is not SwizzleScheme.NONE and (row_chunks16 % SM75_BANK_GROUPS_16B) != 0:
        raise ValueError(
            f"row_chunks16 must be a positive multiple of {SM75_BANK_GROUPS_16B} "
            f"for swizzle scheme {scheme.value!r}, got {row_chunks16}"
        )
    if (
        scheme is SwizzleScheme.FULL_COL16_XOR
        and row_chunks16 > SM75_FULL_XOR_MAX_ROW_CHUNKS16
    ):
        raise ValueError(
            f"row_chunks16={row_chunks16} exceeds closed involutive bound "
            f"{SM75_FULL_XOR_MAX_ROW_CHUNKS16} for swizzle scheme {scheme.value!r}"
        )
    if base_offset_bytes < 0 or (base_offset_bytes % SM75_CHUNK16_BYTES) != 0:
        raise ValueError("base_offset_bytes must be a non-negative multiple of 16")

    base_word = base_offset_bytes // SM75_SMEM_BANK_WIDTH_BYTES
    quarter_ways: list[int] = []
    active_lanes = 0

    for quarter in range(4):
        # Map bank -> set of distinct 4-byte word addresses accessed in this quarter.
        bank_words: list[set[int]] = [set() for _ in range(SM75_SMEM_NUM_BANKS)]
        quarter_active = 0
        for lane in range(quarter * 8, (quarter + 1) * 8):
            entry = lane_rc[lane]
            if entry is None:
                continue
            quarter_active += 1
            active_lanes += 1
            row, col16 = entry
            if col16 < 0 or col16 >= row_chunks16:
                raise ValueError(
                    f"col16={col16} out of bounds for row_chunks16={row_chunks16} at lane {lane}"
                )
            phys_col16 = swizzle_col16(row, col16, scheme)
            if phys_col16 < 0 or phys_col16 >= row_chunks16:
                raise ValueError(
                    f"Swizzled phys_col16={phys_col16} (row={row}, col16={col16}, "
                    f"scheme={scheme.value!r}) maps outside row_chunks16={row_chunks16} "
                    f"at lane {lane}"
                )
            chunk_index = row * row_chunks16 + phys_col16
            first_word = base_word + chunk_index * SM75_CHUNK16_BANKS
            for w in range(SM75_CHUNK16_BANKS):
                word_addr = first_word + w
                bank_words[word_addr % SM75_SMEM_NUM_BANKS].add(word_addr)
        if quarter_active > 0:
            quarter_ways.append(max(len(words) for words in bank_words))

    ideal_wavefronts = len(quarter_ways)
    actual_wavefronts = sum(quarter_ways)
    max_way = max(quarter_ways) if quarter_ways else 0
    extra = actual_wavefronts - ideal_wavefronts

    return BankConflictReport(
        pattern_name=pattern_name,
        scheme=scheme.value,
        row_chunks16=row_chunks16,
        active_lanes=active_lanes,
        quarters_evaluated=ideal_wavefronts,
        quarter_max_ways=tuple(quarter_ways),
        max_way_conflict=max_way,
        ideal_wavefronts=ideal_wavefronts,
        actual_wavefronts=actual_wavefronts,
        extra_conflict_wavefronts=extra,
        conflict_free=(max_way <= 1),
    )


def _make_sts128_row_major_lanes(row_chunks16: int, r0: int) -> list[tuple[int, int]]:
    return [
        (r0 + (lane // row_chunks16), lane % row_chunks16)
        for lane in range(SM75_WARP_SIZE)
    ]


def _make_sts128_e35_stride2_lanes(r0: int, phase_half: int) -> list[tuple[int, int]]:
    """E35 16xINT8 -> 16xFP16 (32 B) unpack: 8 lanes per row, two stride-2 STS.128 stores."""
    if phase_half not in (0, 1):
        raise ValueError(f"phase_half must be 0 or 1, got {phase_half}")
    return [
        (r0 + (lane >> 3), 2 * (lane & 7) + phase_half)
        for lane in range(SM75_WARP_SIZE)
    ]


def _make_sts128_half_split_lanes(r0: int, col_base: int = 0) -> list[tuple[int, int]]:
    """4 even-strided rows x {c, c+8} per 8-lane quarter across head_dim=128 (rc=16)."""
    lanes: list[tuple[int, int]] = []
    for q in range(4):
        r_off = r0 + (q & 1) + (q >> 1) * 8
        for i in range(8):
            lanes.append((r_off + (i // 2) * 2, col_base + (i % 2) * 8))
    return lanes


def _make_sts128_four_quarter_lanes(
    r0: int, col_base: int = 0
) -> list[tuple[int, int]]:
    """2 rows {r, r+4} x {c, c+8, c+16, c+24} per 8-lane quarter across head_dim=256 (rc=32)."""
    lanes: list[tuple[int, int]] = []
    for q in range(4):
        for i in range(8):
            lanes.append((r0 + q + (i // 4) * 4, col_base + (i % 4) * 8))
    return lanes


def _make_ldmatrix_x4_2x2_lanes(r0: int, c0: int) -> list[tuple[int, int]]:
    """ldmatrix.sync.aligned.m8n8.x4 for a 16x16 FP16 tile (2x2 of 8x8 matrices)."""
    return [
        (r0 + ((lane >> 3) & 1) * 8 + (lane & 7), c0 + ((lane >> 3) >> 1))
        for lane in range(SM75_WARP_SIZE)
    ]


def _make_ldmatrix_x4_1x4_lanes(r0: int, c0: int) -> list[tuple[int, int]]:
    """ldmatrix.sync.aligned.m8n8.x4(.trans) for an 8x32 FP16 tile (1x4 of 8x8 matrices)."""
    return [(r0 + (lane & 7), c0 + (lane >> 3)) for lane in range(SM75_WARP_SIZE)]


def _make_ldmatrix_x4_4x1_lanes(r0: int, c0: int) -> list[tuple[int, int]]:
    """ldmatrix.sync.aligned.m8n8.x4(.trans) for a 32x8 FP16 tile (4x1 of 8x8 matrices)."""
    return [(r0 + (lane >> 3) * 8 + (lane & 7), c0) for lane in range(SM75_WARP_SIZE)]


def _make_ldmatrix_x2_lanes(r0: int, c0: int) -> list[tuple[int, int] | None]:
    """ldmatrix.sync.aligned.m8n8.x2 (lanes 0..15 active, 16..31 unused)."""
    out: list[tuple[int, int] | None] = []
    for lane in range(SM75_WARP_SIZE):
        if lane < 16:
            out.append((r0 + (lane >> 3) * 8 + (lane & 7), c0))
        else:
            out.append(None)
    return out


def _make_ldmatrix_x1_lanes(r0: int, c0: int) -> list[tuple[int, int] | None]:
    """ldmatrix.sync.aligned.m8n8.x1 (lanes 0..7 active, 8..31 unused)."""
    return [(r0 + lane, c0) if lane < 8 else None for lane in range(SM75_WARP_SIZE)]


@dataclass(frozen=True, slots=True)
class SwizzlePatternSummary:
    """Aggregated worst-case bank contention across all swept tile coordinates."""

    pattern_name: str
    row_chunks16: int
    cases_checked: int
    full_xor_max_ways: int
    simple_xor_max_ways: int
    unswizzled_max_ways: int
    full_xor_zero_conflicts: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SwizzleSuiteReport:
    """Complete proof certificate for ``phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)``."""

    formula: str
    bijection_proofs: tuple[SwizzleBijectionProof, ...]
    pattern_summaries: tuple[SwizzlePatternSummary, ...]
    all_full_xor_conflict_free: bool
    positive_controls_detected_conflicts: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "bijection_proofs": [b.as_dict() for b in self.bijection_proofs],
            "pattern_summaries": [p.as_dict() for p in self.pattern_summaries],
            "all_full_xor_conflict_free": self.all_full_xor_conflict_free,
            "positive_controls_detected_conflicts": self.positive_controls_detected_conflicts,
        }


def _evaluate_pattern_sweep(
    pattern_name: str,
    row_chunks16: int,
    lane_sets: Sequence[Sequence[tuple[int, int] | None]],
) -> SwizzlePatternSummary:
    if not lane_sets:
        raise ValueError(f"Empty lane sweep for {pattern_name}")
    worst_full = 0
    worst_simple = 0
    worst_none = 0
    for lanes in lane_sets:
        worst_full = max(
            worst_full,
            analyze_warp_16b_transaction(
                lanes, row_chunks16, SwizzleScheme.FULL_COL16_XOR, pattern_name
            ).max_way_conflict,
        )
        worst_simple = max(
            worst_simple,
            analyze_warp_16b_transaction(
                lanes, row_chunks16, SwizzleScheme.SIMPLE_ROW_XOR, pattern_name
            ).max_way_conflict,
        )
        worst_none = max(
            worst_none,
            analyze_warp_16b_transaction(
                lanes, row_chunks16, SwizzleScheme.NONE, pattern_name
            ).max_way_conflict,
        )
    return SwizzlePatternSummary(
        pattern_name=pattern_name,
        row_chunks16=row_chunks16,
        cases_checked=len(lane_sets),
        full_xor_max_ways=worst_full,
        simple_xor_max_ways=worst_simple,
        unswizzled_max_ways=worst_none,
        full_xor_zero_conflicts=(worst_full == 1),
    )


def prove_sm75_swizzle_suite() -> SwizzleSuiteReport:
    """Run exhaustive bijection, STS.128, and ldmatrix bank-conflict proofs."""
    bijections = tuple(
        prove_swizzle_bijection_and_involution(
            rc, num_rows=64, scheme=SwizzleScheme.FULL_COL16_XOR
        )
        for rc in (8, 16, 32, 64)
    )

    summaries: list[SwizzlePatternSummary] = []

    # 1. STS.128 row-major contiguous stores (head_dim = 64, 128, 256)
    for rc in (8, 16, 32):
        summaries.append(
            _evaluate_pattern_sweep(
                f"STS.128_row_major_rc{rc}",
                rc,
                [_make_sts128_row_major_lanes(rc, r0) for r0 in range(8)],
            )
        )

    # 2. STS.128 E35 stride-2 unpacked INT8->FP16 (aligned rc=16 halves, phase 0/1, head_dim = 128;
    #    unaligned rc=32 windows straddling a 256 B boundary are outside this sweep)
    for phase in (0, 1):
        summaries.append(
            _evaluate_pattern_sweep(
                f"STS.128_e35_stride2_half{phase}_rc16",
                16,
                [_make_sts128_e35_stride2_lanes(r0, phase) for r0 in range(8)],
            )
        )

    # 3. STS.128 half-split (rc=16) & 4-quarter (rc=32) across 128B boundaries
    summaries.append(
        _evaluate_pattern_sweep(
            "STS.128_half_split_rc16",
            16,
            [_make_sts128_half_split_lanes(r0, c) for r0 in range(8) for c in range(8)],
        )
    )
    summaries.append(
        _evaluate_pattern_sweep(
            "STS.128_four_quarter_rc32",
            32,
            [
                _make_sts128_four_quarter_lanes(r0, c)
                for r0 in range(8)
                for c in range(8)
            ],
        )
    )

    # 4. ldmatrix.sync.aligned.m8n8.x4 (2x2, 1x4, 4x1), x2, and x1 across head_dim = 64, 128, 256
    for rc in (8, 16, 32):
        summaries.append(
            _evaluate_pattern_sweep(
                f"ldmatrix.x4_16x16_2x2_rc{rc}",
                rc,
                [
                    _make_ldmatrix_x4_2x2_lanes(r0, c0)
                    for r0 in range(16)
                    for c0 in range(rc - 1)
                ],
            )
        )
        summaries.append(
            _evaluate_pattern_sweep(
                f"ldmatrix.x4_trans_8x32_1x4_rc{rc}",
                rc,
                [
                    _make_ldmatrix_x4_1x4_lanes(r0, c0)
                    for r0 in range(8)
                    for c0 in range(rc - 3)
                ],
            )
        )
        summaries.append(
            _evaluate_pattern_sweep(
                f"ldmatrix.x4_32x8_4x1_rc{rc}",
                rc,
                [
                    _make_ldmatrix_x4_4x1_lanes(r0, c0)
                    for r0 in range(8)
                    for c0 in range(rc)
                ],
            )
        )
        summaries.append(
            _evaluate_pattern_sweep(
                f"ldmatrix.x2_16x8_rc{rc}",
                rc,
                [
                    _make_ldmatrix_x2_lanes(r0, c0)
                    for r0 in range(8)
                    for c0 in range(rc)
                ],
            )
        )
        summaries.append(
            _evaluate_pattern_sweep(
                f"ldmatrix.x1_8x8_rc{rc}",
                rc,
                [
                    _make_ldmatrix_x1_lanes(r0, c0)
                    for r0 in range(8)
                    for c0 in range(rc)
                ],
            )
        )

    all_clean = all(
        b.is_closed_in_range
        and b.is_bijection
        and b.is_involution
        and b.high_group_preserved
        for b in bijections
    ) and all(p.full_xor_zero_conflicts for p in summaries)

    # Positive control: prove the simulator flags both 8-way ldmatrix conflicts
    # under unswizzled layouts AND 2-way/4-way STS.128 conflicts under simple row-XOR.
    unswizzled_ldmatrix_conflict = any(
        p.pattern_name.startswith("ldmatrix.") and p.unswizzled_max_ways == 8
        for p in summaries
    )
    simple_xor_sts128_conflict = any(
        p.pattern_name.startswith("STS.128_e35_stride2_") and p.simple_xor_max_ways == 2
        for p in summaries
    )

    return SwizzleSuiteReport(
        formula="phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)",
        bijection_proofs=bijections,
        pattern_summaries=tuple(summaries),
        all_full_xor_conflict_free=all_clean,
        positive_controls_detected_conflicts=(
            unswizzled_ldmatrix_conflict and simple_xor_sts128_conflict
        ),
    )


# ---------------------------------------------------------------------------
# Subsystem 3: Bit-Exact IEEE-754 0x6400 Magic-Bias Unpack Provers
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MagicBiasProofReport:
    """Exhaustive IEEE-754 binary16 magic-bias unpack equivalence proof."""

    name: str
    domain_size: int
    domain_min: int
    domain_max: int
    magic_or_hex: str
    magic_bias_hex: str
    magic_bias_value: float
    exact_matches: int
    max_abs_err: float
    bit_exact_all: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _u16_bits_to_fp16(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def prove_magic_bias_0x6400_int8_to_fp16() -> MagicBiasProofReport:
    """Exhaustively prove E35 ``0x6400`` / ``0x6480`` INT8->FP16 over all 256 values."""
    bias = _u16_bits_to_fp16(0x6480)
    exact = 0
    max_err = 0.0
    for x in range(-128, 128):
        u = (x & 0xFF) ^ 0x80
        val = _u16_bits_to_fp16(0x6400 | u) - bias
        err = abs(val - float(x))
        if err == 0.0:
            exact += 1
        max_err = max(max_err, err)
    return MagicBiasProofReport(
        name="E35_INT8_TO_FP16_0x6400_MAGIC_BIAS",
        domain_size=256,
        domain_min=-128,
        domain_max=127,
        magic_or_hex="0x6400",
        magic_bias_hex="0x6480",
        magic_bias_value=bias,
        exact_matches=exact,
        max_abs_err=max_err,
        bit_exact_all=(exact == 256 and max_err == 0.0),
    )


def prove_magic_bias_0x6400_int4_to_fp16() -> MagicBiasProofReport:
    """Exhaustively prove E28/E29 ``0x6400`` / ``0x6408`` INT4->FP16 over all 16 nibbles."""
    bias = _u16_bits_to_fp16(0x6408)
    exact = 0
    max_err = 0.0
    for q in range(16):
        expected = float(q - 8)
        val = _u16_bits_to_fp16(0x6400 | q) - bias
        err = abs(val - expected)
        if err == 0.0:
            exact += 1
        max_err = max(max_err, err)
    return MagicBiasProofReport(
        name="E28_E29_INT4_TO_FP16_0x6400_MAGIC_BIAS",
        domain_size=16,
        domain_min=-8,
        domain_max=7,
        magic_or_hex="0x6400",
        magic_bias_hex="0x6408",
        magic_bias_value=bias,
        exact_matches=exact,
        max_abs_err=max_err,
        bit_exact_all=(exact == 16 and max_err == 0.0),
    )


# ---------------------------------------------------------------------------
# Subsystem 4: Multi-Token KV Re-Read Amplification vs Single-Pass m16n8k8
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AttentionWorkload:
    """GQA 32K attention workload geometry (defaults to Llama-3-8B at 32K context)."""

    name: str = "Llama-3-8B-layer-32K-ctx"
    seq_len: int = 32_768
    h_q: int = 32
    h_kv: int = 8
    head_dim: int = 128
    fp16_bytes_per_elem: int = 2
    int8_bytes_per_elem: int = 1
    int8_scale_bytes_per_tok_head: int = 2

    def __post_init__(self) -> None:
        if self.seq_len <= 0 or self.h_q <= 0 or self.h_kv <= 0 or self.head_dim <= 0:
            raise ValueError("Workload dimensions must all be positive")
        if (self.h_q % self.h_kv) != 0:
            raise ValueError(f"h_q={self.h_q} must be a multiple of h_kv={self.h_kv}")

    @property
    def gqa_group_size(self) -> int:
        return self.h_q // self.h_kv

    @property
    def unique_fp16_kv_bytes(self) -> int:
        return 2 * self.h_kv * self.seq_len * self.head_dim * self.fp16_bytes_per_elem

    @property
    def unique_int8_kv_raw_bytes(self) -> int:
        return 2 * self.h_kv * self.seq_len * self.head_dim * self.int8_bytes_per_elem

    @property
    def unique_int8_kv_total_bytes(self) -> int:
        per_tok_head = (
            self.head_dim * self.int8_bytes_per_elem
            + self.int8_scale_bytes_per_tok_head
        )
        return 2 * self.h_kv * self.seq_len * per_tok_head

    @property
    def int8_vram_savings_pct(self) -> float:
        return round(
            100.0 * (1.0 - self.unique_int8_kv_total_bytes / self.unique_fp16_kv_bytes),
            4,
        )


@dataclass(frozen=True, slots=True)
class KvAmplificationRow:
    """KV re-read amplification and m16n8k8 tile efficiency at batch size ``M``."""

    m_tokens: int
    total_q_rows_per_kv_head: int
    per_qhead_simt_passes: int
    per_token_gqa_simt_passes: int
    tc_m16n8k8_bmg_tiles: int
    shared_fp16_bm_tiles: int
    simt_qhead_vs_tc_amplification_x: float
    simt_pertok_vs_tc_amplification_x: float
    tc_mma_row_utilization_pct: float
    tc_int8_logical_kv_bytes: int
    shared_fp16_logical_kv_bytes: int
    tc_int8_over_shared_fp16_bytes_ratio: float
    useful_attention_flops: int
    tc_padded_attention_flops: int
    m16n8k8_instructions_per_layer: int
    tc_arithmetic_intensity_flops_per_byte: float
    shared_fp16_arithmetic_intensity_flops_per_byte: float
    memory_bound_on_hardware: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_kv_reread_amplification(
    workload: AttentionWorkload,
    m_values: Sequence[int] = (1, 2, 4, 8, 16, 32),
    tc_bmg: int = 16,
    shared_fp16_bm: int = 64,
    hardware: TuringHardwareProfile = TESLA_T4_SM75,
) -> tuple[KvAmplificationRow, ...]:
    """Model multi-token KV re-read amplification vs GQA-grouped ``m16n8k8`` Tensor Cores."""
    if tc_bmg <= 0 or (tc_bmg % SM75_MMA_M) != 0:
        raise ValueError(
            f"tc_bmg must be a positive multiple of {SM75_MMA_M}, got {tc_bmg}"
        )
    if shared_fp16_bm <= 0 or (shared_fp16_bm % SM75_MMA_M) != 0:
        raise ValueError(
            f"shared_fp16_bm must be a positive multiple of {SM75_MMA_M}, got {shared_fp16_bm}"
        )

    g = workload.gqa_group_size
    int8_pass_bytes = workload.unique_int8_kv_total_bytes
    fp16_pass_bytes = workload.unique_fp16_kv_bytes
    ridge = hardware.ridge_point_copy_bw_flops_per_byte

    rows: list[KvAmplificationRow] = []
    for m in m_values:
        if m <= 0:
            raise ValueError(f"m_tokens must be positive, got {m}")
        mg = m * g
        per_qhead_passes = mg
        per_tok_passes = m
        tc_tiles = _ceil_div(mg, tc_bmg)
        fp16_tiles = _ceil_div(mg, shared_fp16_bm)

        tc_bytes = tc_tiles * int8_pass_bytes
        fp16_bytes = fp16_tiles * fp16_pass_bytes
        ratio = tc_bytes / fp16_bytes

        # Useful dense attention FLOPs across QK^T (2*M*H_Q*S*D) + PV (2*M*H_Q*S*D)
        useful_flops = 4 * m * workload.h_q * workload.seq_len * workload.head_dim
        padded_q_rows = tc_tiles * tc_bmg
        padded_flops = (
            4 * padded_q_rows * workload.h_kv * workload.seq_len * workload.head_dim
        )

        # Exact count of Turing native m16n8k8 instructions across QK^T and PV:
        # Each m16n8k8 computes 2 * 16 * 8 * 8 = 2048 FLOPs.
        mma_ops = _ceil_div(padded_flops, 2 * SM75_MMA_M * SM75_MMA_N * SM75_MMA_K)

        ai_tc = useful_flops / tc_bytes
        ai_fp16 = useful_flops / fp16_bytes
        util_pct = round(100.0 * mg / padded_q_rows, 4)

        rows.append(
            KvAmplificationRow(
                m_tokens=m,
                total_q_rows_per_kv_head=mg,
                per_qhead_simt_passes=per_qhead_passes,
                per_token_gqa_simt_passes=per_tok_passes,
                tc_m16n8k8_bmg_tiles=tc_tiles,
                shared_fp16_bm_tiles=fp16_tiles,
                simt_qhead_vs_tc_amplification_x=round(per_qhead_passes / tc_tiles, 4),
                simt_pertok_vs_tc_amplification_x=round(per_tok_passes / tc_tiles, 4),
                tc_mma_row_utilization_pct=util_pct,
                tc_int8_logical_kv_bytes=tc_bytes,
                shared_fp16_logical_kv_bytes=fp16_bytes,
                tc_int8_over_shared_fp16_bytes_ratio=round(ratio, 6),
                useful_attention_flops=useful_flops,
                tc_padded_attention_flops=padded_flops,
                m16n8k8_instructions_per_layer=mma_ops,
                tc_arithmetic_intensity_flops_per_byte=round(ai_tc, 4),
                shared_fp16_arithmetic_intensity_flops_per_byte=round(ai_fp16, 4),
                memory_bound_on_hardware=(max(ai_tc, ai_fp16) < ridge),
            )
        )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Subsystem 5: E35 vs Shared-FP16 Crossover Boundary (Dense M = 1..16) & Dispatch
# ---------------------------------------------------------------------------
def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _compute_crossover_window(
    last_win_before_loss_m: int | None,
    first_loss_m: int | None,
) -> tuple[int, int] | None:
    if first_loss_m is None:
        return None
    if last_win_before_loss_m is not None:
        return (last_win_before_loss_m, first_loss_m)
    return (first_loss_m, first_loss_m)


@dataclass(frozen=True, slots=True)
class CrossoverPoint:
    """Analytical E35 vs Shared-FP16 attention roofline point at batch size ``M``."""

    m_tokens: int
    e35_mg_tiles: int
    shared_fp16_tiles: int
    e35_logical_kv_mib: float
    shared_fp16_logical_kv_mib: float
    kv_byte_ratio_e35_over_fp16: float
    e35_est_ms: float
    shared_fp16_est_ms: float
    e35_speedup_vs_shared_fp16_x: float
    winner: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CrossoverBoundaryReport:
    """Verified analytical crossover boundary for E35 (BMG=16) vs Shared-FP16 (BM=64)."""

    provenance: str
    e35_silicon_status: str
    hardware_name: str
    workload_name: str
    m_grid: tuple[int, ...]
    e35_bmg: int
    shared_fp16_bm: int
    e35_bw_efficiency_of_copy: float
    shared_fp16_bw_efficiency_of_copy: float
    byte_parity_m_exact: int | None
    byte_parity_m_in_grid: int | None
    first_latency_loss_m: int | None
    crossover_window_m: tuple[int, int] | None
    pow2_first_latency_loss_m: int | None
    pow2_crossover_window_m: tuple[int, int] | None
    e35_m16_hard_byte_ceiling_ratio_x: float
    points: tuple[CrossoverPoint, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance,
            "e35_silicon_status": self.e35_silicon_status,
            "hardware_name": self.hardware_name,
            "workload_name": self.workload_name,
            "m_grid": list(self.m_grid),
            "e35_bmg": self.e35_bmg,
            "shared_fp16_bm": self.shared_fp16_bm,
            "e35_bw_efficiency_of_copy": self.e35_bw_efficiency_of_copy,
            "shared_fp16_bw_efficiency_of_copy": self.shared_fp16_bw_efficiency_of_copy,
            "byte_parity_m_exact": self.byte_parity_m_exact,
            "byte_parity_m_in_grid": self.byte_parity_m_in_grid,
            "first_latency_loss_m": self.first_latency_loss_m,
            "crossover_window_m": (
                list(self.crossover_window_m)
                if self.crossover_window_m is not None
                else None
            ),
            "pow2_first_latency_loss_m": self.pow2_first_latency_loss_m,
            "pow2_crossover_window_m": (
                list(self.pow2_crossover_window_m)
                if self.pow2_crossover_window_m is not None
                else None
            ),
            "e35_m16_hard_byte_ceiling_ratio_x": self.e35_m16_hard_byte_ceiling_ratio_x,
            "points": [p.as_dict() for p in self.points],
        }


def analyze_e35_vs_shared_fp16_crossover(
    workload: AttentionWorkload = AttentionWorkload(),
    hardware: TuringHardwareProfile = TESLA_T4_SM75,
    m_grid: Sequence[int] = DEFAULT_DENSE_M_GRID,
    e35_bmg: int = 16,
    shared_fp16_bm: int = 64,
    e35_bw_efficiency_of_copy: float = 0.85,
    shared_fp16_bw_efficiency_of_copy: float = 0.80,
    e35_splitk_reduce_ms: float = 0.04,
    shared_fp16_launch_ms: float = 0.03,
) -> CrossoverBoundaryReport:
    """Analyze the E35 (``BMG=16``, 2x-occ INT8-KV) vs Shared-FP16 (``BM=64``) crossover.

    Evaluated by default over the dense integer grid ``M = 1..16`` (the full
    single-pass ``BM=64`` shared-FP16 domain for Llama-3-8B GQA-4 at 32K context):
    - ``M = 1..4``: ``mg_tiles = 1`` -> ``65 MiB`` INT8 vs ``128 MiB`` FP16
      (``0.5078x`` KV traffic; E35 wins cleanly under both BW regimes).
    - ``M = 5..8``: ``mg_tiles = 2`` -> ``130 MiB`` INT8 vs ``128 MiB`` FP16
      (``1.0156x`` KV traffic; exact byte parity is crossed at ``M = 5``).
      * At equal achieved BW efficiency (``0.80 / 0.80``), E35 first loses at
        ``M = 5`` (``0.9720x`` on T4; dense window ``(4, 5)``, powers-of-two
        window ``(4, 8)``).
      * Under an optimistic 2x-occ E35 BW-efficiency edge (``0.85 / 0.80``),
        E35 retains a narrow win across ``M = 5..8`` (``1.0293x`` on T4) and
        first loses at ``M = 9`` (dense window ``(8, 9)``; only ``(8, 16)``
        when restricted to powers-of-two).
    - ``M = 9..12``: ``mg_tiles = 3`` -> ``195 MiB`` INT8 vs ``128 MiB`` FP16
      (``1.5234x`` KV traffic; E35 loses under both equal-BW and optimistic
      ``0.85/0.80`` or ``1.00/0.80`` regimes).
    - ``M = 13..16``: ``mg_tiles = 4`` -> ``260 MiB`` INT8 vs ``128 MiB`` FP16
      (``2.03125x`` KV traffic; hard ``0.4923x`` equal-BW byte ceiling at
      ``M = 16``).

    If no latency loss is observed on ``m_grid``, ``first_latency_loss_m`` and
    ``crossover_window_m`` are reported as ``None`` rather than fabricating a
    crossover at ``max(m_grid)``.
    """
    if not m_grid:
        raise ValueError("m_grid must be non-empty")
    if not (0.0 < e35_bw_efficiency_of_copy <= 1.5):
        raise ValueError("e35_bw_efficiency_of_copy must be in (0, 1.5]")
    if not (0.0 < shared_fp16_bw_efficiency_of_copy <= 1.5):
        raise ValueError("shared_fp16_bw_efficiency_of_copy must be in (0, 1.5]")

    sorted_m_grid = tuple(sorted(set(m_grid)))
    if sorted_m_grid[0] <= 0:
        raise ValueError(f"m_grid must contain positive integers, got {sorted_m_grid}")

    bw_e35_b_per_ms = hardware.measured_copy_bw_gb_s * e35_bw_efficiency_of_copy * 1e6
    bw_fp16_b_per_ms = (
        hardware.measured_copy_bw_gb_s * shared_fp16_bw_efficiency_of_copy * 1e6
    )
    tc_flops_per_ms = hardware.fp16_f32acc_tflops * 1e9  # 1 TFLOP/s = 1e9 FLOP/ms

    # Exact integer M where INT8 logical KV bytes first reach or exceed FP16 bytes.
    g = workload.gqa_group_size
    int8_pass_bytes = workload.unique_int8_kv_total_bytes
    fp16_pass_bytes = workload.unique_fp16_kv_bytes
    byte_parity_exact: int | None = None
    for m_cand in range(1, max(max(sorted_m_grid), shared_fp16_bm, 64) + 1):
        c_int8 = _ceil_div(m_cand * g, e35_bmg) * int8_pass_bytes
        c_fp16 = _ceil_div(m_cand * g, shared_fp16_bm) * fp16_pass_bytes
        if c_int8 >= c_fp16:
            byte_parity_exact = m_cand
            break

    amp_rows = analyze_kv_reread_amplification(
        workload=workload,
        m_values=sorted_m_grid,
        tc_bmg=e35_bmg,
        shared_fp16_bm=shared_fp16_bm,
        hardware=hardware,
    )

    points: list[CrossoverPoint] = []
    byte_parity_in_grid: int | None = None
    first_loss_m: int | None = None
    last_win_before_loss_m: int | None = None
    pow2_first_loss_m: int | None = None
    pow2_last_win_before_loss_m: int | None = None

    for row in amp_rows:
        e35_mem_ms = row.tc_int8_logical_kv_bytes / bw_e35_b_per_ms
        e35_cmp_ms = row.tc_padded_attention_flops / tc_flops_per_ms
        e35_ms = max(e35_mem_ms, e35_cmp_ms) + e35_splitk_reduce_ms

        fp16_padded_flops = (
            4
            * (row.shared_fp16_bm_tiles * shared_fp16_bm)
            * workload.h_kv
            * workload.seq_len
            * workload.head_dim
        )
        fp16_mem_ms = row.shared_fp16_logical_kv_bytes / bw_fp16_b_per_ms
        fp16_cmp_ms = fp16_padded_flops / tc_flops_per_ms
        fp16_ms = max(fp16_mem_ms, fp16_cmp_ms) + shared_fp16_launch_ms

        speedup = fp16_ms / e35_ms
        winner = (
            AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE.value
            if speedup >= 1.0
            else AttentionRegime.SHARED_FP16_SINGLE_PASS.value
        )

        if (
            byte_parity_in_grid is None
            and row.tc_int8_over_shared_fp16_bytes_ratio >= 1.0
        ):
            byte_parity_in_grid = row.m_tokens
        if first_loss_m is None:
            if speedup >= 1.0:
                last_win_before_loss_m = row.m_tokens
            else:
                first_loss_m = row.m_tokens
        if _is_power_of_two(row.m_tokens) and pow2_first_loss_m is None:
            if speedup >= 1.0:
                pow2_last_win_before_loss_m = row.m_tokens
            else:
                pow2_first_loss_m = row.m_tokens

        points.append(
            CrossoverPoint(
                m_tokens=row.m_tokens,
                e35_mg_tiles=row.tc_m16n8k8_bmg_tiles,
                shared_fp16_tiles=row.shared_fp16_bm_tiles,
                e35_logical_kv_mib=round(
                    row.tc_int8_logical_kv_bytes / (1024 * 1024), 4
                ),
                shared_fp16_logical_kv_mib=round(
                    row.shared_fp16_logical_kv_bytes / (1024 * 1024), 4
                ),
                kv_byte_ratio_e35_over_fp16=row.tc_int8_over_shared_fp16_bytes_ratio,
                e35_est_ms=round(e35_ms, 4),
                shared_fp16_est_ms=round(fp16_ms, 4),
                e35_speedup_vs_shared_fp16_x=round(speedup, 4),
                winner=winner,
            )
        )

    window = _compute_crossover_window(last_win_before_loss_m, first_loss_m)
    pow2_window = _compute_crossover_window(
        pow2_last_win_before_loss_m, pow2_first_loss_m
    )

    # Hard byte ceiling at M=16 when E35 and Shared-FP16 achieve equal bandwidth:
    m16_int8_bytes = _ceil_div(16 * g, e35_bmg) * int8_pass_bytes
    m16_fp16_bytes = _ceil_div(16 * g, shared_fp16_bm) * fp16_pass_bytes
    m16_ceiling_ratio = round(m16_fp16_bytes / m16_int8_bytes, 4)

    return CrossoverBoundaryReport(
        provenance="analytical_sm75_model",
        e35_silicon_status="staged_unexecuted_analytical_bound",
        hardware_name=hardware.name,
        workload_name=workload.name,
        m_grid=sorted_m_grid,
        e35_bmg=e35_bmg,
        shared_fp16_bm=shared_fp16_bm,
        e35_bw_efficiency_of_copy=e35_bw_efficiency_of_copy,
        shared_fp16_bw_efficiency_of_copy=shared_fp16_bw_efficiency_of_copy,
        byte_parity_m_exact=byte_parity_exact,
        byte_parity_m_in_grid=byte_parity_in_grid,
        first_latency_loss_m=first_loss_m,
        crossover_window_m=window,
        pow2_first_latency_loss_m=pow2_first_loss_m,
        pow2_crossover_window_m=pow2_window,
        e35_m16_hard_byte_ceiling_ratio_x=m16_ceiling_ratio,
        points=tuple(points),
    )


@dataclass(frozen=True, slots=True)
class DualRegimeDispatchPlan:
    """Recommended Turing sm_75 dual-regime kernel dispatch for draft batch ``M``."""

    m_tokens: int
    linear_kernel: str
    attention_kernel: str
    e35_mg_tiles: int
    shared_fp16_tiles: int
    kv_byte_ratio_e35_over_fp16: float
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend_dual_regime_dispatch(
    m_tokens: int,
    workload: AttentionWorkload = AttentionWorkload(),
    e35_bmg: int = 16,
    shared_fp16_bm: int = 64,
    attention_crossover_m: int = 5,
) -> DualRegimeDispatchPlan:
    """Select the Pareto-optimal linear & 32K attention kernels on Turing sm_75.

    - Linear stack: ``M == 1`` -> ``E28_LDG128_SIMT``; ``M >= 2`` -> ``E29_WMMA_TC_SK2``.
    - 32K attention (default ``attention_crossover_m = 5`` reflects equal
      achieved BW efficiency ``0.80 / 0.80`` for Llama-3-8B GQA-4 ``BMG=16`` vs
      ``BM=64``, where ``M = 5`` jumps from 1 to 2 INT8 passes at ``1.0156x``
      FP16 KV bytes):
      * ``M == 1`` -> ``E17_SPLITK_SIMT_M1`` (avoids 75% padded MMA rows).
      * ``2 <= M < attention_crossover_m`` ->
        ``E35_CUDA_0X6400_INT8_WMMA_2XOCC`` (reduces KV DRAM traffic to
        ``~0.5078x`` FP16 bytes while ``mg_tiles == 1`` for ``M = 2..4``; if a
        caller explicitly raises ``attention_crossover_m`` to e.g. ``9`` under
        an optimistic ``0.85/0.80`` 2x-occ BW-efficiency assumption, ``M = 5..8``
        require 2 INT8 passes / ``1.0156x`` FP16 bytes and the rationale
        reflects that assumption transparently).
      * ``M >= attention_crossover_m`` -> ``SHARED_FP16_BM64_SINGLE_PASS``
        (avoids 2x-4x ``mg_tiles`` KV re-read amplification once ``M >= 5``).
    """
    if m_tokens <= 0:
        raise ValueError(f"m_tokens must be positive, got {m_tokens}")
    if e35_bmg <= 0:
        raise ValueError(f"e35_bmg must be positive, got {e35_bmg}")
    if shared_fp16_bm <= 0:
        raise ValueError(f"shared_fp16_bm must be positive, got {shared_fp16_bm}")
    if attention_crossover_m < 2:
        raise ValueError(
            f"attention_crossover_m must be >= 2, got {attention_crossover_m}"
        )

    linear = (
        LinearRegime.E28_LDG128_SIMT_M1
        if m_tokens == 1
        else LinearRegime.E29_WMMA_TC_SK2
    )
    mg_tiles = _ceil_div(m_tokens * workload.gqa_group_size, e35_bmg)
    fp16_tiles = _ceil_div(m_tokens * workload.gqa_group_size, shared_fp16_bm)
    kv_byte_ratio = (mg_tiles * workload.unique_int8_kv_total_bytes) / (
        fp16_tiles * workload.unique_fp16_kv_bytes
    )
    kv_byte_ratio_rounded = round(kv_byte_ratio, 6)
    e35_pass_word = "pass" if mg_tiles == 1 else "passes"
    fp16_pass_word = "pass" if fp16_tiles == 1 else "passes"

    if m_tokens == 1:
        attn = AttentionRegime.E17_SPLITK_SIMT_M1
        rationale = (
            "M=1 single-token decode: SIMT W4A16 (E28) and Split-K INT8 SIMT (E17) "
            "avoid 12/16 padded Tensor Core rows and staging/reduce overhead."
        )
    elif m_tokens < attention_crossover_m:
        attn = AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE
        if kv_byte_ratio < 1.0:
            rationale = (
                f"M={m_tokens} GQA-grouped verification ({mg_tiles} INT8 {e35_pass_word} "
                f"vs {fp16_tiles} FP16 {fp16_pass_word}, {kv_byte_ratio:.4f}x FP16 KV "
                f"bytes): E29 WMMA Split-K=2 linears + E35 2x-occ INT8-KV Tensor Core "
                f"attention cut KV DRAM traffic below FP16 byte parity."
            )
        else:
            rationale = (
                f"M={m_tokens} GQA-grouped verification ({mg_tiles} INT8 {e35_pass_word} "
                f"vs {fp16_tiles} FP16 {fp16_pass_word}, {kv_byte_ratio:.4f}x FP16 KV "
                f"bytes >= 1.0): E35 selected under caller threshold "
                f"M<{attention_crossover_m}, which assumes an E35 achieved-BW "
                f"efficiency edge (e.g., 0.85 vs 0.80) offsets {mg_tiles}x INT8 "
                f"re-reads."
            )
    else:
        attn = AttentionRegime.SHARED_FP16_SINGLE_PASS
        if kv_byte_ratio >= 1.0:
            rationale = (
                f"M={m_tokens} reaches/exceeds E35 BMG={e35_bmg} KV byte parity "
                f"({mg_tiles} INT8 {e35_pass_word} vs {fp16_tiles} shared-FP16 "
                f"BM={shared_fp16_bm} {fp16_pass_word}, {kv_byte_ratio:.4f}x FP16 KV "
                f"bytes; threshold M>={attention_crossover_m}): switch attention to "
                f"single-pass shared-FP16 while keeping E29 WMMA W4A16 linears."
            )
        else:
            rationale = (
                f"M={m_tokens} meets caller-configured threshold "
                f"M>={attention_crossover_m} ({mg_tiles} INT8 {e35_pass_word} vs "
                f"{fp16_tiles} shared-FP16 BM={shared_fp16_bm} {fp16_pass_word}, "
                f"{kv_byte_ratio:.4f}x FP16 KV bytes): switch attention to shared-FP16 "
                f"while keeping E29 WMMA W4A16 linears."
            )

    return DualRegimeDispatchPlan(
        m_tokens=m_tokens,
        linear_kernel=linear.value,
        attention_kernel=attn.value,
        e35_mg_tiles=mg_tiles,
        shared_fp16_tiles=fp16_tiles,
        kv_byte_ratio_e35_over_fp16=kv_byte_ratio_rounded,
        rationale=rationale,
    )


# ---------------------------------------------------------------------------
# Full report assembly & CLI
# ---------------------------------------------------------------------------
def build_full_analysis_report(
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Build complete JSON-serializable Turing sm_75 occupancy, swizzle & E35 report."""
    workload = AttentionWorkload()

    smem_layouts = (
        compute_e33_smem_breakdown(),
        compute_e35_smem_breakdown(use_xor_swizzle=False),
        compute_e35_smem_breakdown(use_xor_swizzle=True),
        compute_e35_smem_breakdown(use_xor_swizzle=True, register_accum_oacc=True),
        compute_qsa_sm75_tc_smem_breakdown(),
        compute_e29_wmma_smem_breakdown(),
    )

    canonical_specs = (
        KernelLaunchSpec(
            name="E33_INT8_WMMA_BS64_padded",
            threads_per_block=128,
            regs_per_thread=96,
            static_smem_bytes=smem_layouts[0].unaligned_total_bytes,
            notes="1 CTA/SM (SMEM-limited: 41,984 B * 2 > 65,536 B)",
        ),
        KernelLaunchSpec(
            name="E35_INT8_WMMA_BS32_padded",
            threads_per_block=128,
            regs_per_thread=96,
            static_smem_bytes=smem_layouts[1].unaligned_total_bytes,
            notes="2 CTAs/SM (30,208 B * 2 = 60,416 B <= 65,536 B)",
        ),
        KernelLaunchSpec(
            name="E35_INT8_WMMA_BS32_xor_swizzle",
            threads_per_block=128,
            regs_per_thread=96,
            static_smem_bytes=smem_layouts[2].unaligned_total_bytes,
            notes="2 CTAs/SM with zero padding (28,928 B * 2 = 57,856 B <= 65,536 B)",
        ),
        KernelLaunchSpec(
            name="qsa_sm75_tc_HD256_xor_swizzle",
            threads_per_block=128,
            regs_per_thread=128,
            static_smem_bytes=smem_layouts[4].unaligned_total_bytes,
            notes="Exact 32 KiB static SMEM -> 2 CTAs/SM = 64 KiB/SM, zero opt-in",
        ),
        KernelLaunchSpec(
            name="E29_W4A16_WMMA_SK2",
            threads_per_block=128,
            regs_per_thread=80,
            static_smem_bytes=smem_layouts[5].unaligned_total_bytes,
            notes="15,616 B static SMEM -> 4 CTAs/SM (50% warp occupancy)",
        ),
        KernelLaunchSpec(
            name="FreeToken_unpatched_extend_tile_negative_control",
            threads_per_block=128,
            regs_per_thread=64,
            dynamic_smem_bytes=98_304,
            optin_dynamic_smem=True,
            notes="Illegal >64 KiB SMEM positive control (98,304 > 65,536 B)",
        ),
    )

    occupancy_reports = [
        analyze_sm75_occupancy(spec).as_dict() for spec in canonical_specs
    ]
    swizzle_report = prove_sm75_swizzle_suite()
    int8_magic = prove_magic_bias_0x6400_int8_to_fp16()
    int4_magic = prove_magic_bias_0x6400_int4_to_fp16()
    amp_rows = analyze_kv_reread_amplification(
        workload=workload, hardware=TESLA_T4_SM75
    )
    crossover_optimistic = analyze_e35_vs_shared_fp16_crossover(
        workload=workload,
        hardware=TESLA_T4_SM75,
        e35_bw_efficiency_of_copy=0.85,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    crossover_equal_bw = analyze_e35_vs_shared_fp16_crossover(
        workload=workload,
        hardware=TESLA_T4_SM75,
        e35_bw_efficiency_of_copy=0.80,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    dispatch_table = [
        recommend_dual_regime_dispatch(m, workload=workload).as_dict()
        for m in DEFAULT_DENSE_M_GRID
    ]

    p0c_checks: list[dict[str, Any]] | None = None
    if receipt_path is not None:
        p0c_checks = verify_against_p0c_occupancy_receipt(receipt_path)

    return {
        "schema_version": "boylenet.turing.sm75_32k_dual_regime_analyzer.v1",
        "provenance": "analytical_sm75_model",
        "e35_silicon_status": "staged_unexecuted_analytical_bound",
        "hardware_profiles": {
            "tesla_t4": asdict(TESLA_T4_SM75),
            "rtx_2080_ti": asdict(RTX_2080_TI_SM75),
        },
        "workload": {
            **asdict(workload),
            "gqa_group_size": workload.gqa_group_size,
            "unique_fp16_kv_mib": round(
                workload.unique_fp16_kv_bytes / (1024 * 1024), 4
            ),
            "unique_int8_kv_total_mib": round(
                workload.unique_int8_kv_total_bytes / (1024 * 1024), 4
            ),
            "int8_vram_savings_pct": workload.int8_vram_savings_pct,
        },
        "smem_breakdowns": [s.as_dict() for s in smem_layouts],
        "occupancy_reports": occupancy_reports,
        "p0c_receipt_cross_checks": p0c_checks,
        "xor_swizzle_proof": swizzle_report.as_dict(),
        "magic_bias_0x6400_proofs": {
            "int8_to_fp16": int8_magic.as_dict(),
            "int4_to_fp16": int4_magic.as_dict(),
        },
        "kv_reread_amplification": [r.as_dict() for r in amp_rows],
        "e35_vs_shared_fp16_crossover": {
            "equal_bw_bound": crossover_equal_bw.as_dict(),
            "optimistic_2xocc_bound": crossover_optimistic.as_dict(),
        },
        "dual_regime_dispatch_table": dispatch_table,
    }


def _assert_finite(value: Any, path: str = "root") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} at {path}")
    elif isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _assert_finite(item, f"{path}[{i}]")


def run_self_test(receipt_path: Path | None = None) -> dict[str, Any]:
    """Run fail-closed internal mathematical and positive-control verification."""
    report = build_full_analysis_report(receipt_path=receipt_path)
    _assert_finite(report)

    sw = report["xor_swizzle_proof"]
    if not sw["all_full_xor_conflict_free"]:
        raise RuntimeError("XOR swizzle proof failed: residual bank conflicts detected")
    if not sw["positive_controls_detected_conflicts"]:
        raise RuntimeError("XOR swizzle positive controls failed to detect conflicts")

    mb = report["magic_bias_0x6400_proofs"]
    if not (
        mb["int8_to_fp16"]["bit_exact_all"] and mb["int4_to_fp16"]["bit_exact_all"]
    ):
        raise RuntimeError("IEEE-754 0x6400 magic-bias proof failed")

    occ_by_name = {o["kernel_name"]: o for o in report["occupancy_reports"]}
    if occ_by_name["E33_INT8_WMMA_BS64_padded"]["max_active_blocks_per_sm"] != 1:
        raise RuntimeError("E33 occupancy must be 1 CTA/SM")
    if occ_by_name["E35_INT8_WMMA_BS32_padded"]["max_active_blocks_per_sm"] != 2:
        raise RuntimeError("E35 occupancy must be 2 CTAs/SM")
    if occ_by_name["FreeToken_unpatched_extend_tile_negative_control"]["legal"]:
        raise RuntimeError(
            "98 KiB negative control must be rejected as illegal on sm_75"
        )

    cross_eq = report["e35_vs_shared_fp16_crossover"]["equal_bw_bound"]
    cross_opt = report["e35_vs_shared_fp16_crossover"]["optimistic_2xocc_bound"]
    if (
        cross_eq["byte_parity_m_exact"] != 5
        or cross_eq["first_latency_loss_m"] != 5
        or cross_eq["crossover_window_m"] != [4, 5]
        or cross_eq["pow2_first_latency_loss_m"] != 8
        or cross_eq["pow2_crossover_window_m"] != [4, 8]
    ):
        raise RuntimeError(
            "Equal-BW E35 vs Shared-FP16 dense crossover mismatch "
            f"(first_loss={cross_eq['first_latency_loss_m']}, "
            f"window={cross_eq['crossover_window_m']}, "
            f"pow2_window={cross_eq['pow2_crossover_window_m']})"
        )
    if (
        cross_opt["byte_parity_m_exact"] != 5
        or cross_opt["first_latency_loss_m"] != 9
        or cross_opt["crossover_window_m"] != [8, 9]
        or cross_opt["pow2_first_latency_loss_m"] != 16
        or cross_opt["pow2_crossover_window_m"] != [8, 16]
    ):
        raise RuntimeError(
            "Optimistic 2x-occ E35 vs Shared-FP16 dense crossover mismatch "
            f"(first_loss={cross_opt['first_latency_loss_m']}, "
            f"window={cross_opt['crossover_window_m']}, "
            f"pow2_window={cross_opt['pow2_crossover_window_m']})"
        )

    dispatch_by_m = {d["m_tokens"]: d for d in report["dual_regime_dispatch_table"]}
    if (
        dispatch_by_m[4]["attention_kernel"]
        != AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE.value
        or dispatch_by_m[5]["attention_kernel"]
        != AttentionRegime.SHARED_FP16_SINGLE_PASS.value
    ):
        raise RuntimeError(
            "Default equal-BW dual-regime dispatcher failed M=4->M=5 switch check"
        )

    return report


def _format_markdown_summary(report: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# Turing (`sm_75`) 32K Dual-Regime Occupancy, XOR-Swizzle & E35 Crossover Report",
        "",
        f"- **Provenance:** `{report['provenance']}` (`e35_silicon_status`: `{report['e35_silicon_status']}`)",
        (
            f"- **Swizzle Formula:** `{report['xor_swizzle_proof']['formula']}` — "
            f"`all_full_xor_conflict_free={report['xor_swizzle_proof']['all_full_xor_conflict_free']}`, "
            f"`positive_controls={report['xor_swizzle_proof']['positive_controls_detected_conflicts']}`"
        ),
        (
            f"- **0x6400 Magic-Bias Unpack:** INT8 "
            f"`{report['magic_bias_0x6400_proofs']['int8_to_fp16']['exact_matches']}/256` exact, "
            f"INT4 `{report['magic_bias_0x6400_proofs']['int4_to_fp16']['exact_matches']}/16` exact"
        ),
        "",
        "## 1. 64 KiB Shared-Memory Occupancy (`sm_75`)",
        "",
        "| Kernel | SMEM Req (B) | SMEM Alloc (B) | Legal | CTAs/SM | Warps/SM | Occ (%) | Limiting Factors |",
        "|---|---:|---:|:---:|---:|---:|---:|---|",
    ]
    for o in report["occupancy_reports"]:
        lim = ", ".join(o["limiting_factors"])
        lines.append(
            f"| `{o['kernel_name']}` | `{o['smem_requested_bytes']}` | "
            f"`{o['smem_allocated_bytes']}` | `{o['legal']}` | "
            f"`{o['max_active_blocks_per_sm']}` | `{o['max_active_warps_per_sm']}` | "
            f"`{o['occupancy_pct']:.1f}%` | `{lim}` |"
        )
    cross_eq = report["e35_vs_shared_fp16_crossover"]["equal_bw_bound"]
    cross_opt = report["e35_vs_shared_fp16_crossover"]["optimistic_2xocc_bound"]
    lines.extend(
        [
            "",
            "## 2. E35 (`BMG=16` INT8-KV) vs Shared-FP16 (`BM=64`) Crossover (`M = 1..16`)",
            "",
            (
                f"- **Equal-BW (`0.80/0.80`):** exact byte parity at `M={cross_eq['byte_parity_m_exact']}`, "
                f"dense loss at `M={cross_eq['first_latency_loss_m']}` (window `{tuple(cross_eq['crossover_window_m'])}`), "
                f"powers-of-two window `{tuple(cross_eq['pow2_crossover_window_m'])}`."
            ),
            (
                f"- **Optimistic 2x-occ (`0.85/0.80`):** dense loss at `M={cross_opt['first_latency_loss_m']}` "
                f"(window `{tuple(cross_opt['crossover_window_m'])}`), "
                f"powers-of-two window `{tuple(cross_opt['pow2_crossover_window_m'])}`."
            ),
            "",
            "| `M` | E35 Passes | FP16 Passes | E35 KV (MiB) | FP16 KV (MiB) | KV Byte Ratio | Equal-BW Speedup | Winner |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for pt in report["e35_vs_shared_fp16_crossover"]["equal_bw_bound"]["points"]:
        lines.append(
            f"| `{pt['m_tokens']}` | `{pt['e35_mg_tiles']}` | `{pt['shared_fp16_tiles']}` | "
            f"`{pt['e35_logical_kv_mib']:.1f}` | `{pt['shared_fp16_logical_kv_mib']:.1f}` | "
            f"`{pt['kv_byte_ratio_e35_over_fp16']:.4f}x` | "
            f"`{pt['e35_speedup_vs_shared_fp16_x']:.4f}x` | `{pt['winner']}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Turing (sm_75) 32K Dual-Regime Occupancy, XOR-Swizzle Bank-Conflict Prover "
            "& E35 vs Shared-FP16 Regime-Switch Analyzer"
        )
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run fail-closed mathematical & positive-control self-tests",
    )
    parser.add_argument(
        "--p0c-receipt",
        type=Path,
        default=None,
        help="Optional path to benchmarks/receipts/p0c_occupancy_ptxas.json for receipt verification",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        report = run_self_test(receipt_path=args.p0c_receipt)
        p0c_n = (
            len(report["p0c_receipt_cross_checks"])
            if report["p0c_receipt_cross_checks"] is not None
            else 0
        )
        sw_cases = sum(
            p["cases_checked"] for p in report["xor_swizzle_proof"]["pattern_summaries"]
        )
        cross_eq = report["e35_vs_shared_fp16_crossover"]["equal_bw_bound"]
        cross_opt = report["e35_vs_shared_fp16_crossover"]["optimistic_2xocc_bound"]
        print(
            f"SM75-DUAL-REGIME-SELFTEST-PASS: occupancy={len(report['occupancy_reports'])} "
            f"p0c_verified={p0c_n} swizzle_cases={sw_cases} "
            f"magic_int8=256/256 magic_int4=16/16 "
            f"crossover_eq_dense={tuple(cross_eq['crossover_window_m'])} "
            f"crossover_opt_dense={tuple(cross_opt['crossover_window_m'])} "
            f"crossover_opt_pow2={tuple(cross_opt['pow2_crossover_window_m'])}"
        )
        return 0

    report = build_full_analysis_report(receipt_path=args.p0c_receipt)
    _assert_finite(report)
    if args.format == "markdown":
        sys.stdout.write(_format_markdown_summary(report))
    else:
        sys.stdout.write(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
