# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for the Turing (sm_75) 32K dual-regime occupancy,
XOR-swizzle bank-conflict prover, and E35 vs shared-FP16 crossover analyzer.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from analyzers.sm75_32k_dual_regime import (
    RTX_2080_TI_SM75,
    SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES,
    SM75_MAX_SMEM_PER_SM_BYTES,
    SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES,
    TESLA_T4_SM75,
    AttentionRegime,
    AttentionWorkload,
    KernelLaunchSpec,
    LinearRegime,
    SwizzleScheme,
    analyze_e35_vs_shared_fp16_crossover,
    analyze_kv_reread_amplification,
    analyze_sm75_occupancy,
    analyze_warp_16b_transaction,
    build_full_analysis_report,
    compute_e29_wmma_smem_breakdown,
    compute_e33_smem_breakdown,
    compute_e35_smem_breakdown,
    compute_qsa_sm75_tc_smem_breakdown,
    prove_magic_bias_0x6400_int4_to_fp16,
    prove_magic_bias_0x6400_int8_to_fp16,
    prove_sm75_swizzle_suite,
    prove_swizzle_bijection_and_involution,
    recommend_dual_regime_dispatch,
    run_self_test,
    swizzle_col16,
    verify_against_p0c_occupancy_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYZER_SCRIPT = REPO_ROOT / "analyzers" / "sm75_32k_dual_regime.py"
P0C_OCCUPANCY_RECEIPT = (
    REPO_ROOT / "benchmarks" / "receipts" / "p0c_occupancy_ptxas.json"
)


# ---------------------------------------------------------------------------
# 1. Exact Turing sm_75 64 KiB SMEM & Register Occupancy Tests
# ---------------------------------------------------------------------------
def test_occupancy_cross_validates_against_p0c_ptxas_receipt(tmp_path: Path) -> None:
    assert P0C_OCCUPANCY_RECEIPT.is_file()
    verified = verify_against_p0c_occupancy_receipt(P0C_OCCUPANCY_RECEIPT)
    # 5 kernel configs x 2 GPUs (Tesla T4 + RTX 2080 Ti) = 10 checked-in receipt entries
    assert len(verified) == 10
    by_key = {(r["device"], r["config"]): r for r in verified}
    assert (
        by_key[("tesla_t4", "Config<64,true>_outF16")]["max_active_blocks_per_sm"] == 1
    )
    assert by_key[("tesla_t4", "Config<64,true>_outF16")]["limiting_factors"] == [
        "smem"
    ]
    assert by_key[("tesla_t4", "Config<128,true>_outF16")]["occupancy_pct"] == 25.0
    assert by_key[("tesla_t4", "Config<128,false>_outF16")]["legal"] is False
    assert by_key[("rtx_2080_ti", "Config<64,true>_outF16")]["limiting_factors"] == [
        "smem"
    ]
    assert (
        by_key[("rtx_2080_ti", "Config<128,false>_outF16")]["max_active_blocks_per_sm"]
        == 0
    )

    # Fail-closed when kernel_attrs is missing, empty, or non-mapping (never silently pass)
    valid_raw = json.loads(P0C_OCCUPANCY_RECEIPT.read_text(encoding="utf-8"))
    bad_kernel_attrs_payloads: tuple[dict[str, Any], ...] = (
        {
            "schema": "p0c_occupancy_ptxas_v1",
            "devices": {"tesla_t4": {"device": "Tesla T4"}},
        },
        {
            "schema": "p0c_occupancy_ptxas_v1",
            "devices": {"tesla_t4": {"kernel_attrs": {}}},
        },
        {
            "schema": "p0c_occupancy_ptxas_v1",
            "devices": {"tesla_t4": {"kernel_attrs": []}},
        },
        {
            "schema": "p0c_occupancy_ptxas_v1",
            "devices": {
                "tesla_t4": valid_raw["devices"]["tesla_t4"],
                "empty_dev": {"kernel_attrs": {}},
            },
        },
    )
    for idx, payload in enumerate(bad_kernel_attrs_payloads):
        bad_path = tmp_path / f"bad_receipt_{idx}.json"
        bad_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="kernel_attrs"):
            verify_against_p0c_occupancy_receipt(bad_path)

    empty_dev_path = tmp_path / "empty_dev_receipt.json"
    empty_dev_path.write_text(
        json.dumps({"schema": "p0c_occupancy_ptxas_v1", "devices": {"tesla_t4": {}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty mapping"):
        verify_against_p0c_occupancy_receipt(empty_dev_path)


def test_occupancy_receipt_rejects_fractional_and_non_integer_values(
    tmp_path: Path,
) -> None:
    """Receipt validator and KernelLaunchSpec must fail closed on non-integer fields."""
    base_raw = json.loads(P0C_OCCUPANCY_RECEIPT.read_text(encoding="utf-8"))

    # Every integer receipt field must reject fractional floats (never silent int() truncation),
    # integral floats (e.g. 1.0), booleans (True/False), strings ("1"), and missing keys.
    fractional_int_cases: tuple[tuple[str, Any], ...] = (
        ("max_active_blocks_per_sm", 1.5),
        ("max_active_blocks_per_sm", 1.0),
        ("max_active_blocks_per_sm", True),
        ("max_active_blocks_per_sm", "1"),
        ("max_active_warps_per_sm", 4.5),
        ("num_regs", 252.5),
        ("threads_per_block", 128.5),
        ("shared_size_bytes_static", 0.5),
        ("dynamic_smem_req", 49152.5),
        ("max_smem_per_sm", 65536.5),
        ("set_attr_err", 0.5),
        ("set_attr_err", False),
        ("regs_per_thread_rounded_turing", 256.5),
        ("regs_per_block", 32768.5),
        ("warps_per_block", 4.5),
        ("blocks_limit_by_regs", 2.5),
        ("blocks_limit_by_smem", 1.5),
        ("blocks_limit_by_warps", 8.5),
    )
    for idx, (field_name, bad_val) in enumerate(fractional_int_cases):
        mutated = copy.deepcopy(base_raw)
        mutated["devices"]["tesla_t4"]["kernel_attrs"]["Config<64,true>_outF16"][
            field_name
        ] = bad_val
        p = tmp_path / f"bad_int_{idx}_{field_name}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(ValueError, match="exact integer"):
            verify_against_p0c_occupancy_receipt(p)

    # Numeric float fields must reject bools (True == 1.0), strings, and non-RFC-8259 constants.
    bad_num_cases: tuple[tuple[str, Any], ...] = (
        ("warps_per_scheduler_4sched", True),
        ("occupancy_pct", "12.5"),
        ("smem_pct_of_sm", None),
        ("regs_pct_of_sm", False),
    )
    for idx, (field_name, bad_val) in enumerate(bad_num_cases):
        mutated = copy.deepcopy(base_raw)
        mutated["devices"]["tesla_t4"]["kernel_attrs"]["Config<64,true>_outF16"][
            field_name
        ] = bad_val
        p = tmp_path / f"bad_num_{idx}_{field_name}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(ValueError, match="finite number"):
            verify_against_p0c_occupancy_receipt(p)

    # Non-RFC-8259 JSON NaN/Infinity must fail closed.
    nan_text = P0C_OCCUPANCY_RECEIPT.read_text(encoding="utf-8").replace(
        '"occupancy_pct": 12.5', '"occupancy_pct": NaN', 1
    )
    nan_path = tmp_path / "nan_receipt.json"
    nan_path.write_text(nan_text, encoding="utf-8")
    with pytest.raises(ValueError, match="Non-RFC-8259"):
        verify_against_p0c_occupancy_receipt(nan_path)

    # Missing required field and non-object JSON root must raise ValueError.
    missing = copy.deepcopy(base_raw)
    del missing["devices"]["tesla_t4"]["kernel_attrs"]["Config<64,true>_outF16"][
        "max_active_blocks_per_sm"
    ]
    missing_path = tmp_path / "missing_field.json"
    missing_path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required integer field"):
        verify_against_p0c_occupancy_receipt(missing_path)

    list_root_path = tmp_path / "list_root.json"
    list_root_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        verify_against_p0c_occupancy_receipt(list_root_path)

    # KernelLaunchSpec itself must also reject fractional floats and booleans fail-closed.
    with pytest.raises(ValueError, match="threads_per_block must be an exact integer"):
        KernelLaunchSpec(
            name="frac_threads",
            threads_per_block=cast(Any, 128.5),
            regs_per_thread=64,
        )
    with pytest.raises(ValueError, match="regs_per_thread must be an exact integer"):
        KernelLaunchSpec(
            name="bool_regs",
            threads_per_block=128,
            regs_per_thread=cast(Any, True),
        )
    with pytest.raises(ValueError, match="static_smem_bytes must be an exact integer"):
        KernelLaunchSpec(
            name="frac_smem",
            threads_per_block=128,
            regs_per_thread=64,
            static_smem_bytes=cast(Any, 1024.5),
        )


def test_e33_vs_e35_exact_smem_and_2x_occupancy_jump() -> None:
    e33_smem = compute_e33_smem_breakdown()
    e35_padded = compute_e35_smem_breakdown(use_xor_swizzle=False)
    e35_xor = compute_e35_smem_breakdown(use_xor_swizzle=True)
    e35_regacc = compute_e35_smem_breakdown(
        use_xor_swizzle=True, register_accum_oacc=True
    )

    # E33: A_MG=16, A_BS=64, A_DPAD=136, A_SPAD=72 -> 41,920 B (41,984 B @ 256B gran) -> 1 CTA/SM
    assert e33_smem.unaligned_total_bytes == 41_920
    assert e33_smem.allocated_bytes_256b == 41_984
    assert e33_smem.optin_required is False
    assert e33_smem.max_ctas_by_smem_64k == 1

    # E35 padded: A_MG=16, A_BS=32, A_DPAD=136, A_SPAD=40 -> 30,016 B (30,208 B alloc) -> 2 CTAs/SM
    assert e35_padded.unaligned_total_bytes == 30_016
    assert e35_padded.allocated_bytes_256b == 30_208
    assert e35_padded.allocated_bytes_256b * 2 == 60_416 <= SM75_MAX_SMEM_PER_SM_BYTES
    assert e35_padded.max_ctas_by_smem_64k == 2

    # E35 XOR-swizzled saves +8-half row padding on sQ, sKV, sAcc (1,280 B/CTA)
    assert e35_xor.unaligned_total_bytes == 28_736
    assert e35_xor.allocated_bytes_256b == 28_928
    assert e35_padded.unaligned_total_bytes - e35_xor.unaligned_total_bytes == 1_280
    assert e35_xor.max_ctas_by_smem_64k == 2

    # Register-accumulated m16n8k8 removes sAcc + sOut -> 4 CTAs/SM by SMEM
    assert e35_regacc.unaligned_total_bytes == 15_680
    assert e35_regacc.allocated_bytes_256b == 15_872
    assert e35_regacc.max_ctas_by_smem_64k == 4

    occ_e33 = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="E33",
            threads_per_block=128,
            regs_per_thread=96,
            static_smem_bytes=e33_smem.unaligned_total_bytes,
        )
    )
    occ_e35 = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="E35",
            threads_per_block=128,
            regs_per_thread=96,
            static_smem_bytes=e35_padded.unaligned_total_bytes,
        )
    )
    assert occ_e33.legal and occ_e35.legal
    assert occ_e33.max_active_blocks_per_sm == 1
    assert occ_e33.occupancy_pct == 12.5
    assert occ_e33.warps_per_scheduler_4sched == 1.0
    assert occ_e33.limiting_factors == ("smem",)

    assert occ_e35.max_active_blocks_per_sm == 2
    assert occ_e35.occupancy_pct == 25.0
    assert occ_e35.warps_per_scheduler_4sched == 2.0
    assert occ_e35.smem_headroom_per_sm_bytes == 65_536 - 2 * 30_208


def test_qsa_sm75_tc_and_e29_wmma_occupancy() -> None:
    qsa = compute_qsa_sm75_tc_smem_breakdown()
    assert qsa.unaligned_total_bytes == 32_768
    assert qsa.allocated_bytes_256b == 32_768
    assert qsa.optin_required is False
    assert qsa.max_ctas_by_smem_64k == 2

    occ_qsa = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="qsa_sm75_tc",
            threads_per_block=128,
            regs_per_thread=128,
            static_smem_bytes=qsa.unaligned_total_bytes,
        )
    )
    assert occ_qsa.legal is True
    assert occ_qsa.max_active_blocks_per_sm == 2
    assert occ_qsa.active_smem_pct_of_sm == 100.0
    assert occ_qsa.smem_headroom_per_sm_bytes == 0

    e29 = compute_e29_wmma_smem_breakdown()
    assert e29.unaligned_total_bytes == 15_616
    assert e29.allocated_bytes_256b == 15_616
    assert e29.max_ctas_by_smem_64k == 4

    occ_e29 = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="E29",
            threads_per_block=128,
            regs_per_thread=80,
            static_smem_bytes=e29.unaligned_total_bytes,
        )
    )
    assert occ_e29.max_active_blocks_per_sm == 4
    assert occ_e29.occupancy_pct == 50.0


def test_occupancy_negative_controls_and_sm75_hard_caps() -> None:
    # 1. FreeToken unpatched 98,304 B > 65,536 B fails even with opt-in
    ft_bad = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="ft_unpatched",
            threads_per_block=128,
            regs_per_thread=64,
            dynamic_smem_bytes=98_304,
            optin_dynamic_smem=True,
        )
    )
    assert ft_bad.legal is False
    assert ft_bad.max_active_blocks_per_sm == 0
    assert ft_bad.limiting_factors == ("illegal_launch",)
    assert any("64 KiB" in r for r in ft_bad.illegality_reasons)

    # 2. Static SMEM > 48 KiB is illegal even when optin_dynamic_smem=True
    static_over = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="static_over_48k",
            threads_per_block=128,
            regs_per_thread=64,
            static_smem_bytes=SM75_MAX_STATIC_SMEM_PER_BLOCK_BYTES + 256,
            optin_dynamic_smem=True,
        )
    )
    assert static_over.legal is False
    assert any("48 KiB static" in r for r in static_over.illegality_reasons)

    # 3. Dynamic SMEM 56 KiB requires opt-in flag
    dyn_no_optin = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="dyn_56k_no_optin",
            threads_per_block=128,
            regs_per_thread=64,
            dynamic_smem_bytes=57_344,
            optin_dynamic_smem=False,
        )
    )
    dyn_with_optin = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="dyn_56k_optin",
            threads_per_block=128,
            regs_per_thread=64,
            dynamic_smem_bytes=57_344,
            optin_dynamic_smem=True,
        )
    )
    assert dyn_no_optin.legal is False
    assert dyn_with_optin.legal is True
    assert dyn_with_optin.max_active_blocks_per_sm == 1

    # 4. 32 KiB carveout rejects 40 KiB block
    carveout_32k = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="carveout_32k",
            threads_per_block=128,
            regs_per_thread=64,
            static_smem_bytes=40_960,
            smem_carveout_bytes=32_768,
        )
    )
    assert carveout_32k.legal is False

    # 5. Registers > 255 or threads > 1024 rejected
    assert (
        analyze_sm75_occupancy(
            KernelLaunchSpec(
                name="regs_256", threads_per_block=128, regs_per_thread=256
            )
        ).legal
        is False
    )
    assert (
        analyze_sm75_occupancy(
            KernelLaunchSpec(
                name="threads_1056", threads_per_block=1056, regs_per_thread=32
            )
        ).legal
        is False
    )

    # 6. Register rounding granularity on sm_75 (8 regs/thread = 256 regs/warp)
    r65 = analyze_sm75_occupancy(
        KernelLaunchSpec(name="r65", threads_per_block=128, regs_per_thread=65)
    )
    assert r65.regs_per_thread_rounded_turing == 72
    assert r65.regs_per_warp == 72 * 32

    # 7. Invalid arguments raise ValueError
    with pytest.raises(ValueError, match="threads_per_block"):
        analyze_sm75_occupancy(
            KernelLaunchSpec(name="zero_t", threads_per_block=0, regs_per_thread=32)
        )
    with pytest.raises(ValueError, match="carveout"):
        analyze_sm75_occupancy(
            KernelLaunchSpec(
                name="bad_carveout",
                threads_per_block=128,
                regs_per_thread=32,
                smem_carveout_bytes=49_152,
            )
        )


def test_occupancy_sm75_subpartition_non_multiple_of_4_warps() -> None:
    """Enforce sm_75 4-warp subpartition register allocation for non-4k-warp CTAs."""
    cases = (
        # (threads, warps, regs_per_thread, expected_blocks_by_regs)
        (96, 3, 128, 4),  # 4 warps/subpart // ceil(3/4)=1 -> 4 (was 5)
        (160, 5, 96, 2),  # 5 warps/subpart // ceil(5/4)=2 -> 2 (was 4)
        (129, 5, 96, 2),  # odd thread count still rounds to 5 warps -> 2
        (160, 5, 128, 2),  # 4 warps/subpart // ceil(5/4)=2 -> 2 (was 3)
        (160, 5, 160, 1),  # 3 warps/subpart // ceil(5/4)=2 -> 1 (was 2)
        (192, 6, 96, 2),  # 5 warps/subpart // ceil(6/4)=2 -> 2 (was 3)
    )
    for threads, expected_warps, regs, expected_blocks in cases:
        rep = analyze_sm75_occupancy(
            KernelLaunchSpec(
                name=f"non4w_{threads}t_{regs}r",
                threads_per_block=threads,
                regs_per_thread=regs,
            )
        )
        assert rep.legal is True
        assert rep.warps_per_block == expected_warps
        assert rep.blocks_limit_by_regs == expected_blocks
        assert rep.max_active_blocks_per_sm == expected_blocks
        assert rep.max_active_warps_per_sm == expected_blocks * expected_warps
        assert rep.limiting_factors == ("registers",)
        warps_per_subpart = math.ceil(expected_warps / 4)
        assert expected_blocks * warps_per_subpart * rep.regs_per_warp <= 16_384
        assert (expected_blocks + 1) * warps_per_subpart * rep.regs_per_warp > 16_384

    # 9w @ 208r fits 65,536 regs/block (59,904) but needs 3*6,656=19,968 > 16,384/subpart
    # -> 0 active blocks MUST be marked legal=False!
    overflow_subpart = analyze_sm75_occupancy(
        KernelLaunchSpec(
            name="subpart_overflow", threads_per_block=288, regs_per_thread=208
        )
    )
    assert overflow_subpart.legal is False
    assert any("subpartition" in r for r in overflow_subpart.illegality_reasons)
    assert overflow_subpart.regs_per_block == 59_904
    assert overflow_subpart.blocks_limit_by_regs == 0
    assert overflow_subpart.max_active_blocks_per_sm == 0
    assert overflow_subpart.limiting_factors == ("illegal_launch",)

    # Invariant: no launch config can ever report legal=True with 0 active blocks
    for threads in (32, 96, 128, 160, 256, 288, 512, 1024):
        for regs in (0, 32, 96, 160, 208, 255):
            rep_inv = analyze_sm75_occupancy(
                KernelLaunchSpec(
                    name=f"inv_{threads}t_{regs}r",
                    threads_per_block=threads,
                    regs_per_thread=regs,
                )
            )
            assert rep_inv.legal == (rep_inv.max_active_blocks_per_sm > 0)

    # Low-register 4-warp block is warp-limited (8), not register-limited (16)
    low_reg_4w = analyze_sm75_occupancy(
        KernelLaunchSpec(name="low_reg_4w", threads_per_block=128, regs_per_thread=32)
    )
    assert low_reg_4w.blocks_limit_by_regs == 16
    assert low_reg_4w.blocks_limit_by_warps == 8
    assert low_reg_4w.max_active_blocks_per_sm == 8
    assert low_reg_4w.limiting_factors == ("warps",)


# ---------------------------------------------------------------------------
# 2. XOR-Swizzle Bank-Conflict Prover Tests
# ---------------------------------------------------------------------------
def test_swizzle_formula_bijection_involution_and_boundary() -> None:
    # Spot-check exact formula: phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)
    assert swizzle_col16(0, 0) == 0
    assert swizzle_col16(0, 8) == 9  # 8 ^ 0 ^ 1 = 9
    assert swizzle_col16(3, 10) == (10 ^ 3 ^ 1)  # 8
    assert swizzle_col16(11, 24) == (24 ^ 3 ^ 3)  # 24

    for rc in (8, 16, 32, 64):
        proof = prove_swizzle_bijection_and_involution(rc, num_rows=64)
        assert proof.is_closed_in_range is True
        assert proof.is_bijection is True
        assert proof.is_involution is True
        assert proof.high_group_preserved is True

    # Positive control on boundary: at rc=128, col16>>3 reaches 8..15, crossing bit 3
    boundary = prove_swizzle_bijection_and_involution(128, num_rows=8)
    assert boundary.high_group_preserved is False


def test_full_xor_swizzle_proves_zero_conflicts_with_positive_controls() -> None:
    suite = prove_sm75_swizzle_suite()
    assert suite.formula == "phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)"
    assert suite.all_full_xor_conflict_free is True
    assert suite.positive_controls_detected_conflicts is True
    assert len(suite.pattern_summaries) >= 15

    by_name = {p.pattern_name: p for p in suite.pattern_summaries}

    # Critical E35 proof: stride-2 16-int8 -> 32B-fp16 STS.128 stores (both halves)
    for phase in (0, 1):
        p = by_name[f"STS.128_e35_stride2_half{phase}_rc16"]
        assert p.full_xor_max_ways == 1
        assert p.full_xor_zero_conflicts is True
        # Positive controls prove why ^(col16 >> 3) is strictly necessary:
        assert p.simple_xor_max_ways == 2
        assert p.unswizzled_max_ways == 2

    # Half-split (rc=16) and 4-quarter (rc=32) STS.128 proofs
    assert by_name["STS.128_half_split_rc16"].full_xor_max_ways == 1
    assert by_name["STS.128_half_split_rc16"].simple_xor_max_ways == 2
    assert by_name["STS.128_half_split_rc16"].unswizzled_max_ways == 8

    assert by_name["STS.128_four_quarter_rc32"].full_xor_max_ways == 1
    assert by_name["STS.128_four_quarter_rc32"].simple_xor_max_ways == 4
    assert by_name["STS.128_four_quarter_rc32"].unswizzled_max_ways == 8

    # All ldmatrix.x4 / x2 / x1 variants: 1-way with full XOR vs 8-way unswizzled
    for rc in (8, 16, 32):
        for prefix in (
            "ldmatrix.x4_16x16_2x2",
            "ldmatrix.x4_trans_8x32_1x4",
            "ldmatrix.x4_32x8_4x1",
            "ldmatrix.x2_16x8",
            "ldmatrix.x1_8x8",
        ):
            p = by_name[f"{prefix}_rc{rc}"]
            assert p.full_xor_max_ways == 1
            assert p.unswizzled_max_ways == 8


def test_warp_bank_simulator_broadcast_and_base_offset_and_errors() -> None:
    # Identical (row, col16) across all 32 lanes broadcasts with 0 bank conflicts
    broadcast_lanes = [(2, 5)] * 32
    rep = analyze_warp_16b_transaction(
        broadcast_lanes, row_chunks16=16, scheme=SwizzleScheme.NONE
    )
    assert rep.conflict_free is True
    assert rep.max_way_conflict == 1
    assert rep.extra_conflict_wavefronts == 0

    # Non-zero 16B-aligned SMEM base offset (e.g., sV at 8192 B, QH at 16384 B)
    ldm_lanes = [(lane & 7, lane >> 3) for lane in range(32)]
    for offset in (0, 8_192, 16_384):
        rep_off = analyze_warp_16b_transaction(
            ldm_lanes,
            row_chunks16=16,
            scheme=SwizzleScheme.FULL_COL16_XOR,
            base_offset_bytes=offset,
        )
        assert rep_off.conflict_free is True
        assert rep_off.actual_wavefronts == 4

    with pytest.raises(ValueError, match="32 warp lanes"):
        analyze_warp_16b_transaction([(0, 0)] * 16, row_chunks16=16)
    with pytest.raises(ValueError, match="out of bounds"):
        analyze_warp_16b_transaction([(0, 16)] * 32, row_chunks16=16)
    with pytest.raises(ValueError, match="multiple of 16"):
        analyze_warp_16b_transaction(
            [(0, 0)] * 32, row_chunks16=16, base_offset_bytes=4
        )

    # Swizzled schemes must reject row_chunks16 values that could map columns outside the row
    for bad_scheme in (SwizzleScheme.SIMPLE_ROW_XOR, SwizzleScheme.FULL_COL16_XOR):
        with pytest.raises(ValueError, match="multiple of 8"):
            analyze_warp_16b_transaction(
                [(5, 0)] * 32, row_chunks16=2, scheme=bad_scheme
            )
        with pytest.raises(ValueError, match="multiple of 8"):
            analyze_warp_16b_transaction(
                [(0, 0)] * 32, row_chunks16=12, scheme=bad_scheme
            )
    with pytest.raises(ValueError, match="closed involutive bound"):
        analyze_warp_16b_transaction(
            [(0, 64)] * 32, row_chunks16=72, scheme=SwizzleScheme.FULL_COL16_XOR
        )
    # Unswizzled NONE scheme with row_chunks16=2 stays strictly in-row
    narrow_unswizzled = analyze_warp_16b_transaction(
        [(5, 0)] * 32, row_chunks16=2, scheme=SwizzleScheme.NONE
    )
    assert narrow_unswizzled.conflict_free is True


# ---------------------------------------------------------------------------
# 3. IEEE-754 0x6400 Magic-Bias Unpack Proof Tests
# ---------------------------------------------------------------------------
def test_magic_bias_0x6400_unpack_bit_exact() -> None:
    i8 = prove_magic_bias_0x6400_int8_to_fp16()
    assert i8.bit_exact_all is True
    assert i8.exact_matches == 256
    assert i8.max_abs_err == 0.0
    assert i8.magic_bias_value == 1152.0

    i4 = prove_magic_bias_0x6400_int4_to_fp16()
    assert i4.bit_exact_all is True
    assert i4.exact_matches == 16
    assert i4.max_abs_err == 0.0
    assert i4.magic_bias_value == 1032.0


# ---------------------------------------------------------------------------
# 4. Multi-Token KV Re-Read Amplification vs Single-Pass m16n8k8 Tests
# ---------------------------------------------------------------------------
def test_kv_reread_amplification_llama3_8b_32k() -> None:
    wl = AttentionWorkload()
    assert wl.gqa_group_size == 4
    assert wl.unique_fp16_kv_bytes == 128 * 1024 * 1024  # 128 MiB
    assert wl.unique_int8_kv_raw_bytes == 64 * 1024 * 1024  # 64 MiB
    assert wl.unique_int8_kv_total_bytes == 65 * 1024 * 1024  # 64 MiB + 1 MiB scales
    assert math.isclose(wl.int8_vram_savings_pct, 49.2188, abs_tol=1e-3)

    rows = analyze_kv_reread_amplification(
        wl,
        m_values=(1, 2, 4, 8, 16, 32),
        tc_bmg=16,
        shared_fp16_bm=64,
        hardware=TESLA_T4_SM75,
    )
    by_m = {r.m_tokens: r for r in rows}

    # Check exact pass counts and amplification vs per-(token, Q-head) SIMT
    assert [by_m[m].tc_m16n8k8_bmg_tiles for m in (1, 2, 4, 8, 16, 32)] == [
        1,
        1,
        1,
        2,
        4,
        8,
    ]
    assert [by_m[m].shared_fp16_bm_tiles for m in (1, 2, 4, 8, 16, 32)] == [
        1,
        1,
        1,
        1,
        1,
        2,
    ]
    assert [by_m[m].per_qhead_simt_passes for m in (1, 2, 4, 8, 16, 32)] == [
        4,
        8,
        16,
        32,
        64,
        128,
    ]
    assert [by_m[m].simt_qhead_vs_tc_amplification_x for m in (1, 2, 4, 8, 16)] == [
        4.0,
        8.0,
        16.0,
        16.0,
        16.0,
    ]

    # MMA row utilization: 25% @ M=1, 50% @ M=2, 100% @ M>=4
    assert by_m[1].tc_mma_row_utilization_pct == 25.0
    assert by_m[2].tc_mma_row_utilization_pct == 50.0
    assert by_m[4].tc_mma_row_utilization_pct == 100.0

    # Key physical byte inflection across M=5..16 (sampled here at powers-of-two M=4, 8, 16):
    assert math.isclose(
        by_m[4].tc_int8_over_shared_fp16_bytes_ratio, 65.0 / 128.0, abs_tol=1e-6
    )
    assert math.isclose(
        by_m[8].tc_int8_over_shared_fp16_bytes_ratio, 130.0 / 128.0, abs_tol=1e-6
    )
    assert math.isclose(
        by_m[16].tc_int8_over_shared_fp16_bytes_ratio, 260.0 / 128.0, abs_tol=1e-6
    )

    # All M=1..16 remain strictly memory-bandwidth bound on T4
    for m in (1, 2, 4, 8, 16):
        assert by_m[m].memory_bound_on_hardware is True
        assert by_m[m].m16n8k8_instructions_per_layer > 0

    # Widening BMG from 16 -> 64 eliminates M=5..16 KV re-read amplification
    wide = {
        r.m_tokens: r
        for r in analyze_kv_reread_amplification(
            wl, m_values=(5, 8, 16), tc_bmg=64, shared_fp16_bm=64
        )
    }
    assert wide[5].tc_m16n8k8_bmg_tiles == 1
    assert wide[8].tc_m16n8k8_bmg_tiles == 1
    assert wide[16].tc_m16n8k8_bmg_tiles == 1
    assert wide[16].tc_int8_over_shared_fp16_bytes_ratio < 0.51


# ---------------------------------------------------------------------------
# 5. E35 vs Shared-FP16 Crossover Boundary (Dense M = 1..16) & Dispatch Tests
# ---------------------------------------------------------------------------
def test_e35_vs_shared_fp16_crossover_dense_and_pow2() -> None:
    wl = AttentionWorkload()

    # Case A: Equal achieved copy BW efficiency (0.80 vs 0.80) on default dense M=1..16
    # Exact byte parity and first latency loss both occur at M=5 (window (4, 5));
    # powers-of-two subset reports (4, 8).
    eq = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=TESLA_T4_SM75,
        e35_bw_efficiency_of_copy=0.80,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert eq.provenance == "analytical_sm75_model"
    assert eq.e35_silicon_status == "staged_unexecuted_analytical_bound"
    assert eq.m_grid == tuple(range(1, 17))
    assert eq.byte_parity_m_exact == 5
    assert eq.byte_parity_m_in_grid == 5
    assert eq.first_latency_loss_m == 5
    assert eq.crossover_window_m == (4, 5)
    assert eq.pow2_first_latency_loss_m == 8
    assert eq.pow2_crossover_window_m == (4, 8)
    assert math.isclose(
        eq.e35_m16_hard_byte_ceiling_ratio_x, 128.0 / 260.0, abs_tol=1e-4
    )

    eq_pts = {p.m_tokens: p for p in eq.points}
    for m in (1, 2, 3, 4):
        assert eq_pts[m].e35_mg_tiles == 1
        assert eq_pts[m].winner == AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE.value
    for m in (5, 6, 7, 8):
        assert eq_pts[m].e35_mg_tiles == 2
        assert math.isclose(
            eq_pts[m].kv_byte_ratio_e35_over_fp16, 130.0 / 128.0, abs_tol=1e-6
        )
        assert eq_pts[m].e35_speedup_vs_shared_fp16_x < 1.0
        assert eq_pts[m].winner == AttentionRegime.SHARED_FP16_SINGLE_PASS.value
    for m in range(9, 17):
        assert eq_pts[m].winner == AttentionRegime.SHARED_FP16_SINGLE_PASS.value
    assert eq_pts[16].e35_speedup_vs_shared_fp16_x < 0.50

    # Case B: Optimistic 2x-occ BW edge (0.85 vs 0.80) on dense M=1..16
    # E35 retains narrow wins across M=5..8 (~1.029x on T4), loses at M=9 (window (8, 9));
    # ONLY when restricted to powers-of-two does the window widen to (8, 16).
    opt85 = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=TESLA_T4_SM75,
        e35_bw_efficiency_of_copy=0.85,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert opt85.byte_parity_m_exact == 5
    assert opt85.first_latency_loss_m == 9
    assert opt85.crossover_window_m == (8, 9)
    assert opt85.pow2_first_latency_loss_m == 16
    assert opt85.pow2_crossover_window_m == (8, 16)
    opt85_pts = {p.m_tokens: p for p in opt85.points}
    for m in (5, 6, 7, 8):
        assert (
            opt85_pts[m].winner == AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE.value
        )
        assert opt85_pts[m].e35_speedup_vs_shared_fp16_x > 1.0
    assert opt85_pts[9].winner == AttentionRegime.SHARED_FP16_SINGLE_PASS.value
    assert opt85_pts[16].winner == AttentionRegime.SHARED_FP16_SINGLE_PASS.value

    # Case C: Stronger 1.25x BW edge (1.00 vs 0.80) STILL loses at M=9 on dense grid
    # and M=16 on powers-of-two.
    opt100 = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=TESLA_T4_SM75,
        e35_bw_efficiency_of_copy=1.00,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert opt100.first_latency_loss_m == 9
    assert opt100.crossover_window_m == (8, 9)
    assert opt100.pow2_first_latency_loss_m == 16
    assert opt100.pow2_crossover_window_m == (8, 16)

    # Case D: Explicit powers-of-two grid reports pow2 window honestly alongside byte_parity_m_exact=5
    pow2_opt = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=TESLA_T4_SM75,
        m_grid=(1, 2, 4, 8, 16, 32),
        e35_bw_efficiency_of_copy=0.85,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert pow2_opt.byte_parity_m_exact == 5
    assert pow2_opt.byte_parity_m_in_grid == 8
    assert pow2_opt.first_latency_loss_m == 16
    assert pow2_opt.crossover_window_m == (8, 16)
    assert pow2_opt.pow2_crossover_window_m == (8, 16)

    # Case E: No-loss grid MUST return None (never fabricate a synthetic (8, 8) window)
    no_loss = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=TESLA_T4_SM75,
        m_grid=(1, 2, 4, 8),
        e35_bw_efficiency_of_copy=0.85,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert no_loss.first_latency_loss_m is None
    assert no_loss.crossover_window_m is None
    assert no_loss.pow2_first_latency_loss_m is None
    assert no_loss.pow2_crossover_window_m is None

    # Widening BMG=64 == BM=64 never reaches byte parity or latency loss
    never_parity = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=TESLA_T4_SM75,
        e35_bmg=64,
        shared_fp16_bm=64,
        e35_bw_efficiency_of_copy=0.80,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert never_parity.byte_parity_m_exact is None
    assert never_parity.byte_parity_m_in_grid is None
    assert never_parity.first_latency_loss_m is None
    assert never_parity.crossover_window_m is None

    # Case F: Same dense crossover physics holds on GeForce RTX 2080 Ti (sm_75)
    rtx_eq = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=RTX_2080_TI_SM75,
        e35_bw_efficiency_of_copy=0.80,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert rtx_eq.first_latency_loss_m == 5
    assert rtx_eq.crossover_window_m == (4, 5)
    rtx_opt = analyze_e35_vs_shared_fp16_crossover(
        workload=wl,
        hardware=RTX_2080_TI_SM75,
        e35_bw_efficiency_of_copy=0.85,
        shared_fp16_bw_efficiency_of_copy=0.80,
    )
    assert rtx_opt.first_latency_loss_m == 9
    assert rtx_opt.crossover_window_m == (8, 9)
    assert rtx_opt.pow2_crossover_window_m == (8, 16)

    with pytest.raises(ValueError, match="non-empty"):
        analyze_e35_vs_shared_fp16_crossover(m_grid=())


def test_dual_regime_dispatch_policy() -> None:
    p1 = recommend_dual_regime_dispatch(1)
    assert p1.linear_kernel == LinearRegime.E28_LDG128_SIMT_M1.value
    assert p1.attention_kernel == AttentionRegime.E17_SPLITK_SIMT_M1.value
    assert p1.e35_mg_tiles == 1

    # M=2..4: single INT8 pass (0.5078x FP16 bytes) -> E35 selected cleanly
    for m in (2, 3, 4):
        pm = recommend_dual_regime_dispatch(m)
        assert pm.linear_kernel == LinearRegime.E29_WMMA_TC_SK2.value
        assert (
            pm.attention_kernel == AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE.value
        )
        assert pm.e35_mg_tiles == 1
        assert pm.shared_fp16_tiles == 1
        assert pm.kv_byte_ratio_e35_over_fp16 < 1.0
        assert "1 INT8 pass" in pm.rationale

    # Dense M=5, 6, 7 (plus 8, 9, 16): default equal-BW threshold switches at M=5
    # where mg_tiles jumps to 2 (1.0156x FP16 bytes), never falsely claiming KV halving.
    for m, expected_tiles in ((5, 2), (6, 2), (7, 2), (8, 2), (9, 3), (16, 4)):
        pm = recommend_dual_regime_dispatch(m)
        assert pm.linear_kernel == LinearRegime.E29_WMMA_TC_SK2.value
        assert pm.attention_kernel == AttentionRegime.SHARED_FP16_SINGLE_PASS.value
        assert pm.e35_mg_tiles == expected_tiles
        assert pm.kv_byte_ratio_e35_over_fp16 >= 1.0
        assert f"{expected_tiles} INT8 passes" in pm.rationale
        assert "halve" not in pm.rationale.lower()

    # Optimistic 2x-occ BW override (attention_crossover_m=9): M=5, 6, 7, 8 pick E35
    # with truthful rationale stating 2 INT8 passes, >=1.0 byte ratio, and BW-edge assumption.
    for m in (5, 6, 7, 8):
        p_opt = recommend_dual_regime_dispatch(m, attention_crossover_m=9)
        assert (
            p_opt.attention_kernel
            == AttentionRegime.E35_INT8_KV_2XOCC_XOR_SWIZZLE.value
        )
        assert p_opt.e35_mg_tiles == 2
        assert math.isclose(
            p_opt.kv_byte_ratio_e35_over_fp16, 130.0 / 128.0, abs_tol=1e-6
        )
        assert "2 INT8 passes" in p_opt.rationale
        assert "1.0156x" in p_opt.rationale
        assert "BW efficiency edge" in p_opt.rationale
        assert "halve" not in p_opt.rationale.lower()

    # Lowered threshold override: M=4 switches to shared-FP16 without falsely claiming re-read parity
    p_override = recommend_dual_regime_dispatch(4, attention_crossover_m=4)
    assert p_override.e35_mg_tiles == 1
    assert p_override.kv_byte_ratio_e35_over_fp16 < 1.0
    assert p_override.attention_kernel == AttentionRegime.SHARED_FP16_SINGLE_PASS.value
    assert "caller-configured threshold" in p_override.rationale

    with pytest.raises(ValueError, match="m_tokens"):
        recommend_dual_regime_dispatch(0)


# ---------------------------------------------------------------------------
# 6. CLI, Pure-Stdlib Isolation, Finite JSON & OPSEC Contract Tests
# ---------------------------------------------------------------------------
def test_analyzer_uses_pure_stdlib_imports_only() -> None:
    tree = ast.parse(
        ANALYZER_SCRIPT.read_text(encoding="utf-8"), filename=ANALYZER_SCRIPT.name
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


def test_standalone_isolated_cli_execution(tmp_path: Path) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    # 1. Self-test with receipt cross-check under python -I -S (isolated, no site-packages)
    proc_self = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(ANALYZER_SCRIPT),
            "--self-test",
            "--p0c-receipt",
            str(P0C_OCCUPANCY_RECEIPT),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_self.returncode == 0, proc_self.stderr
    assert "SM75-DUAL-REGIME-SELFTEST-PASS" in proc_self.stdout
    assert "p0c_verified=10" in proc_self.stdout

    # 2. Strict JSON emission
    proc_json = subprocess.run(
        [sys.executable, "-I", "-S", str(ANALYZER_SCRIPT), "--format", "json"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-RFC-8259 constant: {tok}")

    payload = json.loads(proc_json.stdout, parse_constant=_reject_const)
    assert (
        payload["schema_version"] == "boylenet.turing.sm75_32k_dual_regime_analyzer.v1"
    )
    assert payload["xor_swizzle_proof"]["all_full_xor_conflict_free"] is True

    # 3. Markdown emission
    proc_md = subprocess.run(
        [sys.executable, "-I", "-S", str(ANALYZER_SCRIPT), "--format", "markdown"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_md.returncode == 0, proc_md.stderr
    assert "phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)" in proc_md.stdout
    assert "E35 (`BMG=16` INT8-KV) vs Shared-FP16 (`BM=64`) Crossover" in proc_md.stdout


def test_run_self_test_and_full_report_api() -> None:
    report = run_self_test(receipt_path=P0C_OCCUPANCY_RECEIPT)
    assert report["p0c_receipt_cross_checks"] is not None
    assert len(report["p0c_receipt_cross_checks"]) == 10
    assert build_full_analysis_report()["p0c_receipt_cross_checks"] is None
    assert SM75_MAX_OPTIN_SMEM_PER_BLOCK_BYTES == 65_536
