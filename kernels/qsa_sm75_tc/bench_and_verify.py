#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Correctness verification + performance benchmark for qsa_sm75_tc.

Compares:
  - qsa_prefill_fp16_sm75 (fp32-acc PV and fp16-acc PV)
  - qsa_prefill_k8v5_sm75 (symmetric signed int5 & asymmetric uint5 + v_zeros; fp32/fp16-acc PV)
  - Triton 3.6 tl.dot sparse-paged baseline (FP16 & K8V5)
  - Dense PyTorch SDPA over matched selected token count (Tkv_eff = max_selected * page_size)
against an exact FP32 PyTorch reference, and emits a clean JSON receipt.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import time
from collections.abc import Callable
from typing import Any, TypedDict

import torch
import torch.nn.functional as F
from qsa_sm75_tc import (
    HEAD_DIM,
    pack_k8v5,
    qsa_prefill_fp16_sm75,
    qsa_prefill_k8v5_sm75,
    unpack_k8v5,
)

try:
    import triton
    from qsa_sm75_tc.triton_baseline import (
        qsa_prefill_fp16_triton,
        qsa_prefill_k8v5_triton,
    )

    _HAS_TRITON = True
except ImportError:
    triton = None
    _HAS_TRITON = False


class _VerifyCaseRequired(TypedDict):
    name: str
    Tq: int
    num_pages: int
    max_selected: int
    Hq: int
    Hkv: int
    causal: bool


class _VerifyCase(_VerifyCaseRequired, total=False):
    unsorted: bool
    partial_counts: bool
    inject_invalid: bool
    q_offset: int | None
    asymmetric_k8v5: bool


class _BenchShapeRequired(TypedDict):
    name: str
    Tq: int
    num_pages: int
    max_selected: int
    Hq: int
    Hkv: int
    causal: bool


class _BenchShape(_BenchShapeRequired, total=False):
    unsorted: bool


def qsa_ref_fp32(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float,
    causal: bool,
    q_offset: int | None = None,
) -> torch.Tensor:
    """Exact FP32 sparse-paged GQA reference matching the CUDA and Triton contract."""
    Tq, Hq, D = q.shape
    num_pages, page_size, Hkv, _ = k_pages.shape
    grp = Hq // Hkv
    num_q_blocks = (Tq + 63) // 64
    offs = (num_pages * page_size - Tq) if q_offset is None else int(q_offset)

    qf = q.float()
    kf = k_pages.float()
    vf = v_pages.float()
    out = torch.zeros((Tq, Hq, D), dtype=torch.float32, device=q.device)

    for qb in range(num_q_blocks):
        r0 = qb * 64
        r1 = min(r0 + 64, Tq)
        rows = torch.arange(r0, r1, device=q.device, dtype=torch.int64)
        for hk in range(Hkv):
            cnt = int(block_counts[qb, hk].item())
            cnt = max(0, min(cnt, block_indices.shape[2]))
            if cnt == 0:
                continue
            pids = block_indices[qb, hk, :cnt].to(torch.int64)
            valid_page = (pids >= 0) & (pids < num_pages)
            safe_pids = torch.where(valid_page, pids, torch.zeros_like(pids))

            # Gather [cnt, page_size, D]
            k_sel = kf[safe_pids, :, hk, :].reshape(-1, D)
            v_sel = vf[safe_pids, :, hk, :].reshape(-1, D)
            tok_valid = valid_page[:, None].expand(cnt, page_size).reshape(-1)
            tok_pos = (
                safe_pids[:, None] * page_size + torch.arange(page_size, device=q.device)[None, :]
            ).reshape(-1)

            q_sub = qf[r0:r1, hk * grp : (hk + 1) * grp, :].transpose(0, 1)  # [grp, R, D]
            scores = torch.matmul(q_sub, k_sel.transpose(0, 1)) * scale  # [grp, R, N]
            mask = tok_valid[None, :].expand(r1 - r0, -1)
            if causal:
                mask = mask & (tok_pos[None, :] <= (rows[:, None] + offs))
            scores = scores.masked_fill(~mask[None, :, :], float("-inf"))

            row_has_any = mask.any(dim=-1)  # [R]
            safe_scores = scores.clone()
            safe_scores[:, ~row_has_any, :] = 0.0
            probs = torch.softmax(safe_scores, dim=-1)
            probs[:, ~row_has_any, :] = 0.0
            out[r0:r1, hk * grp : (hk + 1) * grp, :] = torch.matmul(probs, v_sel).transpose(0, 1)
    return out


def compute_metrics(out: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    out_f = out.float()
    ref_f = ref.float()
    all_finite = bool(torch.isfinite(out_f).all().item())
    diff = out_f - ref_f
    max_abs_err = float(diff.abs().max().item()) if diff.numel() else 0.0
    ref_norm = float(ref_f.norm().item())
    diff_norm = float(diff.norm().item())
    rel_l2 = (diff_norm / ref_norm) if ref_norm > 0.0 else diff_norm
    if ref_norm > 0.0 and float(out_f.norm().item()) > 0.0:
        cosine_sim = float(
            F.cosine_similarity(out_f.reshape(1, -1), ref_f.reshape(1, -1)).item()
        )
    elif diff_norm == 0.0:
        cosine_sim = 1.0
    else:
        cosine_sim = 0.0
    return {
        "max_abs_err": max_abs_err,
        "rel_l2": rel_l2,
        "cosine_sim": cosine_sim,
        "all_finite": all_finite,
    }


def make_inputs(
    Tq: int,
    num_pages: int,
    max_selected: int,
    Hq: int,
    Hkv: int,
    page_size: int = 64,
    seed: int = 0,
    unsorted: bool = True,
    partial_counts: bool = False,
    inject_invalid: bool = False,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(Tq, Hq, HEAD_DIM, device=device, dtype=torch.float16, generator=gen) * 0.5
    k_pages = (
        torch.randn(num_pages, page_size, Hkv, HEAD_DIM, device=device, dtype=torch.float16, generator=gen)
        * 0.5
    )
    v_pages = (
        torch.randn(num_pages, page_size, Hkv, HEAD_DIM, device=device, dtype=torch.float16, generator=gen)
        * 0.5
    )

    num_q_blocks = (Tq + 63) // 64
    block_indices = torch.full((num_q_blocks, Hkv, max_selected), -1, device=device, dtype=torch.int32)
    block_counts = torch.full((num_q_blocks, Hkv), max_selected, device=device, dtype=torch.int32)

    for qb in range(num_q_blocks):
        for hk in range(Hkv):
            take = min(max_selected, num_pages)
            if unsorted:
                perm = torch.randperm(num_pages, device=device, generator=gen)[:take]
            else:
                perm = torch.arange(take, device=device)
            block_indices[qb, hk, :take] = perm.to(torch.int32)
            cnt = take
            if partial_counts:
                if (qb + hk) % 4 == 0:
                    cnt = 0
                elif (qb + hk) % 2 == 1:
                    cnt = max(1, take // 2)
            block_counts[qb, hk] = cnt
            if inject_invalid and cnt > 0:
                block_indices[qb, hk, 0] = -1
                if cnt > 2:
                    block_indices[qb, hk, cnt - 1] = num_pages + 7

    return q, k_pages, v_pages, block_indices, block_counts


def count_active_pairs(
    Tq: int,
    num_pages: int,
    page_size: int,
    Hkv: int,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    causal: bool,
    q_offset: int | None,
) -> int:
    """Count exact unmasked (query_row, key_token, kv_head) pairs for honest TFLOPS."""
    offs = (num_pages * page_size - Tq) if q_offset is None else int(q_offset)
    bi_cpu = block_indices.cpu()
    bc_cpu = block_counts.cpu()
    num_q_blocks = (Tq + 63) // 64
    total_pairs = 0
    for qb in range(num_q_blocks):
        r0 = qb * 64
        r1 = min(r0 + 64, Tq)
        rows = torch.arange(r0, r1, dtype=torch.int64) + offs
        for hk in range(Hkv):
            cnt = max(0, min(int(bc_cpu[qb, hk].item()), bi_cpu.shape[2]))
            if cnt == 0:
                continue
            pids = bi_cpu[qb, hk, :cnt].to(torch.int64)
            pids = pids[(pids >= 0) & (pids < num_pages)]
            if pids.numel() == 0:
                continue
            if not causal:
                total_pairs += (r1 - r0) * int(pids.numel()) * page_size
            else:
                tok_pos = (pids[:, None] * page_size + torch.arange(page_size)[None, :]).reshape(-1)
                total_pairs += int((tok_pos[None, :] <= rows[:, None]).sum().item())
    return total_pairs


def bench_cuda(fn: Callable[[], torch.Tensor], warmup: int = 10, reps: int = 50) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    n = len(times)
    mid = n // 2
    median = times[mid] if n % 2 == 1 else 0.5 * (times[mid - 1] + times[mid])
    p95_idx = min(n - 1, math.ceil(0.95 * n) - 1)
    return {
        "median_ms": median,
        "min_ms": times[0],
        "p95_ms": times[p95_idx],
    }


def run_sdpa_dense(
    q: torch.Tensor,
    k_dense: torch.Tensor,
    v_dense: torch.Tensor,
    scale: float,
    causal: bool,
) -> torch.Tensor:
    # Shapes: q [1, Hq, Tq, D], k/v [1, Hq, Tkv_eff, D] (pre-expanded GQA for PyTorch compat)
    return F.scaled_dot_product_attention(q, k_dense, v_dense, is_causal=causal, scale=scale)


def verify_suite(skip_triton: bool) -> list[dict[str, Any]]:
    cases: list[_VerifyCase] = [
        {"name": "qwen4_1tile_causal", "Tq": 64, "num_pages": 32, "max_selected": 8, "Hq": 16, "Hkv": 2, "causal": True},
        {"name": "gqa_noncausal", "Tq": 128, "num_pages": 32, "max_selected": 8, "Hq": 16, "Hkv": 2, "causal": False},
        {"name": "sparse_4tiles_causal", "Tq": 256, "num_pages": 64, "max_selected": 16, "Hq": 16, "Hkv": 2, "causal": True},
        {"name": "tail_tq300_gqa6", "Tq": 300, "num_pages": 64, "max_selected": 12, "Hq": 24, "Hkv": 4, "causal": True},
        {"name": "tiny_tq37_mha", "Tq": 37, "num_pages": 16, "max_selected": 6, "Hq": 8, "Hkv": 8, "causal": True},
        {"name": "sparse_512_32sel", "Tq": 512, "num_pages": 128, "max_selected": 32, "Hq": 16, "Hkv": 2, "causal": True},
        {
            "name": "dense_1024_causal",
            "Tq": 1024,
            "num_pages": 16,
            "max_selected": 16,
            "Hq": 16,
            "Hkv": 2,
            "causal": True,
            "unsorted": False,
        },
        {
            "name": "edge_zero_counts_invalid_pids",
            "Tq": 192,
            "num_pages": 32,
            "max_selected": 10,
            "Hq": 16,
            "Hkv": 2,
            "causal": True,
            "partial_counts": True,
            "inject_invalid": True,
        },
        {
            "name": "edge_explicit_q_offset_0",
            "Tq": 128,
            "num_pages": 32,
            "max_selected": 16,
            "Hq": 16,
            "Hkv": 2,
            "causal": True,
            "q_offset": 0,
        },
        {
            "name": "edge_explicit_q_offset_100",
            "Tq": 128,
            "num_pages": 32,
            "max_selected": 16,
            "Hq": 16,
            "Hkv": 2,
            "causal": True,
            "q_offset": 100,
        },
        {
            "name": "edge_asymmetric_v_zeros",
            "Tq": 128,
            "num_pages": 32,
            "max_selected": 12,
            "Hq": 16,
            "Hkv": 2,
            "causal": True,
            "asymmetric_k8v5": True,
        },
    ]

    scale = HEAD_DIM**-0.5
    results: list[dict[str, Any]] = []
    all_ok = True

    for i, cfg in enumerate(cases):
        asym = cfg.get("asymmetric_k8v5", False)
        q_offset = cfg.get("q_offset", None)
        q, k_pages, v_pages, bi, bc = make_inputs(
            Tq=cfg["Tq"],
            num_pages=cfg["num_pages"],
            max_selected=cfg["max_selected"],
            Hq=cfg["Hq"],
            Hkv=cfg["Hkv"],
            seed=100 + i,
            unsorted=cfg.get("unsorted", True),
            partial_counts=cfg.get("partial_counts", False),
            inject_invalid=cfg.get("inject_invalid", False),
        )
        ref_fp16 = qsa_ref_fp32(q, k_pages, v_pages, bi, bc, scale, cfg["causal"], q_offset=q_offset)
        k_i8, k_sc, v_q5, v_sc, v_zr = pack_k8v5(k_pages, v_pages, asymmetric=asym)
        k_deq, v_deq = unpack_k8v5(k_i8, k_sc, v_q5, v_sc, v_zr)
        ref_k8v5 = qsa_ref_fp32(q, k_deq, v_deq, bi, bc, scale, cfg["causal"], q_offset=q_offset)

        entry: dict[str, Any] = {"name": cfg["name"], "config": cfg, "checks": {}}

        o_fp16_f32 = qsa_prefill_fp16_sm75(q, k_pages, v_pages, bi, bc, scale, cfg["causal"], q_offset, fp16_acc_pv=False)
        o_fp16_f16 = qsa_prefill_fp16_sm75(q, k_pages, v_pages, bi, bc, scale, cfg["causal"], q_offset, fp16_acc_pv=True)
        o_k8v5_f32 = qsa_prefill_k8v5_sm75(
            q, k_i8, k_sc, v_q5, v_sc, v_zr, bi, bc, scale, cfg["causal"], q_offset, fp16_acc_pv=False
        )
        o_k8v5_f16 = qsa_prefill_k8v5_sm75(
            q, k_i8, k_sc, v_q5, v_sc, v_zr, bi, bc, scale, cfg["causal"], q_offset, fp16_acc_pv=True
        )

        entry["checks"]["fp16_f32acc"] = compute_metrics(o_fp16_f32, ref_fp16)
        entry["checks"]["fp16_f16acc"] = compute_metrics(o_fp16_f16, ref_fp16)
        entry["checks"]["k8v5_f32acc_vs_deq"] = compute_metrics(o_k8v5_f32, ref_k8v5)
        entry["checks"]["k8v5_f16acc_vs_deq"] = compute_metrics(o_k8v5_f16, ref_k8v5)
        entry["checks"]["k8v5_vs_fp16_info"] = compute_metrics(o_k8v5_f32, ref_fp16)

        if _HAS_TRITON and not skip_triton and i < 3:
            o_tri_fp16 = qsa_prefill_fp16_triton(q, k_pages, v_pages, bi, bc, scale, cfg["causal"], q_offset)
            o_tri_k8v5 = qsa_prefill_k8v5_triton(
                q, k_i8, k_sc, v_q5, v_sc, v_zr, bi, bc, scale, cfg["causal"], q_offset
            )
            entry["checks"]["triton_fp16"] = compute_metrics(o_tri_fp16, ref_fp16)
            entry["checks"]["triton_k8v5_vs_deq"] = compute_metrics(o_tri_k8v5, ref_k8v5)

        for key, m in entry["checks"].items():
            if key == "k8v5_vs_fp16_info":
                continue
            limit = 5e-3 if "f16acc" in key else 2.5e-3
            ok = m["all_finite"] and m["rel_l2"] < limit and m["cosine_sim"] > 0.9999
            m["pass"] = ok
            if not ok:
                all_ok = False

        status = "PASS" if all(v.get("pass", True) for v in entry["checks"].values()) else "FAIL"
        print(
            f"[VERIFY {status}] {cfg['name']:30s} "
            f"fp16_f32={entry['checks']['fp16_f32acc']['rel_l2']:.2e} "
            f"fp16_f16={entry['checks']['fp16_f16acc']['rel_l2']:.2e} "
            f"k8v5_f32={entry['checks']['k8v5_f32acc_vs_deq']['rel_l2']:.2e} "
            f"k8v5_f16={entry['checks']['k8v5_f16acc_vs_deq']['rel_l2']:.2e}"
        )
        results.append(entry)

    # Strided Q view check (head-slice of a wider projection buffer)
    gen = torch.Generator(device="cuda").manual_seed(777)
    qkv = torch.randn(192, 32, HEAD_DIM, device="cuda", dtype=torch.float16, generator=gen) * 0.5
    q_s = qkv[:, :16, :]
    _, k_s, v_s, bi_s, bc_s = make_inputs(192, 32, 8, 16, 2, seed=778)
    ref_s = qsa_ref_fp32(q_s, k_s, v_s, bi_s, bc_s, scale, True)
    o_s = qsa_prefill_fp16_sm75(q_s, k_s, v_s, bi_s, bc_s, scale, True)
    m_s = compute_metrics(o_s, ref_s)
    m_s["pass"] = m_s["all_finite"] and m_s["rel_l2"] < 2.5e-3
    all_ok = all_ok and m_s["pass"]
    print(f"[VERIFY {'PASS' if m_s['pass'] else 'FAIL'}] {'strided_q_slice':30s} rel_l2={m_s['rel_l2']:.2e}")
    results.append({"name": "strided_q_slice", "checks": {"fp16_f32acc": m_s}})

    # CUDA-graph capture smoke test (both kernels)
    cg_ok = True
    try:
        q_g, k_g, v_g, bi_g, bc_g = make_inputs(128, 32, 8, 16, 2, seed=999)
        ki_g, ks_g, vq_g, vs_g, vz_g = pack_k8v5(k_g, v_g, asymmetric=False)
        # Warmup outside capture
        _ = qsa_prefill_fp16_sm75(q_g, k_g, v_g, bi_g, bc_g, scale, True)
        _ = qsa_prefill_k8v5_sm75(q_g, ki_g, ks_g, vq_g, vs_g, vz_g, bi_g, bc_g, scale, True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            og_fp16 = qsa_prefill_fp16_sm75(q_g, k_g, v_g, bi_g, bc_g, scale, True)
            og_k8v5 = qsa_prefill_k8v5_sm75(q_g, ki_g, ks_g, vq_g, vs_g, vz_g, bi_g, bc_g, scale, True)
        g.replay()
        torch.cuda.synchronize()
        ref_g = qsa_ref_fp32(q_g, k_g, v_g, bi_g, bc_g, scale, True)
        mg_fp16 = compute_metrics(og_fp16, ref_g)
        kd_g, vd_g = unpack_k8v5(ki_g, ks_g, vq_g, vs_g, vz_g)
        ref_gk = qsa_ref_fp32(q_g, kd_g, vd_g, bi_g, bc_g, scale, True)
        mg_k8v5 = compute_metrics(og_k8v5, ref_gk)
        cg_ok = mg_fp16["all_finite"] and mg_fp16["rel_l2"] < 2.5e-3 and mg_k8v5["all_finite"] and mg_k8v5["rel_l2"] < 2.5e-3
        print(
            f"[VERIFY {'PASS' if cg_ok else 'FAIL'}] {'cuda_graph_capture':30s} "
            f"fp16={mg_fp16['rel_l2']:.2e} k8v5={mg_k8v5['rel_l2']:.2e}"
        )
        results.append({"name": "cuda_graph_capture", "pass": cg_ok, "fp16": mg_fp16, "k8v5": mg_k8v5})
    except Exception as exc:  # noqa: BLE001 — record CUDA-graph capture diagnostics in receipt
        cg_ok = False
        print(f"[VERIFY FAIL] cuda_graph_capture error: {exc}")
        results.append({"name": "cuda_graph_capture", "pass": False, "error": str(exc)})

    all_ok = all_ok and cg_ok
    if not all_ok:
        raise SystemExit("Verification FAILED — see entries above.")
    return results


def bench_suite(warmup: int, reps: int, skip_triton: bool, skip_sdpa: bool) -> list[dict[str, Any]]:
    shapes: list[_BenchShape] = [
        {"name": "tq512_sel16_gqa8_causal", "Tq": 512, "num_pages": 64, "max_selected": 16, "Hq": 16, "Hkv": 2, "causal": True},
        {"name": "tq1024_sel16_dense_causal", "Tq": 1024, "num_pages": 16, "max_selected": 16, "Hq": 16, "Hkv": 2, "causal": True, "unsorted": False},
        {"name": "tq1024_sel32_gqa8_causal", "Tq": 1024, "num_pages": 128, "max_selected": 32, "Hq": 16, "Hkv": 2, "causal": True},
        {"name": "tq2048_sel32_gqa8_causal", "Tq": 2048, "num_pages": 256, "max_selected": 32, "Hq": 16, "Hkv": 2, "causal": True},
        {"name": "tq1024_sel32_gqa8_noncausal", "Tq": 1024, "num_pages": 128, "max_selected": 32, "Hq": 16, "Hkv": 2, "causal": False},
    ]
    scale = HEAD_DIM**-0.5
    results: list[dict[str, Any]] = []

    for i, cfg in enumerate(shapes):
        causal = cfg["causal"]
        q, k_pages, v_pages, bi, bc = make_inputs(
            Tq=cfg["Tq"],
            num_pages=cfg["num_pages"],
            max_selected=cfg["max_selected"],
            Hq=cfg["Hq"],
            Hkv=cfg["Hkv"],
            seed=2000 + i,
            unsorted=cfg.get("unsorted", True),
        )
        k_i8, k_sc, v_q5, v_sc, v_zr = pack_k8v5(k_pages, v_pages, asymmetric=False)

        active_pairs = count_active_pairs(
            cfg["Tq"], cfg["num_pages"], 64, cfg["Hkv"], bi, bc, causal, None
        )
        grp = cfg["Hq"] // cfg["Hkv"]
        # 4 * HD FLOPs per (q_head, q_tok, k_tok) pair: 2*HD for QK^T + 2*HD for PV
        active_flops = 4.0 * HEAD_DIM * grp * active_pairs
        tkv_eff = cfg["max_selected"] * 64

        timings: dict[str, Any] = {}
        kernels: dict[str, Callable[[], torch.Tensor]] = {
            "fp16_f32acc": functools.partial(qsa_prefill_fp16_sm75, q, k_pages, v_pages, bi, bc, scale, causal, fp16_acc_pv=False),
            "fp16_f16acc": functools.partial(qsa_prefill_fp16_sm75, q, k_pages, v_pages, bi, bc, scale, causal, fp16_acc_pv=True),
            "k8v5_f32acc": functools.partial(qsa_prefill_k8v5_sm75, q, k_i8, k_sc, v_q5, v_sc, v_zr, bi, bc, scale, causal, fp16_acc_pv=False),
            "k8v5_f16acc": functools.partial(qsa_prefill_k8v5_sm75, q, k_i8, k_sc, v_q5, v_sc, v_zr, bi, bc, scale, causal, fp16_acc_pv=True),
        }
        if _HAS_TRITON and not skip_triton:
            kernels["triton_fp16"] = functools.partial(qsa_prefill_fp16_triton, q, k_pages, v_pages, bi, bc, scale, causal)
            kernels["triton_k8v5"] = functools.partial(qsa_prefill_k8v5_triton, q, k_i8, k_sc, v_q5, v_sc, v_zr, bi, bc, scale, causal)

        for kname, fn in kernels.items():
            t = bench_cuda(fn, warmup=warmup, reps=reps)
            t["effective_tflops"] = active_flops / (t["median_ms"] * 1e9)
            timings[kname] = t

        if not skip_sdpa:
            # Dense PyTorch SDPA over matched effective token count Tkv_eff = max_selected * page_size
            q_sdpa = q.transpose(0, 1).unsqueeze(0).contiguous()  # [1, Hq, Tq, D]
            k_eff = (
                k_pages[: cfg["max_selected"]]
                .reshape(tkv_eff, cfg["Hkv"], HEAD_DIM)
                .repeat_interleave(grp, dim=1)
                .transpose(0, 1)
                .unsqueeze(0)
                .contiguous()
            )
            v_eff = (
                v_pages[: cfg["max_selected"]]
                .reshape(tkv_eff, cfg["Hkv"], HEAD_DIM)
                .repeat_interleave(grp, dim=1)
                .transpose(0, 1)
                .unsqueeze(0)
                .contiguous()
            )
            t_sdpa = bench_cuda(
                functools.partial(run_sdpa_dense, q_sdpa, k_eff, v_eff, scale, causal),
                warmup=warmup,
                reps=reps,
            )
            sdpa_pairs = cfg["Tq"] * tkv_eff
            if causal:
                # PyTorch SDPA is_causal=True uses top-left alignment (col <= row).
                rows = torch.arange(cfg["Tq"])
                sdpa_pairs = int((torch.arange(tkv_eff)[None, :] <= rows[:, None]).sum().item())
            sdpa_flops = 4.0 * HEAD_DIM * cfg["Hq"] * sdpa_pairs
            sdpa_entry: dict[str, Any] = dict(t_sdpa)
            sdpa_entry["effective_tflops"] = sdpa_flops / (t_sdpa["median_ms"] * 1e9)
            sdpa_entry["tkv_eff"] = tkv_eff
            sdpa_entry["causal_alignment"] = "top_left" if causal else "none"
            timings["sdpa_dense_eff"] = sdpa_entry

        speedups: dict[str, float] = {}
        if "triton_fp16" in timings:
            speedups["fp16_f32acc_vs_triton_fp16"] = timings["triton_fp16"]["median_ms"] / timings["fp16_f32acc"]["median_ms"]
            speedups["fp16_f16acc_vs_triton_fp16"] = timings["triton_fp16"]["median_ms"] / timings["fp16_f16acc"]["median_ms"]
        if "triton_k8v5" in timings:
            speedups["k8v5_f32acc_vs_triton_k8v5"] = timings["triton_k8v5"]["median_ms"] / timings["k8v5_f32acc"]["median_ms"]
            speedups["k8v5_f16acc_vs_triton_k8v5"] = timings["triton_k8v5"]["median_ms"] / timings["k8v5_f16acc"]["median_ms"]
        if "sdpa_dense_eff" in timings:
            speedups["fp16_f32acc_vs_sdpa_eff"] = timings["sdpa_dense_eff"]["median_ms"] / timings["fp16_f32acc"]["median_ms"]
            speedups["fp16_f16acc_vs_sdpa_eff"] = timings["sdpa_dense_eff"]["median_ms"] / timings["fp16_f16acc"]["median_ms"]

        row = {
            "name": cfg["name"],
            "config": cfg,
            "active_pairs_per_kv_head": active_pairs,
            "active_flops": active_flops,
            "timings": timings,
            "speedups": speedups,
        }
        results.append(row)

        parts = [f"[BENCH] {cfg['name']:28s}"]
        for kname in ("fp16_f32acc", "fp16_f16acc", "k8v5_f32acc", "k8v5_f16acc", "triton_fp16", "triton_k8v5", "sdpa_dense_eff"):
            if kname in timings:
                t = timings[kname]
                parts.append(f"{kname}={t['median_ms']:.3f}ms ({t['effective_tflops']:.2f}T)")
        print(" | ".join(parts))
        if speedups:
            sp = ", ".join(f"{k}={v:.2f}x" for k, v in speedups.items())
            print(f"        speedups: {sp}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and benchmark qsa_sm75_tc.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--skip-triton", action="store_true")
    parser.add_argument("--skip-sdpa", action="store_true")
    parser.add_argument("--only-verify", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--out", type=str, default="qsa_sm75_tc_results.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required.")

    props = torch.cuda.get_device_properties(0)
    meta = {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "shared_memory_per_block_optin": getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": getattr(triton, "__version__", None) if _HAS_TRITON else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"Device: {meta['device_name']} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    print(f"PyTorch {meta['torch_version']} | CUDA {meta['cuda_version']} | Triton {meta['triton_version']}")

    receipt: dict[str, Any] = {"meta": meta, "verify": [], "bench": []}
    if not args.bench_only:
        receipt["verify"] = verify_suite(skip_triton=args.skip_triton)
    if not args.only_verify:
        receipt["bench"] = bench_suite(
            warmup=args.warmup,
            reps=args.reps,
            skip_triton=args.skip_triton,
            skip_sdpa=args.skip_sdpa,
        )

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"Saved JSON receipt to {args.out}")


if __name__ == "__main__":
    main()
