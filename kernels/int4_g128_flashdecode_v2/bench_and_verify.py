#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible accuracy verification and Cold-L2 / Warm-L2 benchmark CLI for FlashDecode v2.

Supports:
  - Live CUDA + Triton benchmark comparing FP16 Eager, FP16 SDPA (GQA), Wave 10 v1
    scalar ``uint8``, and Wave 11 v2 GQA-fused ``int32`` Split-K INT4-G128 FlashDecode.
  - ``--cpu-check`` mode running the exact 12-case accuracy matrix via pure-PyTorch
    ``run_v2_ref`` on CPU without requiring CUDA or Triton.

Public synthetic workloads only; refuses Tesla T4 in live mode (Wave 11 targets
``sm_80+`` Tensor Core ``tl.dot`` throughput).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from int4_g128_flashdecode_v2 import (
    DEFAULT_GROUP_SIZE,
    HEAD_DIM,
    TORCH_AVAILABLE,
    TRITON_AVAILABLE,
    run_v1,
    run_v2,
)

ACCURACY_CASES: tuple[tuple[str, int, int, int, int, int, int, float], ...] = (
    ("c01_S1_GQA1_sp1", 1, 4, 4, 1, HEAD_DIM, 1, 1.0),
    ("c02_S127_GQA8_sp2", 1, 32, 4, 127, HEAD_DIM, 2, 1.0),
    ("c03_S128_GQA8_sp2", 1, 32, 4, 128, HEAD_DIM, 2, 1.0),
    ("c04_S129_GQA8_sp4_tail", 1, 32, 4, 129, HEAD_DIM, 4, 1.0),
    ("c05_S129_B2_empty_splits", 2, 16, 4, 129, HEAD_DIM, 8, 1.0),
    ("c06_S1025_B1_GQA8_sp8", 1, 32, 4, 1025, HEAD_DIM, 8, 1.0),
    ("c07_S1025_B4_GQA8_sp16", 4, 32, 4, 1025, HEAD_DIM, 16, 1.0),
    ("c08_S4097_B1_GQA8_sp16", 1, 32, 4, 4097, HEAD_DIM, 16, 1.0),
    ("c09_S4097_B2_GQA8_sp32", 2, 32, 4, 4097, HEAD_DIM, 32, 1.0),
    ("c10_S8193_B1_GQA8_sp32", 1, 32, 4, 8193, HEAD_DIM, 32, 1.0),
    ("c11_S16384_B1_GQA8_sp64", 1, 32, 4, 16384, HEAD_DIM, 64, 1.0),
    ("c12_S4097_extreme_logits", 1, 32, 4, 4097, HEAD_DIM, 16, 5.0),
)

BENCH_SHAPES: tuple[tuple[int, int], ...] = (
    (1, 4097),
    (1, 8192),
    (1, 16384),
    (4, 4097),
    (4, 8192),
    (4, 16384),
    (16, 4097),
    (16, 8192),
    (16, 16384),
)

DEFAULT_SEED = 20261231


def _bench_warm_ms(fn: Callable[[], Any], warmup: int = 10, iters: int = 40) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    event_cls: Any = torch.cuda.Event
    e0 = event_cls(enable_timing=True)
    e1 = event_cls(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return float(e0.elapsed_time(e1)) / iters


def _bench_cold_l2_ms(fn: Callable[[], Any], flush_buf: Any, warmup: int = 6, iters: int = 25) -> float:
    import torch

    for _ in range(warmup):
        flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    event_cls: Any = torch.cuda.Event
    events = [(event_cls(enable_timing=True), event_cls(enable_timing=True)) for _ in range(iters)]
    for e0, e1 in events:
        flush_buf.zero_()
        e0.record()
        fn()
        e1.record()
    torch.cuda.synchronize()
    return sum(float(e0.elapsed_time(e1)) for e0, e1 in events) / iters


def _run_accuracy_matrix(*, cpu_mode: bool) -> tuple[list[dict[str, Any]], int]:
    import torch
    import torch.nn.functional as F
    from int4_g128_flashdecode_v2.reference import (
        fp32_attention_ref,
        pack_kv_int4_g128_i32,
        run_v2_ref,
        unpack_kv_int4_g128_i32_fp32,
    )

    device = torch.device("cpu" if cpu_mode else "cuda")
    torch.manual_seed(DEFAULT_SEED)
    tests: list[dict[str, Any]] = []
    n_pass = 0
    for cname, batch, h_q, h_kv, seq_len, head_dim, sp, q_mult in ACCURACY_CASES:
        q = (torch.randn((batch, h_q, 1, head_dim), device=device, dtype=torch.float32) * q_mult).half()
        k = torch.randn((batch, h_kv, seq_len, head_dim), device=device, dtype=torch.float32)
        v = torch.randn((batch, h_kv, seq_len, head_dim), device=device, dtype=torch.float32)
        k[:, :, :, 0] *= 4.0
        v[:, :, :, 7] *= 3.0
        kp, ks, km = pack_kv_int4_g128_i32(k, DEFAULT_GROUP_SIZE)
        vp, vs, vm = pack_kv_int4_g128_i32(v, DEFAULT_GROUP_SIZE)
        if cpu_mode:
            out = run_v2_ref(q, kp, ks, km, vp, vs, vm, num_splits=sp, block_n=64)
        else:
            out = run_v2(q, kp, ks, km, vp, vs, vm, sp)
            torch.cuda.synchronize()
        has_bad = bool(torch.isnan(out).any().item() or torch.isinf(out).any().item())
        ref_deq = fp32_attention_ref(
            q,
            unpack_kv_int4_g128_i32_fp32(kp, ks, km),
            unpack_kv_int4_g128_i32_fp32(vp, vs, vm),
        )
        ref_orig = fp32_attention_ref(q, k, v)
        diff = (out.float() - ref_deq).abs()
        max_abs = float(diff.max().item())
        max_rel = float((diff / ref_deq.abs().clamp(min=1e-2)).max().item())
        cos_deq = float(F.cosine_similarity(out.float().reshape(1, -1), ref_deq.reshape(1, -1)).item())
        cos_orig = float(F.cosine_similarity(out.float().reshape(1, -1), ref_orig.reshape(1, -1)).item())
        ok = (not has_bad) and (cos_deq >= 0.99999) and (max_abs <= 1e-2)
        n_pass += int(ok)
        row: dict[str, Any] = {
            "case": cname,
            "B": batch,
            "H_q": h_q,
            "H_kv": h_kv,
            "S": seq_len,
            "num_splits": sp,
            "q_mult": q_mult,
            "pass": ok,
            "has_nan_or_inf": has_bad,
            "max_abs_err_vs_fp32_deq": round(max_abs, 6),
            "max_rel_err_vs_fp32_deq": round(max_rel, 6),
            "cosine_vs_fp32_deq": round(cos_deq, 7),
            "cosine_vs_fp32_orig": round(cos_orig, 6),
        }
        tests.append(row)
        print(
            f"TEST {cname:26s}: pass={ok} "
            f"max_abs={row['max_abs_err_vs_fp32_deq']:.6f} "
            f"cos_deq={row['cosine_vs_fp32_deq']:.7f}",
            flush=True,
        )
    return tests, n_pass


def _write_json(path: str, payload: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify and benchmark GQA-fused int32 Split-K INT4-G128 FlashDecode v2."
    )
    parser.add_argument("--cu-per-hour", type=float, default=2.73)
    parser.add_argument("--out-json", default="w11_gqa_fused_flashdecode_v2_results.json")
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="Run the 12-case accuracy matrix on CPU via run_v2_ref (no CUDA/Triton needed).",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.cu_per_hour) or args.cu_per_hour <= 0.0:
        parser.error(f"--cu-per-hour must be a finite positive number, got {args.cu_per_hour}")

    if not TORCH_AVAILABLE:
        print("REFUSED_NO_TORCH", flush=True)
        return 3

    import torch
    import torch.nn.functional as F
    from int4_g128_flashdecode_v2.reference import (
        guess_roofline_gbs,
        pack_kv_int4_g128_i32,
        pack_kv_int4_g128_v1,
    )

    if args.cpu_check:
        tests, n_pass = _run_accuracy_matrix(cpu_mode=True)
        payload: dict[str, Any] = {
            "suite": "w11_gqa_fused_int4_flashdecode_v2",
            "mode": "cpu_ref_check",
            "data_classification": "PUBLIC_SYNTHETIC_ONLY",
            "torch_version": torch.__version__,
            "triton_available": TRITON_AVAILABLE,
            "test_summary": {"total": len(tests), "passed": n_pass, "all_passed": n_pass == len(tests)},
            "tests_12_cases": tests,
        }
        _write_json(args.out_json, payload)
        return 0 if n_pass == len(tests) else 1

    if not torch.cuda.is_available():
        print("REFUSED_NO_ACCELERATOR", flush=True)
        return 3
    if not TRITON_AVAILABLE:
        print("REFUSED_NO_TRITON", flush=True)
        return 3

    import triton

    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm,compute_cap",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    dev_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print("GPU_DETECTED:", smi, flush=True)
    if "T4" in smi.upper() or "T4" in dev_name.upper():
        print("REFUSED_UNSUPPORTED_SM75_T4", flush=True)
        return 2
    if props.major < 8:
        print(f"REFUSED_UNSUPPORTED_ARCH_SM{props.major}{props.minor}", flush=True)
        return 2

    roofline = guess_roofline_gbs(smi)
    device = torch.device("cuda")
    tests, n_pass = _run_accuracy_matrix(cpu_mode=False)

    # Cold-L2 flush buffer (256 MiB > L2 cache) executed strictly outside CUDA event pairs.
    flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)
    h_q, h_kv, head_dim = 32, 4, HEAD_DIM
    gqa = h_q // h_kv
    benches: list[dict[str, Any]] = []

    for batch, seq_len in BENCH_SHAPES:
        q = torch.randn((batch, h_q, 1, head_dim), device=device, dtype=torch.float16)
        k_fp16 = torch.randn((batch, h_kv, seq_len, head_dim), device=device, dtype=torch.float16)
        v_fp16 = torch.randn((batch, h_kv, seq_len, head_dim), device=device, dtype=torch.float16)
        kp2, ks2, km2 = pack_kv_int4_g128_i32(k_fp16, DEFAULT_GROUP_SIZE)
        vp2, vs2, vm2 = pack_kv_int4_g128_i32(v_fp16, DEFAULT_GROUP_SIZE)
        kp1, ks1, km1 = pack_kv_int4_g128_v1(k_fp16, DEFAULT_GROUP_SIZE)
        vp1, vs1, vm1 = pack_kv_int4_g128_v1(v_fp16, DEFAULT_GROUP_SIZE)

        kv_int4_bytes = kp2.numel() * 4 + vp2.numel() * 4 + (ks2.numel() + km2.numel() + vs2.numel() + vm2.numel()) * 2
        total_int4_bytes = kv_int4_bytes + (q.numel() + batch * h_q * head_dim) * 2
        kv_fp16_bytes = (k_fp16.numel() + v_fp16.numel()) * 2
        total_fp16_bytes = kv_fp16_bytes + (q.numel() + batch * h_q * head_dim) * 2
        comp_ratio = round(kv_fp16_bytes / kv_int4_bytes, 3)

        def _eager(
            q_t: Any = q,
            k_t: Any = k_fp16,
            v_t: Any = v_fp16,
            g: int = gqa,
            d: int = head_dim,
        ) -> Any:
            kr = k_t.repeat_interleave(g, dim=1)
            vr = v_t.repeat_interleave(g, dim=1)
            scores = torch.matmul(q_t, kr.transpose(-1, -2)) * (1.0 / math.sqrt(d))
            return torch.matmul(torch.softmax(scores.float(), dim=-1).half(), vr)

        def _sdpa(q_t: Any = q, k_t: Any = k_fp16, v_t: Any = v_fp16) -> Any:
            return F.scaled_dot_product_attention(q_t, k_t, v_t, enable_gqa=True)

        eager_warm = _bench_warm_ms(_eager, warmup=4, iters=15)
        sdpa_warm = _bench_warm_ms(_sdpa, warmup=8, iters=30)
        sdpa_cold = _bench_cold_l2_ms(_sdpa, flush_buf, warmup=5, iters=20)

        best_v2_sp = 4
        best_v2_warm = float("inf")
        v2_sweep: dict[str, float] = {}
        for sp in (4, 8, 16, 32, 64):
            buf = (
                torch.empty((batch * h_q, sp, head_dim), dtype=torch.float32, device=device),
                torch.empty((batch * h_q, sp), dtype=torch.float32, device=device),
                torch.empty((batch * h_q, sp), dtype=torch.float32, device=device),
                torch.empty((batch, h_q, 1, head_dim), dtype=torch.float16, device=device),
            )
            ms = _bench_warm_ms(
                functools.partial(run_v2, q, kp2, ks2, km2, vp2, vs2, vm2, sp, buf=buf),
                warmup=6,
                iters=25,
            )
            v2_sweep[str(sp)] = round(ms, 4)
            if ms < best_v2_warm:
                best_v2_warm = ms
                best_v2_sp = sp

        buf_v2 = (
            torch.empty((batch * h_q, best_v2_sp, head_dim), dtype=torch.float32, device=device),
            torch.empty((batch * h_q, best_v2_sp), dtype=torch.float32, device=device),
            torch.empty((batch * h_q, best_v2_sp), dtype=torch.float32, device=device),
            torch.empty((batch, h_q, 1, head_dim), dtype=torch.float16, device=device),
        )
        v2_cold = _bench_cold_l2_ms(
            functools.partial(run_v2, q, kp2, ks2, km2, vp2, vs2, vm2, best_v2_sp, buf=buf_v2),
            flush_buf,
            warmup=5,
            iters=20,
        )

        best_v1_sp = 4
        best_v1_warm = float("inf")
        for sp in (4, 16, 32):
            buf1 = (
                torch.empty((batch * h_q, sp, head_dim), dtype=torch.float32, device=device),
                torch.empty((batch * h_q, sp), dtype=torch.float32, device=device),
                torch.empty((batch * h_q, sp), dtype=torch.float32, device=device),
                torch.empty((batch, h_q, 1, head_dim), dtype=torch.float16, device=device),
            )
            ms1 = _bench_warm_ms(
                functools.partial(run_v1, q, kp1, ks1, km1, vp1, vs1, vm1, sp, buf=buf1),
                warmup=4,
                iters=15,
            )
            if ms1 < best_v1_warm:
                best_v1_warm = ms1
                best_v1_sp = sp

        buf1_best = (
            torch.empty((batch * h_q, best_v1_sp, head_dim), dtype=torch.float32, device=device),
            torch.empty((batch * h_q, best_v1_sp), dtype=torch.float32, device=device),
            torch.empty((batch * h_q, best_v1_sp), dtype=torch.float32, device=device),
            torch.empty((batch, h_q, 1, head_dim), dtype=torch.float16, device=device),
        )
        v1_cold = _bench_cold_l2_ms(
            functools.partial(run_v1, q, kp1, ks1, km1, vp1, vs1, vm1, best_v1_sp, buf=buf1_best),
            flush_buf,
            warmup=4,
            iters=15,
        )

        v2_cold_gbs = (total_int4_bytes / 1e9) / (v2_cold / 1e3)
        v2_warm_gbs = (total_int4_bytes / 1e9) / (best_v2_warm / 1e3)
        sdpa_cold_gbs = (total_fp16_bytes / 1e9) / (sdpa_cold / 1e3)
        eq_fp16_cold = (kv_fp16_bytes / 1e9) / (v2_cold / 1e3)
        row: dict[str, Any] = {
            "B": batch,
            "S": seq_len,
            "H_q": h_q,
            "H_kv": h_kv,
            "D": head_dim,
            "kv_comp_vs_fp16": comp_ratio,
            "fp16_eager_warm_ms": round(eager_warm, 4),
            "fp16_sdpa_warm_ms": round(sdpa_warm, 4),
            "fp16_sdpa_cold_ms": round(sdpa_cold, 4),
            "fp16_sdpa_cold_gbs": round(sdpa_cold_gbs, 2),
            "v1_best_sp": best_v1_sp,
            "v1_warm_ms": round(best_v1_warm, 4),
            "v1_cold_ms": round(v1_cold, 4),
            "v2_best_sp": best_v2_sp,
            "v2_warm_ms": round(best_v2_warm, 4),
            "v2_cold_ms": round(v2_cold, 4),
            "v2_sweep_warm_ms": v2_sweep,
            "v2_speedup_vs_v1_warm": round(best_v1_warm / best_v2_warm, 3),
            "v2_speedup_vs_v1_cold": round(v1_cold / v2_cold, 3),
            "v2_speedup_vs_eager_warm": round(eager_warm / best_v2_warm, 3),
            "v2_speedup_vs_sdpa_warm": round(sdpa_warm / best_v2_warm, 3),
            "v2_speedup_vs_sdpa_cold": round(sdpa_cold / v2_cold, 3),
            "v2_cold_hbm_gbs": round(v2_cold_gbs, 2),
            "v2_warm_hbm_gbs": round(v2_warm_gbs, 2),
            "v2_cold_pct_roofline": (
                round((v2_cold_gbs / roofline) * 100.0, 2) if roofline is not None else None
            ),
            "v2_cold_fp16_eq_gbs": round(eq_fp16_cold, 2),
            "v2_cold_kernels_per_cu": round((1e3 / v2_cold) * 3600.0 / args.cu_per_hour, 1),
        }
        benches.append(row)
        pct_roof = (
            f"{row['v2_cold_pct_roofline']}% roof"
            if row["v2_cold_pct_roofline"] is not None
            else "roof=unknown"
        )
        print(
            f"BENCH B={batch:2d} S={seq_len:5d}: "
            f"sdpa(w/c)={row['fp16_sdpa_warm_ms']}/{row['fp16_sdpa_cold_ms']} "
            f"v1(w/c)={row['v1_warm_ms']}/{row['v1_cold_ms']} "
            f"v2(sp={best_v2_sp},w/c)={row['v2_warm_ms']}/{row['v2_cold_ms']} "
            f"vs_v1={row['v2_speedup_vs_v1_cold']}x "
            f"vs_sdpa_cold={row['v2_speedup_vs_sdpa_cold']}x "
            f"coldBW={row['v2_cold_hbm_gbs']}GB/s ({pct_roof}) "
            f"eqFP16={row['v2_cold_fp16_eq_gbs']}GB/s",
            flush=True,
        )

    out: dict[str, Any] = {
        "suite": "w11_gqa_fused_int4_flashdecode_v2",
        "data_classification": "PUBLIC_SYNTHETIC_ONLY",
        "gpu_smi": smi,
        "torch_device_name": dev_name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "vram_gib": round(props.total_memory / (1024**3), 2),
        "roofline_peak_gbs": roofline,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
        "cu_per_hour": args.cu_per_hour,
        "test_summary": {"total": len(tests), "passed": n_pass, "all_passed": n_pass == len(tests)},
        "tests_12_cases": tests,
        "benchmarks": benches,
    }
    _write_json(args.out_json, out)
    print("BENCHMARK_JSON:" + json.dumps(out, allow_nan=False), flush=True)
    return 0 if n_pass == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
