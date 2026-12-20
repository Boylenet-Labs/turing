#!/usr/bin/env python3
"""Minimal standalone reproducer for Triton sm_75 tl.dot scalar-FMA lowering.

Demonstrates that Triton >= 3.3 (PR #5066, AccelerateMatmul.cpp:518-522)
disables MMAv2 (m16n8k8) on compute capability < 80, emitting 0 Tensor Core
instructions (mma.sync / wmma.mma) and falling back to scalar fma.rn.f32,
while compiling the same kernel for sm_80 emits hardware mma.sync.

Run with MLIR_ENABLE_REMARK=1 to also observe the deprecation remark on stderr.
"""

from __future__ import annotations

import json
import platform
import re
import time

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def fp16_matmul_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + rm[:, None] * stride_am + (k0 + rk)[None, :] * stride_ak)
        b = tl.load(B + (k0 + rk)[:, None] * stride_bk + rn[None, :] * stride_bn)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    tl.store(C + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc.to(tl.float16))


@triton.jit
def attn_d256_tile(Q, K, V, O, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    rm, rn, rd = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, D)
    q = tl.load(Q + rm[:, None] * D + rd[None, :]).to(tl.float16)
    k = tl.load(K + rn[:, None] * D + rd[None, :]).to(tl.float16)
    v = tl.load(V + rn[:, None] * D + rd[None, :]).to(tl.float16)
    qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * 0.0625
    p = tl.exp2((qk - tl.max(qk, 1)[:, None]) * 1.442695)
    p = (p / tl.sum(p, 1)[:, None]).to(tl.float16)
    o = tl.dot(p, v, out_dtype=tl.float32).to(tl.float16)
    tl.store(O + rm[:, None] * D + rd[None, :], o)


def count_ptx_ops(ptx: str) -> dict[str, int]:
    return {
        "mma_sync": len(re.findall(r"\bmma\.sync\b", ptx)),
        "wmma_mma": len(re.findall(r"\bwmma\.mma\b", ptx)),
        "fma_rn_f32": len(re.findall(r"\bfma\.rn\.f32\b", ptx)),
        "fma_rn_f16": len(re.findall(r"\bfma\.rn\.f16\b", ptx)),
        "fma_rn_f16x2": len(re.findall(r"\bfma\.rn\.f16x2\b", ptx)),
        "fma_rn_any": len(re.findall(r"\bfma\.rn\b", ptx)),
        "ptx_bytes": len(ptx),
    }


def bench_cuda(fn, warmup: int = 20, reps: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    n = len(times_ms)
    return {
        "median_ms": times_ms[n // 2],
        "min_ms": times_ms[0],
        "mean_ms": sum(times_ms) / n,
        "p95_ms": times_ms[int(n * 0.95)],
    }


def main() -> None:
    torch.manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    cc = props.major * 10 + props.minor

    M = N = K = 2048
    BM, BN, BK = 64, 64, 32
    a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.25
    b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.25
    c = torch.empty((M, N), device="cuda", dtype=torch.float16)
    grid = (M // BM, N // BN)

    compiled = fp16_matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK,
        num_warps=4, num_stages=2,
    )
    torch.cuda.synchronize()
    ref = torch.matmul(a, b)
    max_abs_err = (c.float() - ref.float()).abs().max().item()

    matmul_ptx = compiled.asm["ptx"]
    matmul_ops_live = count_ptx_ops(matmul_ptx)

    # Positive control: compile identical matmul kernel signature for sm_80
    mm_sig = {
        "A": "*fp16", "B": "*fp16", "C": "*fp16",
        "M": "i32", "N": "i32", "K": "i32",
        "stride_am": "i32", "stride_ak": "i32",
        "stride_bk": "i32", "stride_bn": "i32",
        "stride_cm": "i32", "stride_cn": "i32",
    }
    mm_src = ASTSource(fp16_matmul_kernel, signature=mm_sig, constexprs={"BM": BM, "BN": BN, "BK": BK})
    matmul_ptx_controls = {}
    for target_cc in (75, 80):
        cc_bin = triton.compile(
            mm_src,
            target=GPUTarget("cuda", target_cc, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        matmul_ptx_controls[f"sm_{target_cc}"] = count_ptx_ops(cc_bin.asm["ptx"])

    # d=256 attention tile cross-target PTX check (sm_75 vs sm_80 positive control)
    attn_sig = {"Q": "*fp16", "K": "*fp16", "V": "*fp16", "O": "*fp16"}
    attn_src = ASTSource(attn_d256_tile, signature=attn_sig, constexprs={"BM": 64, "BN": 64, "D": 256})
    attn_ptx_controls = {}
    for target_cc in (75, 80):
        cc_bin = triton.compile(
            attn_src,
            target=GPUTarget("cuda", target_cc, 32),
            options={"num_warps": 4, "num_stages": 2},
        )
        attn_ptx_controls[f"sm_{target_cc}"] = count_ptx_ops(cc_bin.asm["ptx"])

    def run_triton() -> None:
        fp16_matmul_kernel[grid](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BM=BM, BN=BN, BK=BK,
            num_warps=4, num_stages=2,
        )

    def run_cublas() -> None:
        torch.matmul(a, b, out=c)

    t_triton = bench_cuda(run_triton)
    t_cublas = bench_cuda(run_cublas)
    flops = 2.0 * M * N * K
    triton_tflops = flops / (t_triton["median_ms"] * 1e-3) / 1e12
    cublas_tflops = flops / (t_cublas["median_ms"] * 1e-3) / 1e12

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "triton": triton.__version__,
        },
        "matmul_gemm": {
            "shape": [M, N, K],
            "tile": {"BM": BM, "BN": BN, "BK": BK, "num_warps": 4, "num_stages": 2},
            "max_abs_err_vs_cublas": max_abs_err,
            "live_ptx_ops": matmul_ops_live,
            "ptx_cross_target": matmul_ptx_controls,
            "triton_ms": t_triton,
            "cublas_ms": t_cublas,
            "triton_tflops_median": round(triton_tflops, 4),
            "cublas_tflops_median": round(cublas_tflops, 4),
            "cublas_over_triton_speedup": round(t_triton["median_ms"] / t_cublas["median_ms"], 3),
        },
        "attn_d256_ptx_cross_target": attn_ptx_controls,
        "live_ptx_header": "\n".join(matmul_ptx.splitlines()[:20]),
        "live_ptx_sample_fma_lines": [ln.strip() for ln in matmul_ptx.splitlines() if "fma.rn" in ln][:8],
        "live_ptx_sample_mma_lines": [ln.strip() for ln in matmul_ptx.splitlines() if "mma.sync" in ln or "wmma.mma" in ln][:8],
        "target_cc_live": cc,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
