# Triton `sm_75` `tl.dot` Scalar-FMA PTX Reproducer Receipt

## Summary

On Turing (`sm_75`, NVIDIA GeForce RTX 2080 Ti, 68 SMs, driver `610.88`), Triton `3.6.0` (`torch 2.11.0+cu128`, CUDA `12.8`, Python `3.12.16`) lowers FP16 `tl.dot` operations to **scalar `fma.rn.f32` instructions with zero Tensor Core (`mma.sync` / `wmma.mma`) instructions**, even though `sm_75` supports MMAv2 (`mma.sync.aligned.m16n8k8`).

This is **not** an accidental regression — it is an intentional upstream policy introduced in [`triton-lang/triton` PR #5066](https://github.com/triton-lang/triton/pull/5066) (`merged 2024-11-05`), enforced at `lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp:518-522` (`computeCapability < 80`). A follow-up PR to restore Turing MMAv2 ([`PR #9970`](https://github.com/triton-lang/triton/pull/9970)) was closed unmerged (`2026-04-10`) due to the absence of `sm_75` CI hardware and a dedicated Turing maintainer.

> **Upstream posture:** Do **not** file this as a naive regression bug or duplicate PR #9970. It is suitable only as supporting evidence for an opt-in gate / CI proposal or documentation warning, alongside standalone native `mma.sync.aligned.m16n8k8` kernels.

## Environment

| Field | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2080 Ti (`sm_75`, 68 SMs) |
| Driver | `610.88` |
| Python | `3.12.16` |
| PyTorch | `2.11.0+cu128` |
| CUDA Runtime | `12.8` |
| Triton | `3.6.0` |
| Reproducer | [`triton_sm75_repro.py`](./triton_sm75_repro.py) |
| Raw JSON | [`triton_sm75_receipt.json`](./triton_sm75_receipt.json) |
| Timestamp (UTC) | `2026-12-20T05:53:57Z` |

## Live Kernel & Cross-Target PTX Results (`sm_75` vs `sm_80` Positive Control)

### 1. FP16 Matmul (`2048 x 2048 x 2048`, `BM=64, BN=64, BK=32, num_warps=4, num_stages=2`)

| Path / Target | `mma.sync` | `wmma.mma` | `fma.rn.f32` | PTX Bytes | Median Latency | Effective TFLOPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live `sm_75` (RTX 2080 Ti) | **`0`** | `0` | **`1024`** | `65,824` | **`8.0383 ms`** | **`2.14 TFLOPS`** |
| Cross-target `sm_75` (`ASTSource`) | **`0`** | `0` | **`1024`** | `77,319` | — | — |
| Cross-target `sm_80` (control) | **`16`** | `0` | **`0`** | `29,907` | — | — |
| `torch.matmul` (`cuBLAS` TC, live `sm_75`) | — | — | — | — | **`0.3427 ms`** | **`50.13 TFLOPS`** |

- **`cuBLAS` vs Triton `sm_75` speedup:** **`23.46x`** (`max_abs_err = 0.0078125`).
- Sample emitted `sm_75` PTX header: `.version 8.7`, `.target sm_75`, `.address_size 64`.
- Sample emitted `sm_75` FMA instructions:
  ```ptx
  fma.rn.f32  %r468, %r264, %r340, %r1497;
  fma.rn.f32  %r469, %r264, %r341, %r1498;
  fma.rn.f32  %r470, %r264, %r342, %r1499;
  fma.rn.f32  %r471, %r264, %r343, %r1500;
  ```
- Emitted `mma.sync` / `wmma.mma` lines on `sm_75`: **none** (`0`).

### 2. Attention Tile `head_dim=256` (`BM=64, BN=64, D=256, num_warps=4, num_stages=2`)

| Compile Target | `mma.sync` | `wmma.mma` | `fma.rn.f32` | PTX Bytes |
| --- | ---: | ---: | ---: | ---: |
| `sm_75` | **`0`** | `0` | **`16,416`** | `1,016,046` |
| `sm_80` (control) | **`256`** | `0` | **`32`** (softmax) | `191,540` |

Note: `MLIR_ENABLE_REMARK=1` did not emit MLIR diagnostic remarks to stderr in this Triton `3.6.0` wheel build (only host C `_POSIX_C_SOURCE` warnings were printed); the compiled PTX counts above directly establish the fallback.

## Paired Native `mma.sync.aligned.m16n8k8` (`qsa_sm75_tc`) Attention Receipts

Paired prior Turing `sm_75` measurements (`torch 2.11.0+cu128`, CUDA `12.8`, Triton `3.6.0`, `head_dim=256`) quantifying the real-world attention penalty against a custom native `mma.sync.aligned.m16n8k8` (`fp16_f32acc`) kernel:

| Config (`head_dim=256`) | Tesla T4 `qsa_sm75_tc` | Tesla T4 Triton `3.6.0` | T4 Speedup | RTX 2080 Ti `qsa_sm75_tc` | RTX 2080 Ti Triton `3.6.0` | 2080 Ti Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tq1024_sel16_dense_causal`** | **`0.4266 ms` (`20.16 TF`)** | `22.2346 ms` (`0.3867 TF`) | **`52.12x`** (`2.62x` vs SDPA) | **`0.2806 ms` (`30.65 TF`)** | `10.5101 ms` (`0.8181 TF`) | **`37.46x`** (`1.58x` vs SDPA) |
| `tq1024_sel32_gqa8_causal` | `1.8316 ms` (`17.47 TF`) | `46.4895 ms` (`0.6882 TF`) | **`25.38x`** | `0.6798 ms` (`47.59 TF`) | `21.2686 ms` (`1.5209 TF`) | **`31.29x`** |
| `tq1024_sel32_gqa8_noncausal` | `3.5924 ms` (`9.56 TF`) | `47.3628 ms` (`0.7255 TF`) | **`13.18x`** | `0.7043 ms` (`48.78 TF`) | `21.2695 ms` (`1.6154 TF`) | **`30.20x`** |
| `tq2048_sel32_gqa8_causal` | `7.7455 ms` (`8.30 TF`) | `94.8796 ms` (`0.6773 TF`) | **`12.25x`** | `1.5590 ms` (`41.08 TF`) | `42.2727 ms` (`1.5149 TF`) | **`27.12x`** |
| `tq512_sel16_gqa8_causal` | `0.9292 ms` (`8.71 TF`) | `11.4239 ms` (`0.7081 TF`) | **`12.29x`** | `0.2854 ms` (`28.22 TF`) | `5.8755 ms` (`1.3709 TF`) | **`20.59x`** |

## How to Reproduce

```bash
python3 triton_sm75_repro.py
```

Outputs a single JSON document containing live `sm_75` PTX counts, `sm_80` positive-control PTX counts, median/min/mean/p95 kernel latency vs `torch.matmul`, and `head_dim=256` attention tile PTX counts.
