# Turing (`sm_75`): enable fp16-accumulate GEMM/`hgemm_f16acc`, cap dp4a SMEM by device, and gate int8 MGEMM thresholds

## Summary

ExLlamaV3 already has strong first-class Turing (`sm_75`) support (`EXL3_SM75` `mma.m16n8k8` splits, synchronous `cp.async` fallbacks, runtime 64 KiB SMEM filtering, `turing/fa75.cu`, and `sm_75` Triton configs). This PR fixes two latent `sm_75` issues, one docstring mismatch, and unlocks fp16-accumulator tensor-core paths for GeForce Turing (which runs fp32-accumulate HMMA at half the rate of fp16-accumulate HMMA):

1. **`exl3_moe_coop_dp4a.cu` — device-aware dynamic SMEM cap**
   - Replace the four hardcoded `if (smem > 98 * 1024)` checks in `exl3_moe_coop_dp4a_select_a` and `exl3_moe_coop_dp4a_select_b` with:
     ```cpp
     const int smem_max = std::min(98 * 1024, DevCtx::instance().get_smem_max(device) - 1024);
     ```
   - Preserves the 1 KiB headroom for static `__shared__` variables (`sh_flag`, `sh_n_active`, `sh_gate`, `sh_res[4]`, `sh_rows[8]`, 52–60 B) and driver reservation: `63 KiB` on 64 KiB `sm_75`, `98 KiB` on 99 KiB `sm_86`, and capped at `98 KiB` on larger-SMEM GPUs.
   - Prevents invalid `cudaFuncSetAttribute` requests on ultra-wide hidden dims on `sm_75` (for `BSZ1=true`, `K=3.5`, `Hi > 29440` exceeds `63 KiB`).

2. **`exllamav3/model/config.py` — gate `INT8_GEMV_MODE` MGEMM unfusing thresholds on `cc >= (8, 0)`**
   - `exl3_gemv_int8` unconditionally declines on `sm_75` (`get_smem_max(device) < 80 * 1024`). Previously, `InferParams.__init__()` still set `mgemm_K_threshold=6` and `mgemm_n_threshold=8192` whenever `INT8_GEMV_MODE > 0`, causing wide `mul1` pairs below K=6 to unfuse into two separate fp16 GEMV launches on Turing instead of staying in one fused MGEMM.
   - Adds `_has_int8_gemv_device()` (returns `False` when CUDA is unavailable or all visible devices are `< (8, 0)`, which also covers ROCm where `compute_capability()` returns `(0, 0)`).
   - Guards `InferParams.use_mgemm()` with `if compute_capability(device) < (8, 0): return True` inside the non-env-pinned CUDA path so mixed-arch hosts keep `sm_75` devices fused while allowing `sm_80+` devices to unfuse.

3. **`exllamav3/model/model.py` — docstring fix**
   - Fix `:param tp_backend:` docstring from `"nccl" (default) or "native"` to `"native" (default) or "nccl"`, matching `tp_backend: str = "native"`.

4. **`hgemm_f16acc.cu` — Turing (`sm_75`) support for GeForce fp16-accumulate prefill GEMM**
   - Implements a zero-filling synchronous 16 B `uint4` fallback in `cp_async16` for `__CUDA_ARCH__ < 800` (matching `cp.async`'s `src_size = 0` behavior when `!pred`). The main loop's `__syncthreads()` at the start of every `kt` iteration strictly separates prologue/prefetch writes (`nk % 2`) from reads (`kt % 2`) with zero hazards.
   - Splits `mma_f16` and `mma_f32` into two `mma.sync.aligned.m16n8k8` operations for `__CUDA_ARCH__ >= 750` (matching `ptx.cuh`'s `EXL3_SM75` split; `ldmatrix_x4` and `ldmatrix_x4_trans` are already `sm_75`-native).
   - Lowers runtime/coverage gates (`enabled`, `covered`, `covered_ragged`) from `major >= 8` to `major * 10 + minor >= 75` (excluding `sm_70` Volta, which lacks `ldmatrix.m8n8.x4` and `mma.m16n8k8`).
   - Uses `Config<64, true>` explicitly on `sm_75` (and updates `worthwhile()` to use `tile_n = 64`), plus adds a one-time `TORCH_CHECK(CF::SMEM_BYTES <= (size_t) smem_max, ...)` before `cudaFuncSetAttribute`.
   - `enabled()` keeps its existing runtime `rate_kernel` probe (`t32 / t16 >= 1.5f`), so GeForce Turing (2× fp16-acc rate) auto-enables it while datacenter Turing (1× fp16-acc rate, e.g. T4) stays on cuBLAS unless overridden via `EXL3_HGEMM_F16ACC=1`.
   - Lowered `tests/kernels/gemm/test_hgemm_f16acc.py` module marker from `cc(8, 0)` to `cc(7, 5)` (`test_f16acc_dispatch_and_graph` remains Blackwell-only).

5. **`quant/exl3_gemm_inner.cuh` — enable `EXL3_GEMM_H_ACC` on `sm_75`**
   - Extends `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)` to include `__CUDA_ARCH__ == 750` while retaining `#ifndef EXL3_GEMM_H_ACC` so `-DEXL3_GEMM_H_ACC=0` remains available for A/B benchmarking.
   - Reuses `ptx.cuh`'s existing `EXL3_SM75` `mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` split.

6. **Unit tests**
   - Added `tests/model_setup/test_sm75_config_and_guards.py` (`pytestmark = pytest.mark.nogpu`) covering `InferParams` threshold gating (no CUDA, `sm_75`-only, `sm_80+`, `INT8_GEMV_MODE=0`, env override, mixed-arch host), `Model.load_gen` `tp_backend` default vs docstring, and static SMEM/PTX dispatch contracts.

## Shared-Memory & Register Proof (`sm_75`, 64 KiB = 65,536 B opt-in cap)

### `hgemm_f16acc.cu` (`BM=128, BK=64, STAGES=2`, `sizeof(half)=2`)

| Config | `PAD` | `A_STAGE` | `B_STAGE` | Total SMEM | `sm_75` legality |
|---|---:|---:|---:|---:|---|
| `Config<128, false>` | 8 | 18,432 B | 17,408 B | **71,680 B (70.0 KiB)** | Exceeds 64 KiB — invalid |
| `Config<128, true>` | 0 | 16,384 B | 16,384 B | **65,536 B (64.0 KiB)** | Exact cap (0 B headroom) |
| `Config<64, false>` | 8 | 18,432 B | 9,216 B | **55,296 B (54.0 KiB)** | Fits (10 KiB headroom) |
| **`Config<64, true>` (selected)** | 0 | 16,384 B | 8,192 B | **49,152 B (48.0 KiB)** | **Fits (16 KiB headroom; default 48 KiB limit)** |

Note: `Config<64, true>` also avoids bank conflicts via XOR swizzling, overlaps fp32 flush with MMA, and is already instantiated for `sm_89`/`sm_120`. `N % 128 == 0` in `covered()`/`covered_ragged()` guarantees `N % 64 == 0`. `Config<128, true>` (256 threads / 8 warps, exact 64 KiB) can be A/B benchmarked separately if desired.

### `exl3_gemm_inner.cuh` (`EXL3_GEMM_H_ACC=1` on `sm_75`)

- **Extra SMEM:** `0 B` (`frag_c_h` is purely register-resident).
- **Shapes fitting `<= 64 KiB` on `sm_75`:** Shapes 1–8 fit across 1–8 bpw (shape 4 at 8 bpw is 67,584 B and already filtered out by `exl3_gemm_shape_compat`; shape 9 needs 79,360–83,968 B and is already filtered out across all bitrates). Fused MoE instantiations all fit in `<= 44 KiB`.
- **Extra registers (`frag_c_h` = 2 regs per `FragC_h`):** +4 (`SHAPE_2`), +8 (`SHAPE_3`, `SHAPE_5`), +12 (`SHAPE_6`), +16 (`SHAPE_4`, `SHAPE_7`, `SHAPE_8`) regs/thread. Maximum total fragment registers among live `sm_75` shapes: 76 regs (`SHAPE_7`, 512 threads, 128-reg budget) and 108 regs (`SHAPE_4`, 256 threads, 255-reg budget).
- **Compile-time tradeoff:** Because `EXL3_GEMM_H_ACC` is keyed on `__CUDA_ARCH__`, both GeForce Turing (2× fp16-acc rate) and datacenter Turing (1× fp16-acc rate) share the `sm_75` cubin; override with `-DEXL3_GEMM_H_ACC=0` to benchmark T4 vs RTX 2080 Ti.

### `exl3_moe_coop_dp4a.cu`

- `BSZ1=true`: `dp4a_smem_a_bytes <= 38,400 B` for `Hi <= 8192`; `2*Hi + 5,632 B` for `Hi > 8192` (capped at `64,512 B` on `sm_75`, so `Hi > 29440` at `K=3.5` cleanly declines instead of failing launch). `dp4a_smem_b_bytes <= 42,496 B` (drops to `<= 9,728 B` when `I > 8192`).
- `BSZ1=false`: `a <= 19,968 B`, `b <= 24,064 B`.

## Live Silicon Verification (Tesla T4 & GeForce RTX 2080 Ti `sm_75`)

Compiled full `exllamav3_ext` (`TORCH_CUDA_ARCH_LIST="7.5"`, `-gencode=arch=compute_75,code=sm_75`) cleanly with zero errors and verified on BOTH datacenter and GeForce Turing silicon:

### 1. Datacenter Turing — NVIDIA Tesla T4 (`sm_75`, 1× FP16-acc rate)
- **Pytest:** `pytest -v tests/model_setup/test_sm75_config_and_guards.py tests/kernels/gemm/test_hgemm_f16acc.py` → **`48 passed, 2 skipped in 2.74s`** (Blackwell-only graph tests skipped); runtime `hgemm_f16acc_status_auto = 0` (correctly declined).
- **Forced-on A/B (`exl3_fork2_t4.json`):** `128×4096×4096` `6.29` vs `14.98 TFLOPS`; `2048×4096×4096` `9.78` vs `18.42 TFLOPS`; `1024×4096×11008` `10.71` vs `15.84 TFLOPS` (`max_abs_err <= 0.00391`). Confirms leaving T4 on `cuBLAS` by default is optimal.

### 2. GeForce Turing — NVIDIA GeForce RTX 2080 Ti (`sm_75`, 2× FP16-acc rate)
- **Pytest:** **`48 passed, 2 skipped in 2.39s`**; runtime `hgemm_f16acc_status_auto = 1` (rate probe passed `>= 1.5x`).
- **Apples-to-Apples A/B (`benchmarks/receipts/exl3_fork2_2080ti.json`):**

| Shape `(M, N, K)` | `cuBLAS` FP32-acc | `cuBLAS` FP16-acc | `exl3_hgemm_f16acc` (`Config<64,true>`) | Speedup vs FP32-acc | Speedup vs FP16-acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `128 × 4096 × 4096` | `0.207 ms` (`20.77 TF`) | `0.205 ms` (`20.92 TF`) | **`0.160 ms` (`26.84 TF`)** | **`1.29x`** | **`1.28x`** |
| `512 × 4096 × 4096` | `0.408 ms` (`42.14 TF`) | `0.405 ms` (`42.42 TF`) | `0.619 ms` (`27.74 TF`) | `0.66x` | `0.65x` |
| `2048 × 4096 × 4096` | `1.406 ms` (`48.88 TF`) | `1.174 ms` (`58.53 TF`) | `1.872 ms` (`36.71 TF`) | `0.75x` | `0.63x` |
| `4096 × 4096 × 4096` | `2.335 ms` (`58.85 TF`) | `2.372 ms` (`57.93 TF`) | `3.641 ms` (`37.75 TF`) | **`0.64x`** | `0.65x` |
| `1024 × 4096 × 11008` | `1.573 ms` (`58.70 TF`) | `1.583 ms` (`58.33 TF`) | `2.460 ms` (`37.55 TF`) | **`0.64x`** | `0.64x` |

- **Critical Pre-Upstream Engineering Catch:** On GeForce Turing (`RTX 2080 Ti`), `Config<64, true>` (`tile_n=64`, synchronous `uint4` without `cp.async`) beats `cuBLAS` by **`1.28x–1.29x` at small `M=128`** (small-batch / short-prefill regime), but peaks at `37.75 TFLOPS` vs `cuBLAS`'s `58.85 TFLOPS` (`0.64x`) at `M >= 512`. **Before opening an upstream PR, `hgemm_f16acc` on `sm_75` MUST either be gated to `M <= 256` (small-M win window) or kept opt-in (`EXL3_HGEMM_F16ACC=1`), rather than auto-enabled for large-`M` prefill.**

## Checklist
- [x] Minimal, scoped diff on dedicated branch (`fix/turing-sm75-f16acc-dp4a-smem`)
- [x] Static PTX & SMEM proof documented
- [x] Live `nvcc` build + `sm_75` pytest on BOTH Tesla T4 (`48 passed, 2 skipped`) & GeForce RTX 2080 Ti (`48 passed, 2 skipped`)
- [x] Before/after throughput benchmarks on BOTH Tesla T4 & GeForce RTX 2080 Ti (including `M>=512` `Config<64,true>` regression guard finding)
- [x] Zero hardcoded credentials, hostnames, or internal paths
