# Turing (`sm_75`): opt-in `hgemm_f16acc`, device-aware `dp4a` SMEM cap, and `INT8_GEMV_MODE` `cc >= 8.0` guard

> **Upstream Readiness Triage:** **`SPLIT_PR`** — Recommended upstream sequence against **`dev`** (not `master`): split the low-risk `exl3_moe_coop_dp4a.cu` SMEM cap + `exllamav3/model/config.py` `cc >= (8, 0)` guard into their own clean PR; keep `EXL3_GEMM_H_ACC` and `hgemm_f16acc` gated opt-in (`EXL3_HGEMM_F16ACC=1`) or in a separate follow-up PR.

## Summary

Fork branch `fix/turing-sm75-f16acc-dp4a-smem` (commit **`9dfc771`**, clean 3-way merge onto `upstream/dev`; unrelated `tp_backend` docstring edit in `exllamav3/model/model.py` reverted).

1. **`exl3_moe_coop_dp4a.cu` — device-aware dynamic SMEM cap**
   - Replaces four hardcoded `if (smem > 98 * 1024)` checks with:
     ```cpp
     const int smem_max = std::min(98 * 1024, DevCtx::instance().get_smem_max(device) - 1024);
     ```
   - Preserves 1 KiB headroom (`63 KiB` on 64 KiB `sm_75`, `98 KiB` on 99 KiB `sm_86`, capped at `98 KiB` on larger-SMEM GPUs), preventing invalid `cudaFuncSetAttribute` requests on ultra-wide hidden dims (`Hi > 29440` at `K=3.5`, `BSZ1=true`).

2. **`exllamav3/model/config.py` — gate `INT8_GEMV_MODE` MGEMM unfusing thresholds on `cc >= (8, 0)`**
   - `exl3_gemv_int8` unconditionally declines on `sm_75` (`get_smem_max(device) < 80 * 1024`). Adds `_has_int8_gemv_device()` (handles no-CUDA and ROCm `(0, 0)`) and guards `InferParams.use_mgemm()` with `if compute_capability(device) < (8, 0): return True` so mixed-arch hosts keep Turing fused.

3. **`hgemm_f16acc.cu` — opt-in Turing (`sm_75`) support strictly restricted to `M=96–128` single-wave**
   - Implements zero-filling synchronous 16 B `uint4` fallback in `cp_async16` for `__CUDA_ARCH__ < 800`, splits `mma_f16`/`mma_f32` into two `mma.sync.aligned.m16n8k8` ops, and lowers gates to `major * 10 + minor >= 75` (excluding `sm_70` Volta).
   - **Defaults `sm_75` to opt-in (`EXL3_HGEMM_F16ACC=1`)**: both Tesla T4 (`rate_probe = 1.0002`) and GeForce RTX 2080 Ti (`rate_probe = 1.9918`) return `hgemm_f16acc_status() == 0` when unset.
   - **Restricts opt-in `worthwhile()`** to the measured single-wave `Config<64, true>` win window:
     `batch == 1 && M >= 96 && M <= 128 && blocks * 2 >= sms && blocks <= sms`.
   - **Keeps `Config<64, true>` (`49,152 B` = 48 KiB)**: rejects `Config<128, true>` (`65,536 B`, exact cap, 236 regs, 25% occupancy) because it wins **`0/72`** shapes against all 3 cuBLAS modes and regresses `0.58–0.62x` vs `Config<64, true>` at `M=96–128`.

4. **`quant/exl3_gemm_inner.cuh` — `EXL3_GEMM_H_ACC` on `sm_75`**
   - Extends `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)` to include `__CUDA_ARCH__ == 750` (overrideable with `-DEXL3_GEMM_H_ACC=0`). Because `__CUDA_ARCH__` is shared across GeForce (2x FP16-acc rate) and datacenter Turing T4 (1x rate), **separate T4 A/B verification is required before enabling by default on `sm_75`**.

5. **Unit tests**
   - `tests/model_setup/test_sm75_config_and_guards.py` (`nogpu`, 9 tests) and 3 new `test_f16acc_sm75_env_and_dispatch_boundary` subprocess tests in `tests/kernels/gemm/test_hgemm_f16acc.py`.

## Shared-Memory & Occupancy (`ptxas -v`, `sm_75` 64 KiB cap)

| Config | Dynamic SMEM | `regs` (`sm_75` rnd) | Spills | Threads | Active Blk/SM (Limit) | Warps/SM (Occ) | Legal? |
|---|---:|---:|---:|---:|---|---|---|
| **`Config<64, true>` (selected)** | **49,152 B (48 KiB)** | 252 (256, 50% of reg file) | 0 B | 128 (4 warps) | **1 (SMEM-limited)** | 4/32 (12.5%) | Yes (16 KiB headroom) |
| `Config<128, true>` (rejected) | 65,536 B (64 KiB) | 236 (240, 93.75% of reg file) | 0 B | 256 (8 warps) | 1 (SMEM+reg-limited) | 8/32 (25.0%) | Yes (0 B headroom) |
| `Config<128, false>` | 71,680 B (70 KiB) | 230 (232) | 0 B | 256 (8 warps) | 0 | 0% | No (>64 KiB) |

Note: `Config<64, true>` is **SMEM-limited** (`49,152 * 2 = 98,304 B > 65,536 B`), not register-limited (`128 * 256 = 32,768` regs = 50% of the 65,536-reg SM file).

## Measured 72-Shape Crossover (`18 M x 4 (N,K)`, 50 interleaved reps)

- **GeForce RTX 2080 Ti (68 SMs):**
  - `Config<64, true>`: **`7/72` wins** against all 3 cuBLAS modes (**6/7** in `M=96–128, N=4096, K in {4096, 11008, 14336}` at `1.26–1.36x`, plus isolated `(1, 4096, 4096)` at `1.064x` vs `ext.hgemm`).
  - **Methodology disclosure:** The `M=96–128` win coincides with a **cuBLAS `fp16acc` dip** at `N=4096, K=11008` (`33.31 TF` @ `M=64` -> **`23.61 TF` @ `M=96`** -> `30.92 TF` @ `M=128`), not sustained large-M scaling (`0.627–0.722x` vs cuBLAS `fp16acc` at `M>=512`).
  - `Config<128, true>`: **`0/72` wins** against all 3 cuBLAS modes (`45.95 TF` max vs `58.30 TF` cuBLAS; `0.534–0.856x` vs cuBLAS `fp16acc` at `M>=160`; `0.58–0.62x` slower than `Config<64, true>` at `M=96–128`).
- **Tesla T4 (40 SMs, `rate_probe = 1.0002`):**
  - **`71/72` shapes lose** in the checked-in 72-shape grid; the **1** swept win is `(4096, 11008, 4096)` where cuBLAS 12.8 drops to **`5.71 TF`** (recomputed from `64.72 ms` median latency; `cfg64 = 8.17 TF`, `cfg128 = 10.36 TF`). Control `(4096, 4096, 4096)` runs cuBLAS normally at **`13.999` (`fp32acc`) / `14.001` (`fp16acc`) / `15.072` (`ext.hgemm`) TF**.
- **Peak denominator note:** `45.95 TF` is `~33%` of a ~139 TF theoretical FP16-acc ceiling (`~43%` of 107.6 TF nominal base-clock rate).
- **Real `Generator` serving (`Qwen3-1.7B-exl3_4.0bpw`, RTX 2080 Ti):** `c=1` `110.7` (upstream) / `114.6` (fork default) / `134.6 tok/s` (`EXL3_HGEMM_F16ACC=1`); `c=8` `497.7 / 496.1 / 529.1 tok/s`; identical `PPL = 11.162`.

## Regression Test Results (Both `sm_75` GPUs)

- `tests/kernels/gemm/test_hgemm_f16acc.py`: **41 passed, 2 skipped (`cc(12,0)`), 0 failed**
- `tests/model_setup/test_sm75_config_and_guards.py`: **9 passed, 0 failed**
- `tests/model_setup/test_config_parsing.py`: **8 passed, 0 failed**
- `tests/kernels/gemm/test_exl3_gemm.py`: **47 passed, 0 failed**
- `tests/kernels/gemm/test_exl3_gemm_shapes.py` *(pre-existing upstream `sm_75` >64 KiB shape-table gap)*: 56 passed, 8 failed (identical on both GPUs)

## Checklist
- [x] Scoped diff on `fix/turing-sm75-f16acc-dp4a-smem` (`9dfc771`), clean 3-way merge onto `upstream/dev`
- [x] `ptxas -v` + exact SMEM/occupancy & SASS proof
- [x] Live 72-shape crossover sweep & regression pytest on both Tesla T4 and GeForce RTX 2080 Ti
- [x] Default `sm_75` dispatch flipped to opt-in (`EXL3_HGEMM_F16ACC=1`, `96 <= M <= 128`)
- [x] Zero hardcoded credentials, hostnames, or internal filenames/paths
