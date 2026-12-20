# fix(sm75,build): enforce 64 KiB SMEM budget and WSL2 `libcuda.so.1` fallback

> **Upstream Readiness Triage:** **`SPLIT_PR`** — Split the global WSL2 `-l:libcuda.so.1` linker fallback (`humming/utils/cuda.py`, `device.py`, `ops/utils.py`) into its own PR separate from Turing `sm_75` heuristics (`humming/tune/sm75.py`). Reconcile the `README.md:50` commit description and update the `Co-authored-by:` trailer to name the exact model identifier before opening upstream.

## Summary

Fixes two Turing (`sm_75`) / WSL2 issues reproduced on Tesla T4 and RTX 2080 Ti (fork branch `fix/sm75-w4a4-smem-wsl2-lcuda`, commits `209fc58` and `e78ec9e`, base `4d4bbbf`):

1. **SM75 `cuFuncSetAttribute` `CUDA_ERROR_INVALID_VALUE` for `W4A4` (and `W3A4` / `W8A8` MoE):**
   - **Root cause:** Turing (`sm_75`) caps opt-in dynamic shared memory per block (and total shared memory per SM) at **65,536 B (64 KiB)**.
     - In `Sm75Heuristics.get_base_config`, the `group_size > 0` branch doubled `warp_shape_k` when `b_dtype.num_bits <= 5` regardless of `a_dtype.num_bits`, requesting **81,920–92,160 B** for `W4A4` and **67,584–75,776 B** for `W3A4`.
     - In the `group_size == 0` MoE branch, omitting `output_chunk_rows` allocated a **65,536 B** epilogue reduce buffer plus metadata (`66,560–68,608 B` total for `W8A8` MoE).
     - `DeviceHeuristics.get_config` never clamped `num_ctas_per_sm` when resident SMEM exceeded `65,536 B`.
   - **Fix (`humming/tune/sm75.py`):** only double `warp_shape_k` when `a_dtype.num_bits >= 8 and b_dtype.num_bits <= 5`; set `output_chunk_rows = 64` for `group_size == 0` MoE; add `_fit_smem_budget` fallback ladder and clamp `num_ctas_per_sm`.

2. **WSL2 `/usr/bin/ld: cannot find -lcuda` when building native extensions:**
   - **Fix (`humming/utils/cuda.py`, `humming/utils/device.py`, `humming/ops/utils.py`):** add `get_linux_cuda_driver_link_args(compiler)` returning `["-L<dir>", "-l:libcuda.so.1"]` when unversioned `libcuda.so` is absent (records `DT_NEEDED: [libcuda.so.1]`, no `RPATH`/`RUNPATH`).

## README Support Matrix Update (`e78ec9e`)

`README.md` (line 50, **INT4** row) is updated from **`SM80+`** to **`SM75+`** after live `sm_75` verification on both **Tesla T4** and **RTX 2080 Ti**. *(Note: align commit messages of `209fc58` and `e78ec9e` before upstreaming — `209fc58` still says pending while `e78ec9e` flips the row.)*

## Live Turing (`sm_75`) Verification Receipts

- **Tesla T4 (`sm_75`, 40 SMs, CUDA 12.8, `torch 2.11.0+cu128`, `cuBLAS FP16 M=2048 = 19.60 TFLOPS`):**
  - `W4A4_m8n8k32`: **PASS** (`3/3`, `max_rel_error=0.0`), **`54.21 TOPS` peak at `M=512`** (`0.3169 ms`), **`48.16 TOPS` at `M=2048`** (`1.4269 ms`, **`2.46x` INT4 TOPS vs FP16 TFLOPS** — note precision-unit distinction!)
  - `W8A8_m8n8k16`: **PASS** (`3/3`), `40.68 TOPS` at `M=512` / `37.87 TOPS` at `M=2048`
  - `W4A8_m8n8k16`: **PASS** (`3/3`), `46.19 TOPS` at `M=512` / `36.50 TOPS` at `M=2048`
  - `MoE_W4A16_64E_top8`: **PASS** (`3/3`), `14.16 TOPS` at `M=512`
- **RTX 2080 Ti (`sm_75`, 68 SMs, WSL2, `cuBLAS FP16 M=2048 = 62.08 TFLOPS`):**
  - Native WSL2 build (`-L/usr/lib/wsl/lib -l:libcuda.so.1`) verified (`wsl2_native_lcuda_fix: true`)
  - `W4A4_gs0_m8n8k32`: **PASS** (`3/3`), **`155.86 TOPS`** at `M=2048` (`0.4409 ms`, **`2.51x` INT4 TOPS vs FP16 TFLOPS**)
  - `W4A4_gs128_m8n8k32`: **PASS** (`3/3`), **`137.34 TOPS`** at `M=2048` (`0.5004 ms`, **`2.21x` INT4 TOPS vs FP16 TFLOPS**)
  - `W8A8_MoE_64E_top8`: **PASS** (`3/3`), **`66.68 TOPS`** at `M=512` (`1.0306 ms`)
  - Prior baseline ladders: `W4A8_m8n8k16` `126.69 TOPS` (`M=2048`), `W8A8_m8n8k16` `116.65 TOPS` (`M=2048`)
- **Out-of-scope note:** `MXFP4xFP16` hits `NONFINITE_OUTPUT` on both T4 and RTX 2080 Ti (pre-existing issue, unchanged by this PR).

## Tests

- Added `tests/test_sm75_heuristics.py` and extended `tests/test_jit_infrastructure.py` (`test_linux_cuda_driver_link_args_discovery`, `test_build_device_info_extension_uses_cuda_driver_link_args`, `test_linux_versioned_cuda_driver_link_records_soname`).
- Verification counts (from fork PR verification notes; pytest logs not bundled in `benchmarks/receipts/`):
  - CPU-stubbed runs: `tests/test_sm75_heuristics.py` + `tests/test_jit_infrastructure.py` (**`1,572 passed`**) + `tests/test_sm8x_heuristics.py` (**`297 passed`**) = **`1,869 passed`**.
  - Earlier live T4 pytest run recorded **`1,655 / 1,655 passed`**.
  - `ruff check` on all 6 touched Python files (and `README.md`): passed.
  - `mypy --follow-imports=silent`: 0 errors in `humming/tune/sm75.py`, `humming/utils/cuda.py`, `humming/utils/device.py`, and modified lines of `humming/ops/utils.py`.

## Live Verification Checklist

- [x] Tesla T4 (`sm_75`): live `W4A4` (`54.21 TOPS` @ `M=512`, `48.16 TOPS` @ `M=2048`), `W8A8`, `W4A8`, `MoE W4A16` passed.
- [x] RTX 2080 Ti WSL2 (`sm_75`): native `-l:libcuda.so.1` link fix verified; live `W4A4 gs=0`, `W4A4 gs=128`, `W8A8 MoE` passed.
- [x] `README.md:50` `INT4` row updated from `SM80+` to `SM75+` in commit `e78ec9e`.

## Commit & AI Attribution

- Both commits (`209fc58`, `e78ec9e`) carry `Signed-off-by:` (DCO) and `Co-authored-by:` trailers. Before submitting upstream, update the `Co-authored-by:` model label to the exact model name per repository `AGENTS.md`.
