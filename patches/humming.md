# fix(sm75,build): enforce 64 KiB SMEM budget and WSL2 `libcuda.so.1` fallback

## Summary

Fixes two Turing (`sm_75`) / WSL2 issues reproduced on Tesla T4 and RTX 2080 Ti:

1. **SM75 `cuFuncSetAttribute` `CUDA_ERROR_INVALID_VALUE` for `W4A4` (and `W3A4` / `W8A8` MoE):**
   - **Root cause:** Turing (`sm_75`) caps opt-in dynamic shared memory per block (and total shared memory per SM) at **65,536 B (64 KiB)** (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`).
     - In `Sm75Heuristics.get_base_config`, the `group_size > 0` branch doubled `warp_shape_k` when `b_dtype.num_bits <= 5` regardless of `a_dtype.num_bits`. For 4-bit activations (`int4`), `warp_shape_k` doubled from `128` to `256`, selecting `block_shape=(64, 256, 256)` (`num_stages=2`, `output_chunk_rows=0`), requiring **81,920–92,160 B** for `W4A4` (`int4 x int4`) and **67,584–75,776 B** for `W3A4` (`int4 x uint3`). `launcher.cpp:84` then failed in `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, metadata.smem_size)` with `CUDA_ERROR_INVALID_VALUE`.
     - In the `group_size == 0` MoE branch (`gemm_type != GemmType.DENSE`), `output_chunk_rows` was omitted (`0`), so `block_shape=(128, 256, 64)` allocated a **65,536 B** epilogue reduce buffer plus metadata (**66,560–68,608 B** total for `W8A8` MoE).
     - `DeviceHeuristics.get_config` also never clamped `num_ctas_per_sm` when the base config already exceeded `max_smem_size` per SM (e.g. `W4A4 gs=0` chose `num_ctas_per_sm=2` with `43,008 B` per CTA = `86,016 B` resident on a 64 KiB SM; `W3A4 gs=0` and `W3A16 gs>0` also exceeded 64 KiB resident).
   - **Fix (`humming/tune/sm75.py`):**
     - Only double `warp_shape_k` in the `group_size > 0` branch when `a_dtype.num_bits >= 8 and b_dtype.num_bits <= 5` (keeps `W4A4`/`W3A4` at `block_k=128`, `43–65.5 KiB` across `num_stages=2..3`).
     - Set `"output_chunk_rows": 64` in the `group_size == 0` MoE branch (matching the dense branch, reducing `W8A8` MoE to `<= 52,224 B` even at `block_m=128`).
     - Add `Sm75Heuristics._fit_smem_budget` called from `Sm75Heuristics.get_config` to step down `num_stages` -> `output_chunk_rows` -> `block_shape_k` -> `(block_shape_k, warp_shape_k)` -> `block_shape_n` (raising a clear `ValueError` if no legal configuration fits within 64 KiB), clamp `num_ctas_per_sm` to `max(1, max_smem_size // smem_size)`, and recompute `num_sms` for non-Stream-K grids when `block_n` or `num_ctas_per_sm` changes.

2. **WSL2 `/usr/bin/ld: cannot find -lcuda` when building native extensions:**
   - **Root cause:** WSL2 (and driver-only Linux hosts) ships `/usr/lib/wsl/lib/libcuda.so.1` without an unversioned `libcuda.so` symlink in default linker search paths. Both `humming/utils/device.py` (`build_device_info_extension`) and `humming/ops/utils.py` (`init_humming_launcher`) hardcoded `-lcuda`.
   - **Fix (`humming/utils/cuda.py`, `humming/utils/device.py`, `humming/ops/utils.py`):**
     - Add `get_linux_cuda_driver_link_args(compiler)` which keeps `["-lcuda"]` whenever `compiler -print-file-name=libcuda.so` resolves, otherwise searches `/usr/lib/wsl/lib`, the multiarch lib dir (`/usr/lib/x86_64-linux-gnu` or `/usr/lib/aarch64-linux-gnu`), `/usr/lib64`, `/usr/lib`, and `compiler -print-file-name=libcuda.so.1`, returning `["-L<dir>", "-l:libcuda.so.1"]` (or `["-L<dir>", "-lcuda"]` if unversioned exists). Linking `-l:libcuda.so.1` records `DT_NEEDED: [libcuda.so.1]` with no hardcoded `RPATH`/`RUNPATH`.
     - Reuse the helper in `build_device_info_extension` (only when `cuda_library_dir is None`, preserving wheel stub builds in `humming/build.py`) and in `init_humming_launcher` (Linux branch only).

## README Support Matrix Note

`README.md` (line 50, **INT4** row) intentionally remains **`SM80+`** in this PR pending live `sm_75` GPU verification of `W4A4` (`m8n8k32`). Note that `humming/kernel/humming.py` already declares `sm_version >= 75` for `int4` (`m8n8k32`), `int8` (`m8n8k16`), and `float16` (`m16n8k8`). Once live T4 and RTX 2080 Ti runs pass (including the exact `65,536 B` boundary case for `W4A4 gs=128 dense` at `num_stages=3`), `README.md:50` can be updated from `SM80+` to `SM75+`.

## Tests

- Added `tests/test_sm75_heuristics.py` covering `t4-40sm` and `rtx2080ti-68sm` profiles across `float16`/`int8`/`int4` x representative weights, `group_size in (0, 64, 128, 256)`, all `GemmType` values, `has_zero_point` / `is_fp_zero_point`, `use_batch_invariant`, `W4A4` intervals, `W8A8` MoE output chunking, and `_fit_smem_budget` fallback/rejection — asserting per-CTA SMEM `<= 65,536 B`, resident SMEM `smem * num_ctas_per_sm <= 65,536 B`, and valid register budget.
- Extended `tests/test_jit_infrastructure.py` with:
  - `test_linux_cuda_driver_link_args_discovery`
  - `test_build_device_info_extension_uses_cuda_driver_link_args`
  - `test_linux_versioned_cuda_driver_link_records_soname` (verifies `readelf -d` records `Shared library: [libcuda.so.1]` with no `RPATH`/`RUNPATH`)
- Verification results (CPU-only pre-commit verification using stubbed `torch`/`triton`/`cuda.bindings` modules; live GPU verification pending):
  - `tests/test_sm75_heuristics.py` + 7 new tests in `tests/test_jit_infrastructure.py`: **1,572 passed**
  - `tests/test_sm8x_heuristics.py`: **297 passed**
  - `ruff check` on all 6 touched Python files: **All checks passed!**
  - `mypy` on touched modules: 0 errors in `humming/tune/sm75.py`, `humming/utils/cuda.py`, `humming/utils/device.py`, and modified lines of `humming/ops/utils.py`.

## Live Verification Checklist (Pending)

- [ ] Tesla T4 (`sm_75`): run `pytest tests/test_sm75_heuristics.py` + live `W4A4` (`gs=0`, `gs=64`, `gs=128`), `W3A4` (`gs=64`), `W8A8` MoE, confirming `cuFuncSetAttribute(..., 65536)` succeeds (if any driver reserves >0 B shared memory on `sm_75`, lower `Sm75Heuristics.max_smem_size` accordingly).
- [ ] RTX 2080 Ti WSL2 (`sm_75`): confirm `build_device_info_extension` and `init_humming_launcher` link cleanly via `-L/usr/lib/wsl/lib -l:libcuda.so.1`, and run live `W4A4` (`m8n8k32`), `W8A8` (`m8n8k16`), `W4A16` (`m16n8k8`).
- [ ] If `W4A4` passes live on both `sm_75` GPUs, update `README.md:50` `INT4` row from `SM80+` to `SM75+`.
