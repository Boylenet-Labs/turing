# fix(sm75): stream propagation, exact SMEM sizing, cached attrs, input guards, and exp2f softmax

## Summary

Addresses six correctness and performance issues in the `sm_75` FP16 FlashAttention-2 extension on branch `fix/sm75-stream-smem-guards-perf` (base `9ef98fc`, commit `34a5ca6`):

1. **Current CUDA stream propagation (enables CUDA Graphs & multi-stream)**
   - Adds `cudaStream_t stream` to `Flash_fwd_params` (`csrc/flash_attn/src/flash.h`).
   - Enters `c10::cuda::CUDAGuard(q.device())` and sets `params.stream = at::cuda::getCurrentCUDAStream().stream()` across `mha_fwd`, `mha_bwd`, `mha_varlen_fwd`, and `mha_varlen_bwd` (`csrc/flash_attn/flash_api.cpp`).
   - Passes `params.stream` to all forward and backward kernel launches (`flash_fwd_launch_template.h`, `flash_bwd_launch_template.h`), including `flash_bwd_dot_do_o_kernel`.

2. **Exact dynamic SMEM sizing (fixes `fwd hdim=64` occupancy wall)**
   - Replaces hardcoded `maxbytes = 65536` with compile-time exact sizes:
     - Forward: `(kBlockM + kBlockN) * kHeadDim * sizeof(Element)` → **32,768 B** (`hdim=64`), **36,864 B** (`hdim=96`), **49,152 B** (`hdim=128`). Unlocks 2 CTAs/SM potential for `hdim=64` on 64 KiB `sm_75` SMEM when registers allow.
     - Backward: `2 * kSmemQ + kSmemKV + max(kSmemKV, 2 * kBlockM * kBlockN * sizeof(half_t))` → **40,960 B** (`hdim=64`), **53,248 B** (`hdim=96`), **65,536 B** (`hdim=128`).

3. **One-time per-specialization per-device `cudaFuncSetAttribute` cache**
   - Adds `maybe_set_max_dynamic_smem<Kernel_traits, Is_causal, Is_even_MN, KernelKind>` in `csrc/flash_attn/src/flash.h` using lock-free atomic acquire/release fast path and mutex-guarded initialization, keyed by specialization, `KernelKind` (`0=fwd`, `1=dq`, `2=dk_dv` to avoid pointer-type aliasing), and device index. Checks CUDA return codes via `TORCH_CHECK`.

4. **Avoid unnecessary `torch::zeros` on fully overwritten buffers**
   - `mha_fwd`: uses `torch::empty` for `o` and `l` unless `(seqlen_k == 0) || (is_causal && seqlen_q > seqlen_k)` (where `n_block_max == 0` early-returns and leaves rows unwritten).
   - `mha_bwd`: uses `torch::empty` for `do_o`, `dk`, `dv`, `dk_expanded`, `dv_expanded` (when `seqlen_q > 0 && seqlen_k > 0`), and for `dq` unless `(seqlen_k == 0) || (is_causal && seqlen_q > seqlen_k)`.
   - `mha_varlen_fwd` / `mha_varlen_bwd`: keeps zero-init for `out`, `l`, `dq`, and `do_o` (per-batch `actual_seqlen_k == 0` or causal `actual_seqlen_q > actual_seqlen_k` can early-return on device, and `l`/`do_o` have unwritten padding tails); uses `torch::empty` for `dk`, `dv`, `dk_expanded`, `dv_expanded` when `max_seqlen_q > 0`.
   - Adds early returns when batch size or sequence dimensions are zero to avoid zero-sized CUDA grid launches.

5. **Input validation guards & latent varlen backward fix**
   - `static_switch.h`: adds `else { TORCH_CHECK(false, "Unsupported head_dim: ..."); }` to `HEADDIM_SWITCH` (previously silently returned zero-filled outputs for unsupported head dims such as `256`).
   - `flash_api.cpp`: validates `is_cuda()`, `dtype == torch::kFloat16` (`float32` for `l`), `is_contiguous()` (catching transposed BHSD layouts where `stride(-1) == 1` silently read garbage), matching CUDA devices, rank checks before indexing `sizes()`, positive `num_heads`/`num_heads_k`, non-negative `max_seqlen_q`/`max_seqlen_k`, `l` shape in `mha_bwd`, and supported `head_dim ∈ {64, 96, 128}`.
   - `flash_bwd_launch_template.h`: adds `&& params.cu_seqlens_k == nullptr` to the `is_even_MN` check (matching `flash_fwd_launch_template.h`).

6. **Forward online softmax & epilogue micro-optimizations**
   - Pre-multiplies `softmax_scale_log2 = params.softmax_scale * 1.4426950408889634f` on the host (`flash_fwd_launch_template.h`) and replaces `expf` with `exp2f` in both masking and main loops (`flash_fwd_kernel.h`).
   - Hoists per-row rescale factor `row_scale[i] = exp2f(rM_old[i] - m)` outside the inner `tOrO_float` element loop.
   - Replaces per-element `/ rL[i]` with `* (1.0f / rL[i])` in the epilogue and converts base-2 running max back to natural-log LSE (`rM[i] * 0.6931471805599453f + logf(rL[i])`) for full backward compatibility.

## Tests Added

- `tests/test_sm75_fixes.py` (leaves `test_flash_attn.py` untouched):
  - FP32 reference accuracy for `head_dim ∈ {64, 96, 128}`, causal & non-causal, fwd & bwd, aligned/unaligned/`seqlen_q > seqlen_k` (with allocator poisoning to catch missing zero-init), GQA, and varlen.
  - Explicit `lse` verification (natural-log values and zeros on fully masked causal rows).
  - `RuntimeError` guards for `head_dim=256` (`fwd`/`bwd`/`varlen_fwd`/`varlen_bwd`), `float32`/`bfloat16`, CPU tensors, transposed non-contiguous BHSD inputs, and `float16` `lse`.
  - Non-default `torch.cuda.Stream` execution and `torch.cuda.CUDAGraph` capture/replay (fwd + bwd) with in-place input mutation across replays.

## Changes

| File | Delta |
|---|---|
| `csrc/flash_attn/flash_api.cpp` | +171 / -85 |
| `csrc/flash_attn/src/flash.h` | +33 / -0 |
| `csrc/flash_attn/src/flash_bwd_launch_template.h` | +15 / -7 |
| `csrc/flash_attn/src/flash_fwd_kernel.h` | +51 / -50 |
| `csrc/flash_attn/src/flash_fwd_launch_template.h` | +25 / -21 |
| `csrc/flash_attn/src/static_switch.h` | +7 / -0 |
| `tests/test_sm75_fixes.py` | +334 / -0 (new) |

## Verification Status

- **Verified locally (CPU-only environment):**
  - `python3 -m py_compile tests/test_sm75_fixes.py flash_attention_interface.py` — passed.
  - `ruff check tests/test_sm75_fixes.py` — passed (`All checks passed!`).
  - `g++ -std=c++17 -Wall -Wextra -fsyntax-only` against minimal CUDA/PyTorch stubs on `flash_api.cpp`, `flash.h`, `static_switch.h`, and all 12 `fwd`/`bwd` launch-template instantiations (verifying 4-argument `<<<grid, block, smem, stream>>>` launches) — passed with zero warnings.
  - Exact float32 constant equivalence verified for `kLog2e` and `kLn2`, exact SMEM byte math verified for `hdim ∈ {64, 96, 128}`, balanced delimiters and macro line continuations verified across all 6 C++/CUDA files.
- **Pending live GPU validation (not yet run):**
  - `nvcc` build with `csrc/cutlass` on `sm_75` (Tesla T4 and RTX 2080 Ti), including register count (`ptxas -v`) check for `fwd hdim=64` 2 CTAs/SM occupancy.
  - `pytest tests/test_sm75_fixes.py` and existing `test_flash_attn.py` regression suite.
  - Before/after throughput & latency benchmarks (especially `fwd hdim=64` and `hdim=128` across sequence lengths).

## Notes / Out of Scope

- `flash_attention_interface.py` was left untouched; `maybe_contiguous` still only checks `stride(-1) != 1`, so transposed BHSD tensors now fail loudly with a `RuntimeError` from the C++ `is_contiguous()` guard instead of silently reading corrupted data.
- `flash_fwd_kernel.h` masking loop still uses `gmem_tiled_copy_QK` for `V` (benign while QK and V layouts match).
- Serving features (`kv_cache`, paged `block_table`, split-KV decode, sliding window, softcap, `head_dim=256`) are intentionally out of scope for this PR.
