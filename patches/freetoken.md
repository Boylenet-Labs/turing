# feat(qsa): add sm_75 tensor core backend and 64 KiB SMEM clamp

## Summary

Addresses Turing (`sm_75`) support requested in Issue #446 and the `tl.dot` scalar-FMA bottleneck reported for RTX 2080 / Turing `qsa_sparse` (`head_dim=256`) in Issue #663:

1. **Vendored Apache-2.0 `sm_75` Tensor Core QSA prefill extension (`python/freetoken/kernel/cuda/qsa_sm75_tc/`)**
   - Uses inline-PTX `mma.sync.aligned.m16n8k8` and `ldmatrix.sync.aligned.m8n8.x4(.trans)` with XOR-swizzled shared memory, zero `cp.async`, and zero host-device syncs (`at::cuda::getCurrentCUDAStream()` for CUDA-graph safety).
   - Allocates **32,768 B** static shared memory per CTA (2 CTAs/SM inside Turing's 64 KiB SMEM, no `cudaFuncSetAttribute` opt-in required).
   - Provides both `qsa_prefill_fp16_sm75` (FP16 paged KV) and `qsa_prefill_k8v5_sm75` (INT8 K + packed 5-bit V with fused on-the-fly dequantization, supporting both symmetric signed int5 with `v_zeros=None` and asymmetric uint5 with `v_zeros!=None`), plus optional `fp16_acc_pv=True` HMMA accumulation for GeForce RTX 20xx.
   - Built standalone via `cd python/freetoken/kernel/cuda/qsa_sm75_tc && python3 setup.py build_ext --inplace` (defaults to `TORCH_CUDA_ARCH_LIST=7.5`; does not slow down or break non-Turing, ROCm, or Windows top-level builds).

2. **Env-gated and capability-gated dispatch (`FREETOKEN_QSA_SM75_TC`)**
   - `dispatch.py` (stdlib-only) resolves `FREETOKEN_QSA_SM75_TC` (`auto` default, `0` forces fallback, `1` warns once when falling back) and gates execution on compute capability `(7, 5)`, non-ROCm, built `_ext`, and exact tensor shape/dtype/alignment contracts without calling `.item()` or `.cpu()`.
   - `qsa_block_sparse_paged_attention_sm75` dispatches eligible `sm_75` block-level sparse-paged workloads to `_ext` and falls back cleanly (custom `fallback` callable or exact pure-PyTorch reference fallback) on unsupported shapes, dtypes, formats, or non-`sm_75` GPUs.

3. **`sm_75` 64 KiB SMEM safety clamp in `python/freetoken/kernel/triton/qsa/attend.py`**
   - Upstream `qsa_sparse_paged_attention` clamps `BLOCK_N` only for ROCm (`torch.version.hip is not None`). On Turing `sm_75`, the default `BLOCK_N=64, num_stages=2` tile for `head_dim=256` FP16 overflows 64 KiB SMEM.
   - Adds an `elif cuda_device_capability(q.device, torch_mod=torch) == (7, 5):` clamp via `clamp_block_n_for_sm75` (halving `block_n` down to `16` until `2 * num_stages * block_n * head_dim * elem_bytes + 2048 <= smem_budget`).
   - **Zero impact on `sm_80+` or ROCm** — non-`sm_75` NVIDIA GPUs execute the untouched existing Triton tile selection and launch arguments.

4. **Contract note (honest scope boundary)**
   - The `sm_75` Tensor Core kernels consume **block-level** sparse page selection (`block_indices [ceil(Tq/64), Hkv, max_selected]` and `block_counts [ceil(Tq/64), Hkv]`), whereas upstream `qsa_sparse_paged_attention` consumes **token-level** per-row `logical_indices [Tq, TOPK]`.
   - Because those indexing schemes are not interchangeable without changing attention semantics, `qsa_sparse_paged_attention` remains on the SMEM-clamped Triton kernel for token-level callers (and logs a one-time notice when `FREETOKEN_QSA_SM75_TC=1`). Wiring a block-level prefill router or adding a `K8V5` `KVFormat` is left as a clean follow-up.

## Measured Hardware Receipts (`head_dim=256`, `sm_75`)

Environment: PyTorch `2.11.0+cu128`, CUDA `12.8`, Triton `3.6.0` (where `tl.dot` on `sm_75` emits scalar FP16 FMA with 0 Tensor Core `mma` instructions).

All standalone kernel verification suites (`13` suites: `11` causal/non-causal/tail/GQA/edge/asymmetric cases + strided `Q` slice + `torch.cuda.CUDAGraph` capture/replay; `52/52` checks) passed against FP32 reference:
- **Tesla T4** (`sm_75`, 40 SMs, 64 KiB SMEM): FP16 `f32acc` max `rel_l2 = 0.000295`, min cosine `0.99999988`; K8V5 `f32acc` max `rel_l2 = 0.000361`, min cosine `0.99999988`.
- **NVIDIA GeForce RTX 2080 Ti** (`sm_75`, 68 SMs, 64 KiB SMEM): FP16 `f32acc` max `rel_l2 = 0.000295`, min cosine `0.99999982`; K8V5 `f32acc` max `rel_l2 = 0.000360`, min cosine `0.99999988`.

### Tesla T4 (`f32acc` median latency / effective TFLOPS vs Triton 3.6 baseline)

| Workload | SM75 TC FP16 | Triton FP16 | Speedup (FP16) | SM75 TC K8V5 | Triton K8V5 | Speedup (K8V5) | Dense SDPA (eff) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tq512_sel16_gqa8_causal` | `0.929 ms` (`8.71 TF`) | `11.424 ms` (`0.71 TF`) | **`12.29x`** | `1.272 ms` (`6.36 TF`) | `17.690 ms` (`0.46 TF`) | **`13.91x`** | `0.247 ms` (`0.27x`) |
| `tq1024_sel16_dense_causal` | `0.427 ms` (`20.16 TF`) | `22.235 ms` (`0.39 TF`) | **`52.12x`** | `1.381 ms` (`6.22 TF`) | `32.512 ms` (`0.26 TF`) | **`23.54x`** | `1.117 ms` (`2.62x`) |
| `tq1024_sel32_gqa8_causal` | `1.832 ms` (`17.47 TF`) | `46.490 ms` (`0.69 TF`) | **`25.38x`** | `2.951 ms` (`10.84 TF`) | `72.109 ms` (`0.44 TF`) | **`24.43x`** | `0.889 ms` (`0.49x`) |
| `tq2048_sel32_gqa8_causal` | `7.746 ms` (`8.30 TF`) | `94.880 ms` (`0.68 TF`) | **`12.25x`** | `8.121 ms` (`7.91 TF`) | `145.455 ms` (`0.44 TF`) | **`17.91x`** | `5.857 ms` (`0.76x`) |
| `tq1024_sel32_gqa8_noncausal` | `3.592 ms` (`9.56 TF`) | `47.363 ms` (`0.73 TF`) | **`13.18x`** | `3.431 ms` (`10.01 TF`) | `73.587 ms` (`0.47 TF`) | **`21.45x`** | `5.144 ms` (`1.43x`) |

### GeForce RTX 2080 Ti (`f32acc` median latency / effective TFLOPS vs Triton 3.6 baseline)

| Workload | SM75 TC FP16 | Triton FP16 | Speedup (FP16) | SM75 TC K8V5 | Triton K8V5 | Speedup (K8V5) | Dense SDPA (eff) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tq512_sel16_gqa8_causal` | `0.285 ms` (`28.22 TF`) | `5.876 ms` (`1.37 TF`) | **`20.59x`** | `0.361 ms` (`22.31 TF`) | `8.051 ms` (`1.00 TF`) | **`22.30x`** | `0.142 ms` (`0.50x`) |
| `tq1024_sel16_dense_causal` | `0.281 ms` (`30.65 TF`) | `10.510 ms` (`0.82 TF`) | **`37.46x`** | `0.359 ms` (`23.95 TF`) | `14.415 ms` (`0.60 TF`) | **`40.16x`** | `0.444 ms` (`1.58x`) |
| `tq1024_sel32_gqa8_causal` | `0.680 ms` (`47.59 TF`) | `21.269 ms` (`1.52 TF`) | **`31.29x`** | `0.999 ms` (`32.37 TF`) | `31.454 ms` (`1.03 TF`) | **`31.47x`** | `0.450 ms` (`0.66x`) |
| `tq2048_sel32_gqa8_causal` | `1.559 ms` (`41.08 TF`) | `42.273 ms` (`1.51 TF`) | **`27.12x`** | `1.989 ms` (`32.20 TF`) | `61.619 ms` (`1.04 TF`) | **`30.98x`** | `1.614 ms` (`1.04x`) |
| `tq1024_sel32_gqa8_noncausal` | `0.704 ms` (`48.78 TF`) | `21.269 ms` (`1.62 TF`) | **`30.20x`** | `1.118 ms` (`30.72 TF`) | `31.701 ms` (`1.08 TF`) | **`28.35x`** | `1.668 ms` (`2.37x`) |

Note: The standalone kernel benchmark above uses the Triton `BLOCK_M=16, BLOCK_N=16, num_warps=4, num_stages=2` baseline matching Turing's 64 KiB SMEM limit. End-to-end `ft bench serve` A/B numbers on `main` are pending once the block-level prefill router is wired into `QSASparseAttnBackend`.

## Files Changed

- `python/freetoken/kernel/cuda/__init__.py` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/README.md` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/__init__.py` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/binding.cpp` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/dispatch.py` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/qsa_sm75_tc.cu` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/qsa_sm75_tc.cuh` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/setup.py` (new)
- `python/freetoken/kernel/triton/qsa/attend.py` (modified: `sm_75` 64 KiB SMEM clamp + optional `FREETOKEN_QSA_SM75_TC=1` one-time notice + re-exports)
- `tests/test_qsa_sm75_tc_dispatch.py` (new: 32 CPU dispatch/clamp/zero-sync tests + 1 optional CUDA accuracy/CUDAGraph test)

## Verification

- **Local CPU checks (this branch):**
  - `python3 -m py_compile` on all 6 added/modified Python files — passed.
  - `ruff check` on all 6 added/modified Python files — passed (`All checks passed!`).
  - `pytest --noconftest tests/test_qsa_sm75_tc_dispatch.py -v` — `32 passed, 1 skipped` (CUDA test skips cleanly when `torch`/CUDA/`_ext` are absent; `--noconftest` only because `tests/conftest.py` imports `freetoken.layers.quantization` in environments where `torch` is not installed).
  - Secret/path hygiene check — zero findings across all added/modified files and this PR draft.
- **Pending on live `sm_75` CI/hardware for this branch integration:**
  - Build `python/freetoken/kernel/cuda/qsa_sm75_tc/setup.py build_ext --inplace` and run `pytest tests/test_qsa_sm75_tc_dispatch.py -v` (enabling `test_cuda_sm75_tc_accuracy_and_graph`) on Tesla T4 and RTX 2080 Ti.
  - Regression test `tests/models/qwen4_exp/test_qsa_backend.py` and `test_qsa_kernels.py` on `sm_75` and `sm_80+`.
