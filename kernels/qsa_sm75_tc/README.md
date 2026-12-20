# `qsa_sm75_tc` — Turing (`sm_75`) Tensor Core `head_dim=256` Sparse QSA Prefill Kernel

Standalone, Apache-2.0 PyTorch C++/CUDA extension delivering native Turing (`sm_75`) Tensor Core (`mma.sync.aligned.m16n8k8`) sparse-paged QSA prefill attention for `head_dim=256` — bypassing the Triton 3.6 `tl.dot` scalar-FMA bottleneck on RTX 2080 / 2080 Ti and Tesla T4.

## Why This Exists

On `sm_75`, Triton 3.6 lowers `tl.dot(fp16, fp16)` to scalar CUDA-core FP16 `fma` instructions with `0` Tensor Core `mma` instructions. `qsa_sm75_tc` emits inline-PTX `mma.sync.aligned.m16n8k8` and `ldmatrix.sync.aligned.m8n8.x4(.trans)` directly with XOR-swizzled shared memory, zero `cp.async`, and full CUDA-graph stream safety (`at::cuda::getCurrentCUDAStream()`).

## Shared Memory Budget (`<= 64 KiB/SM`)

Both FP16 and K8V5 kernels allocate **exactly `32,768` bytes (`32 KiB`)** of static shared memory per CTA:

| Region | Offset | Size | Purpose |
| --- | ---: | ---: | --- |
| `sK` | `0 B` | `8,192 B` | `BN=16 x HD=256` FP16 K tile (XOR-swizzled) |
| `sV` | `8,192 B` | `8,192 B` | `BN=16 x HD=256` FP16 V tile (XOR-swizzled) |
| `QH` | `16,384 B` | `16,384 B` | Persistent upper Q dims `128..255` (`BM=64 x 128` FP16) |
| **Total** | — | **`32,768 B`** | **2 CTAs/SM = `65,536 B` (`64 KiB/SM`)** |

During the prologue only, `[0, 16384)` stages Q dims `0..127` before loading them into per-warp MMA A fragments (`32` regs/thread). No `cudaFuncSetAttribute` opt-in is required because `32 KiB <= 48 KiB`.

## Kernels

- **`qsa_prefill_fp16_sm75(q, k_pages, v_pages, block_indices, block_counts, scale=None, causal=True, q_offset=None, fp16_acc_pv=False)`**
  - `q`: `[Tq, Hq, 256]` float16
  - `k_pages`, `v_pages`: `[num_pages, page_size, Hkv, 256]` float16 (`page_size % 16 == 0`, typically `64`)
  - `block_indices`: `[ceil(Tq/64), Hkv, max_selected]` int32 sparse page IDs
  - `block_counts`: `[ceil(Tq/64), Hkv]` int32
  - `fp16_acc_pv=False` (default): `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` directly into `oacc` for both `Q @ K^T` and `P @ V`.
  - `fp16_acc_pv=True`: `mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` per 16-key `P @ V` tile widened into fp32 `oacc` (2x HMMA rate on GeForce RTX 20xx).

- **`qsa_prefill_k8v5_sm75(q, k_int8_pages, k_scales, v_q5_pages, v_scales, v_zeros, block_indices, block_counts, scale=None, causal=True, q_offset=None, fp16_acc_pv=False)`**
  - `k_int8_pages`: `[num_pages, page_size, Hkv, 256]` int8 (`k = k_int8 * k_scale`; `int8 -> fp16` exact in SMEM, `k_scale` applied in fp32 on QK scores)
  - `v_q5_pages`: `[num_pages, page_size, Hkv, 160]` uint8 (8 x 5-bit fields per 5-byte little-endian group, field `i` at bits `[5i, 5i + 5)`)
  - `k_scales`, `v_scales`, optional `v_zeros`: `[num_pages, page_size, Hkv]` float32
  - `v_zeros=None` matches FreeToken's exact symmetric signed int5 layout (`(f ^ 16) - 16`, `[-16, 15]`).
  - `v_zeros!=None` selects unsigned uint5 (`[0, 31]`, `v = f * v_scale + v_zero`).
  - Python helpers: `pack_int5`, `unpack_int5`, `pack_k8v5`, `unpack_k8v5`.

## Build & Run

```bash
# Build in-place (defaults to TORCH_CUDA_ARCH_LIST=7.5)
python3 setup.py build_ext --inplace

# Verify against exact FP32 reference + benchmark vs Triton 3.6 tl.dot & dense SDPA
python3 bench_and_verify.py --out qsa_sm75_tc_results.json
```

## License

Apache License 2.0 (see `LICENSE`).
