# Solving Triton 3.6's Scalar-FMA Lowering Wall for Sparse QSA on Turing (`sm_75`)

**Measured Headline:** `qsa_sm75_tc` (`kernels/qsa_sm75_tc/`) recovers **`12.25x–52.12x` speedup on Tesla T4** and **`20.59x–40.16x` speedup (up to `48.78 TFLOPS`) on GeForce RTX 2080 Ti** over Triton 3.6 `tl.dot` on `head_dim=256` sparse-paged QSA prefill, passing **`52/52` verification checks** (51 numerical + CUDA Graph capture/replay) on both GPUs.

---

## 1. The Failure Mode: Triton 3.6 Emits Zero Tensor Core Instructions on `sm_75`

On Turing (`sm_75`), Triton `3.6.0` drops Tensor Core lowering for `tl.dot(fp16, fp16)` and instead lowers matrix multiplications to **scalar CUDA-core FP16 FMA instructions** with zero `mma.sync` ops. On `head_dim=256` block-sparse paged QSA attention (`benchmarks/receipts/m1_qsa_t4.json`, `benchmarks/receipts/m1_qsa_2080ti.json`), that collapses throughput to a fraction of silicon capability:

- **Tesla T4 (`40` SMs, `64 KiB` SMEM):** Triton 3.6 FP16 = `0.39–0.73 TFLOPS`; K8V5 = `0.26–0.47 TFLOPS`.
- **GeForce RTX 2080 Ti (`68` SMs, `64 KiB` SMEM):** Triton 3.6 FP16 = `0.82–1.62 TFLOPS`; K8V5 = `0.60–1.08 TFLOPS`.

Adding insult to injury, FreeToken's un-clamped Triton split-K kernel (`BLOCK_N=64, num_stages=2` for `head_dim=256` FP16) overflows Turing's 64 KiB shared-memory ceiling and fails compilation outright — reproduced directly in `benchmarks/receipts/freetoken_qsa_2080ti.json` (`6/6` `CompilationError` across `tq={512,1024,2048}`, `tune={0,1}`).

## 2. Clean-Room Design: `qsa_sm75_tc` (`M1`)

Instead of fighting Triton's `sm_75` backend, `kernels/qsa_sm75_tc/` emits Turing-native inline PTX directly inside a standalone Apache-2.0 PyTorch C++/CUDA extension:

1. **Turing-native MMA & matrix loads:**
   - `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (default `fp16_acc_pv=False`) or `.f16.f16.f16.f16` widened into FP32 `oacc` (`fp16_acc_pv=True` opt-in for GeForce RTX 20xx's 2x FP16-acc rate).
   - `ldmatrix.sync.aligned.m8n8.x4(.trans)` with XOR-swizzled shared memory to avoid bank conflicts.
   - **Zero `cp.async`** (absent on `sm_75`) and **zero host-device syncs** (`at::cuda::getCurrentCUDAStream()` for CUDA-graph safety).

2. **Exact `32,768 B` static shared-memory budget (2 CTAs/SM):**

   | Region | Offset | Bytes | Purpose |
   | --- | ---: | ---: | --- |
   | `sK` | `0 B` | `8,192 B` | `BN=16 x HD=256` FP16 K tile (XOR-swizzled) |
   | `sV` | `8,192 B` | `8,192 B` | `BN=16 x HD=256` FP16 V tile (XOR-swizzled) |
   | `QH` | `16,384 B` | `16,384 B` | Persistent upper Q dims `128..255` (`BM=64 x 128` FP16) |
   | **Total** | — | **`32,768 B`** | **2 CTAs/SM = `65,536 B` (`64 KiB/SM`), zero opt-in required** |

   Lower Q dims `0..127` stage through `[0, 16384)` during the prologue only and remain live in warp MMA A fragments (`32` regs/thread).

3. **Fused `k8v5` quantized paged-KV dequantization:**
   - `k_int8_pages` (`int8` + FP32 `k_scales`): exact `int8 -> fp16` conversion in SMEM, with `k_scale` folded into FP32 QK scores.
   - `v_q5_pages` (`uint8`, `160` bytes per `256`-dim row, 8 x 5-bit little-endian fields per 5-byte group): supports both symmetric signed int5 (`v_zeros=None`, `(f ^ 16) - 16` in `[-16, 15]`) and asymmetric unsigned uint5 (`v_zeros!=None`, `[0, 31]`).

## 3. Measured Live Silicon Results (`head_dim=256`, PyTorch `2.11.0+cu128`, CUDA `12.8`)

### 3.1 Tesla T4 (`40` SMs, `f32acc` median latency)

| Workload | `qsa_sm75_tc` FP16 | Triton 3.6 FP16 | Speedup (FP16) | `qsa_sm75_tc` K8V5 | Triton 3.6 K8V5 | Speedup (K8V5) | Dense SDPA (eff) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tq512_sel16_gqa8_causal` | `0.929 ms` (`8.71 TF`) | `11.424 ms` (`0.71 TF`) | **`12.29x`** | `1.272 ms` (`6.36 TF`) | `17.690 ms` (`0.46 TF`) | **`13.91x`** | `0.247 ms` (`0.27x`) |
| `tq1024_sel16_dense_causal` | `0.427 ms` (`20.16 TF`) | `22.235 ms` (`0.39 TF`) | **`52.12x`** | `1.381 ms` (`6.22 TF`) | `32.512 ms` (`0.26 TF`) | **`23.54x`** | `1.117 ms` (`2.62x`) |
| `tq1024_sel32_gqa8_causal` | `1.832 ms` (`17.47 TF`) | `46.490 ms` (`0.69 TF`) | **`25.38x`** | `2.951 ms` (`10.84 TF`) | `72.109 ms` (`0.44 TF`) | **`24.43x`** | `0.889 ms` (`0.49x`) |
| `tq2048_sel32_gqa8_causal` | `7.746 ms` (`8.30 TF`) | `94.880 ms` (`0.68 TF`) | **`12.25x`** | `8.121 ms` (`7.91 TF`) | `145.455 ms` (`0.44 TF`) | **`17.91x`** | `5.857 ms` (`0.76x`) |
| `tq1024_sel32_gqa8_noncausal` | `3.592 ms` (`9.56 TF`) | `47.363 ms` (`0.73 TF`) | **`13.18x`** | `3.431 ms` (`10.01 TF`) | `73.587 ms` (`0.47 TF`) | **`21.45x`** | `5.144 ms` (`1.43x`) |

### 3.2 GeForce RTX 2080 Ti (`68` SMs, `f32acc` median latency)

| Workload | `qsa_sm75_tc` FP16 | Triton 3.6 FP16 | Speedup (FP16) | `qsa_sm75_tc` K8V5 | Triton 3.6 K8V5 | Speedup (K8V5) | Dense SDPA (eff) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tq512_sel16_gqa8_causal` | `0.285 ms` (`28.22 TF`) | `5.876 ms` (`1.37 TF`) | **`20.59x`** | `0.361 ms` (`22.31 TF`) | `8.051 ms` (`1.00 TF`) | **`22.30x`** | `0.142 ms` (`0.50x`) |
| `tq1024_sel16_dense_causal` | `0.281 ms` (`30.65 TF`) | `10.510 ms` (`0.82 TF`) | **`37.46x`** | `0.359 ms` (`23.95 TF`) | `14.415 ms` (`0.60 TF`) | **`40.16x`** | `0.444 ms` (`1.58x`) |
| `tq1024_sel32_gqa8_causal` | `0.680 ms` (`47.59 TF`) | `21.269 ms` (`1.52 TF`) | **`31.29x`** | `0.999 ms` (`32.37 TF`) | `31.454 ms` (`1.03 TF`) | **`31.47x`** | `0.450 ms` (`0.66x`) |
| `tq2048_sel32_gqa8_causal` | `1.559 ms` (`41.08 TF`) | `42.273 ms` (`1.51 TF`) | **`27.12x`** | `1.989 ms` (`32.20 TF`) | `61.619 ms` (`1.04 TF`) | **`30.98x`** | `1.614 ms` (`1.04x`) |
| `tq1024_sel32_gqa8_noncausal` | `0.704 ms` (`48.78 TF`) | `21.269 ms` (`1.62 TF`) | **`30.20x`** | `1.118 ms` (`30.72 TF`) | `31.701 ms` (`1.08 TF`) | **`28.35x`** | `1.668 ms` (`2.37x`) |

### 3.3 Accuracy & CUDA Graph Safety (`52/52` Checks per GPU)

Against exact FP32 reference across `13` suites (`11` functional/edge/asymmetric/tail/GQA suites + strided-Q + `torch.cuda.CUDAGraph` capture/replay):
- **Tesla T4:** FP16 `f32acc` max `rel_l2 = 0.000295`, min `cosine_sim = 0.99999988`; K8V5 `f32acc` max `rel_l2 = 0.000361`, min `cosine_sim = 0.99999988`; `cuda_graph_capture`: **PASS**.
- **GeForce RTX 2080 Ti:** FP16 `f32acc` max `rel_l2 = 0.000295`, min `cosine_sim = 0.99999982`; K8V5 `f32acc` max `rel_l2 = 0.000360`, min `cosine_sim = 0.99999988`; `cuda_graph_capture`: **PASS**.

## 4. Honest Scope Boundary (Rule 6/7)

- Notice that at short/high-density GQA-8 shapes (`tq512_sel16_gqa8_causal`), dense cuDNN/PyTorch SDPA at `tkv_eff=1024` is still faster (`0.247 ms` vs `0.929 ms` on T4; `0.142 ms` vs `0.285 ms` on RTX 2080 Ti) because sparse-page gather adds indexing overhead when the effective KV window is tiny. Sparse QSA pulls decisively ahead once effective sparsity grows (`2.62x` faster than dense SDPA on T4 `tq1024_sel16_dense_causal`; `2.37x` faster on RTX 2080 Ti `tq1024_sel32_gqa8_noncausal`).
- In upstream `mcboyle/FreeToken` (`patches/freetoken.md`), `qsa_sm75_tc` consumes **block-level** `block_indices`/`block_counts`, whereas upstream `qsa_sparse_paged_attention` accepts **token-level** `logical_indices`. Our PR therefore ships both the standalone `qsa_sm75_tc` backend (`FREETOKEN_QSA_SM75_TC`) and the mandatory 64 KiB Triton `BLOCK_N` clamp without silently changing token-level attention semantics.

**Reproducibility:** All raw receipts live in `benchmarks/receipts/m1_qsa_t4.json` and `benchmarks/receipts/m1_qsa_2080ti.json`. Chart: `charts/m1_qsa_tc_vs_triton36.png`.
