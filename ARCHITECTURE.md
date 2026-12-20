# Turing (`sm_75`) Microarchitectural & Fleet Architecture

This document summarizes the hardware constraints, instruction-set realities, interconnect ceilings, and heterogeneous placement rules that govern every kernel, transport, patch, and `NO-GO` decision in `boylenet-turing`.

## 1. Testbed Silicon (Public Hardware Descriptors)

| Node Label | Silicon | SMs | VRAM / Memory | Power Basis | Role in This Benchmark Suite |
| --- | --- | ---: | ---: | --- | --- |
| **Tesla T4 Node A** | NVIDIA Tesla T4 (`sm_75`, TU104) | 40 | 15,095.1 MiB GDDR6 | 70 W rated TDP | Datacenter Turing (`1x` FP16-acc HMMA rate) |
| **GeForce RTX 2080 Ti Workstation** | NVIDIA GeForce RTX 2080 Ti (`sm_75`, TU102) | 68 | 11,263.6 MiB GDDR6 | 250 W rated TDP | Consumer Turing (`2x` FP16-acc HMMA rate), PCIe 3.0 x16 |
| **Arrow Lake Edge Nodes 1–3** | Intel Core Ultra (Arrow Lake) + Arc iGPU, Vulkan 1.4 | — | Unified System RAM | 10.41–11.09 W idle / 16.15 W measured avg | Low-power MoE decode (`Gemma-4-26B-A4B-Q3_K_L`) |
| **Dual-Socket Xeon Host Pair** | Dual-socket x86-64 hosts, 25GbE `RoCEv2` NICs | — | Host DDR | — | Phase-0 host-staged KV-slab RDMA transport (`M2`, live run pending) |

Software baseline for CUDA receipts: PyTorch `2.11.0+cu128`, CUDA `12.8`, Triton `3.6.0`.

## 2. Turing `sm_75` Hard Hardware Ceilings

### 2.1 Shared Memory: The 64 KiB Wall
Unlike Ampere (`sm_80`: 164 KiB, `sm_86`: 99 KiB) or Hopper (`sm_90`: 228 KiB), Turing caps both **per-SM total shared memory** and **opt-in dynamic shared memory per block** (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`) at **65,536 bytes (64 KiB)**.

Consequences observed directly across upstream repositories:
- **`humming` (`W4A4` / `W3A4` / `W8A8` MoE):** Default `block_shape=(64, 256, 256)` requested `81,920–92,160 B`, causing `cuFuncSetAttribute` to fail with `CUDA_ERROR_INVALID_VALUE` on both Tesla T4 and GeForce RTX 2080 Ti.
- **`FreeToken` (Triton QSA):** Default `BLOCK_N=64, num_stages=2` for `head_dim=256` FP16 overflows 64 KiB SMEM on `sm_75`, raising `CompilationError` unless clamped down to `BLOCK_N=16`.
- **`ExLlamaV3` (`hgemm_f16acc`):** `Config<128, false>` requires `71,680 B` (invalid). Selecting XOR-swizzled `Config<64, true>` reduces SMEM to `49,152 B` (16 KiB headroom).
- **`qsa_sm75_tc` (`M1`):** Packs `sK` (`8 KiB`) + `sV` (`8 KiB`) + persistent upper-half `QH` (`16 KiB`) = **`32,768 B` static SMEM** — zero opt-in required and **2 CTAs/SM** fit inside 64 KiB.
- **`flash-attention-turing`:** Replacing hardcoded `65,536 B` with exact compile-time sizing drops `fwd hdim=64` to **`32,768 B`** (2 CTAs/SM potential), `hdim=96` to `36,864 B`, and `hdim=128` to `49,152 B`.

### 2.2 Tensor Core MMA Instruction Shapes
Turing lacks Ampere's `m16n8k16` FP16 MMA, `m16n8k32` INT8 MMA, and `m16n8k64` INT4 MMA. Every kernel targeting `sm_75` must target Turing-native PTX:

| Precision | Ampere+ (`sm_80+`) | Turing Native (`sm_75`) | Equivalence / Notes |
| --- | --- | --- | --- |
| FP16 (`f32` or `f16` acc) | `mma.sync.aligned.m16n8k16` | `2x mma.sync.aligned.m16n8k8` | Identical warp-lane fragment layout (`{a0,a1},{b0}` then `{a2,a3},{b1}`) |
| INT8 (`s32` acc) | `mma.sync.aligned.m16n8k32` | `8x mma.sync.aligned.m8n8k16` | Bit-identical `RS[0..7]` accumulator layout |
| INT4 (`s32` acc) | `mma.sync.aligned.m16n8k64` | `m8n8k32` | Verified on RTX 2080 Ti via `mcboyle/humming`: `155.86 TOPS` (`gs=0`) / `137.34 TOPS` (`gs=128`) |
| SMEM Matrix Load | `ldmatrix.m8n8.{x2,x4}[.trans]` | **Native on `sm_75`** | Full warp-wide matrix loads available |

Datacenter vs. consumer Turing divergence: GeForce RTX 20xx runs **FP16-accumulate HMMA at 2x the rate of FP32-accumulate HMMA**, whereas datacenter Tesla T4 runs both at `1x`. This is why `ExLlamaV3`'s `hgemm_f16acc` retains a runtime `rate_kernel` probe (`t32 / t16 >= 1.5f`) and `qsa_sm75_tc` exposes `fp16_acc_pv` as an opt-in flag.

### 2.3 Missing Async Copy & Native BF16
- **No `cp.async`:** Global-to-shared copies must use synchronous `uint4` (16 B) loads separated by `__syncthreads()`, trading HBM/compute overlap for guaranteed race-freedom.
- **No native `bf16` Tensor Cores or ALU:** `__hadd2`/`__hsub2` on `nv_bfloat162` and `cvt.*.bf16` fail compilation on `sm_75`. In `mcboyle/magnitude` Layer 1 (`feat/turing-sm75-layer1`), BF16 conversions lower to exact bit-shift (`bf16 -> f32`) and IEEE 754 round-to-nearest-even with quiet-NaN preservation (`f32 -> bf16`).

### 2.4 The Triton 3.6 Scalar-FMA Lowering Wall
On `sm_75`, Triton `3.6.0` lowers `tl.dot(fp16, fp16)` to **scalar CUDA-core FP16 FMA instructions with zero Tensor Core `mma` instructions**. Measured on `head_dim=256` sparse QSA prefill (`benchmarks/receipts/m1_qsa_*.json`), Triton 3.6 stalls at **`0.26–0.73 TFLOPS` on Tesla T4** and **`0.60–1.62 TFLOPS` on RTX 2080 Ti** — leaving >95% of Tensor Core throughput idle. Inline PTX (`qsa_sm75_tc`) recovers `12.25x–52.12x` on T4 and `20.59x–40.16x` on RTX 2080 Ti.

## 3. Interconnect & Storage Offload Ceilings

### 3.1 PCIe 3.0 x16 Host-to-Device Expert Streaming
Measured with `FreeToken` `bench_offload_cache_copy.py` on **GeForce RTX 2080 Ti Workstation** (`qwen3.5-35B`, BF16, 2 banks, `expert_bytes = 6.00 MiB`, `cache_slots = 256` / `1.5 GiB`):
- Peak sustained copy bandwidth saturates flat at **`13.2 GB/s`** across batch sizes `1` to `32` (`13.0 GB/s` at 12 MiB miss, `13.1 GB/s` at 24 MiB, `13.2 GB/s` from 48 MiB to 1,536 MiB).
- At `bs=1, k=8`, a 25% miss rate (`12.0 MiB`) costs `0.965 ms/layer` (`38.59 ms/tok` across 40 layers); 100% miss rate (`48.0 MiB`) costs `3.819 ms/layer` (`152.77 ms/tok`).
- Keeping `cache_slots = 4096` (`24.0 GiB`) OOMs the 11 GiB RTX 2080 Ti during buffer allocation (`8.00 GiB` request with `0` bytes free).

### 3.2 25GbE `RoCEv2` Host-Staged KV-Slab Transport (`M2`)
`transport/mag_roce_kv` implements a strict binary wire format (`MAGKV01\0`, 192-byte cacheline-aligned header, 64-byte aligned K/V/metadata slabs, streaming SHA-256 verification) over native `libibverbs` RC-QP `RDMA_WRITE_WITH_IMM` with zero silent TCP fallback. Three wire encodings trade compute/precision against network bytes (`qwen4-32b` `seq_len=4096` synthetic snapshot sizes observed in client setup):
- `fp16` (`DenseFp16`): `1024.00 MiB`
- `k8v4` (`AffineK8V4`): `448.00 MiB` (`2.29x` reduction)
- `k4v4` (`RotatedK4V4`): `268.00 MiB` (`3.82x` reduction)

**Status:** `PENDING_M2_UPDATE` — initial live RDMA attempts hit host `RLIMIT_MEMLOCK` (`MR 16,777,216 B > 8,388,608 B`). Final live 25GbE RDMA vs. TCP throughput/latency JSON receipts will replace this marker once the unlocked dual-host run finishes.

## 4. Heterogeneous Silicon Placement (`tok/s/W` Economics)

Rather than forcing every workload onto one GPU class, Boylenet places workloads by bottleneck:

```text
Compute-bound prefill & quantized GEMM  -->  RTX 2080 Ti (68 SMs, 2x f16acc) / T4 (40 SMs, 70 W TDP)
Low-power 24x7 sparse MoE decode        -->  Arrow Lake Arc Vulkan 1.4 (16.15 W measured, 0.203 tok/s/W)
Multi-node KV cache handoff             -->  25GbE RoCEv2 host-staged RDMA (k4v4 = 3.82x wire shrink)
Large-context INT8 attention (Turing)   -->  REJECTED (SageAttention 1.29x kernel ceiling = NO-GO)
```
