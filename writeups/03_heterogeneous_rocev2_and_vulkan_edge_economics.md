# Heterogeneous RoCEv2 KV Transport, PCIe 3.0 Offload & Edge Vulkan `tok/s/W` Economics

Kernel TFLOPS only solve half the serving problem. This writeup measures the other half — moving KV caches between nodes (`M2`), streaming MoE experts across PCIe 3.0 x16 (`FreeToken`), and comparing actual **measured wall tokens-per-watt** on Intel Arrow Lake Arc Vulkan 1.4 edge silicon against Turing GPUs.

---

## 1. 25GbE `RoCEv2` Host-Staged KV-Slab Transport (`transport/mag_roce_kv`)

`transport/mag_roce_kv/` is a clean-room Apache-2.0 Rust + C/`libibverbs` prototype for Phase-0 25GbE RoCEv2 KV-cache snapshot handoff:

- **Binary wire format (`MAGKV01\0`):** 192-byte cacheline-aligned header, 64-byte aligned K/V/metadata slabs, zero-copy `KvSnapshotView`, and streaming SHA-256 end-to-end verification.
- **Native RC-QP `RDMA_WRITE_WITH_IMM`:** Credit-based flow control with persistent PD/MR reuse via `dlopen("libibverbs.so.1")` (plus optional `MAG_ROCE_LINK_IBVERBS=1` direct linking) and **zero silent fallback** between `rdma` and `tcp`.
- **Measured synthetic snapshot wire sizes (`qwen4-32b`, `seq_len=4096`):**

  | Encoding | Codec Mode | Wire Payload | Shrink vs FP16 |
  | --- | --- | ---: | ---: |
  | `fp16` | `DenseFp16` | `1024.00 MiB` | `1.00x` |
  | `k8v4` | `AffineK8V4` | `448.00 MiB` | **`2.29x`** |
  | `k4v4` | `RotatedK4V4` | `268.00 MiB` | **`3.82x`** |

- **Live Dual-Host 25GbE `RoCEv2` Receipt Results (ConnectX-4 Lx P2P, `MTU=4096`, `RLIMIT_MEMLOCK=unlimited`, `5` iterations each):**
  - Initial RDMA client invocations intentionally failed closed when `MR 16,777,216 B > RLIMIT_MEMLOCK 8,388,608 B`, proving **zero silent TCP fallback**.
  - After unlocking `ulimit -l unlimited` and validating the `dlopen("libibverbs.so.1")` `IBV_QP_*` ABI mask alignment against `rdma-core` `<infiniband/verbs.h>`, all 3 RDMA encodings transferred end-to-end with **`100%` SHA-256 bit-exact integrity**:

  | Transport & Codec | Wire Payload | Median Latency | Median / Peak BW | Speedup vs TCP FP16 | SHA-256 Match | Receipt |
  | --- | ---: | ---: | ---: | ---: | :---: | --- |
  | `tcp` `fp16` (`DenseFp16`) | `1024.00 MiB` | `14,315.30 ms` | `0.60 / 0.60 Gbps` | `1.00x` | `true` | `m2_roce_kv_tcp_fp16.json` |
  | `rdma` `fp16` (`DenseFp16`) | `1024.00 MiB` | **`1,389.74 ms`** | **`6.18 / 6.22 Gbps`** | **`10.30x`** | `true` | `m2_roce_kv_fp16.json` |
  | `rdma` `k8v4` (`AffineK8V4`) | `448.00 MiB` | **`606.15 ms`** | **`6.20 / 6.22 Gbps`** | **`23.62x`** | `true` | `m2_roce_kv_k8v4.json` |
  | `rdma` `k4v4` (`RotatedK4V4`) | `268.00 MiB` | **`362.87 ms`** | **`6.20 / 6.29 Gbps`** | **`39.45x`** | `true` | `m2_roce_kv_k4v4.json` |

  *(Note: `mag-roce-kv-bench` intentionally uses a single RC-QP synchronous-slot staging loop; on the same physical 25GbE ConnectX-4 Lx fabric, uncontended dual-pair multi-slot async `RDMA_WRITE_WITH_IMM` reaches **`24.333 Gbps` on Pair 1 (`97.3%` line rate) + `22.179 Gbps` on Pair 2 = `46.498 Gbps` simultaneous dual-pair aggregate (`93.0%` of 50 Gbps line rate, `CRC32C` verified)** — see `benchmarks/receipts/ws3e_dual_pair_roce_uncontended.json`.)*

---

## 2. PCIe 3.0 x16 MoE Expert Offload Ceiling (`FreeToken` on RTX 2080 Ti)

Measured directly on **GeForce RTX 2080 Ti Workstation** (`benchmarks/receipts/freetoken_offload_2080ti.txt`) using `qwen3.5-35B` (`bf16`, `2` banks, `L=40`, `E=256`, `k=8`, `expert_bytes = 6.00 MiB`, `cache_slots = 256` / `1.5 GiB`):

| Batch (`bs`) | Active Experts | Miss Rate | Misses | Copy Volume | Layer Copy Time | Sustained BW | Est. 40-Layer `tok_ms` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `8` | `0.00` | `0` | `0.0 MiB` | `0.012 ms` | — | `0.47 ms` |
| `1` | `8` | `0.25` | `2` | `12.0 MiB` | `0.965 ms` | `13.0 GB/s` | `38.59 ms` |
| `1` | `8` | `0.50` | `4` | `24.0 MiB` | `1.914 ms` | `13.1 GB/s` | `76.57 ms` |
| `1` | `8` | `1.00` | `8` | `48.0 MiB` | `3.819 ms` | **`13.2 GB/s`** | `152.77 ms` |
| `4` | `32` | `1.00` | `32` | `192.0 MiB` | `15.240 ms` | **`13.2 GB/s`** | `609.59 ms` |
| `16` | `128` | `1.00` | `128` | `768.0 MiB` | `60.962 ms` | **`13.2 GB/s`** | `2438.47 ms` |
| `32` | `256` | `1.00` | `256` | `1536.0 MiB` | `122.019 ms` | **`13.2 GB/s`** | `4880.77 ms` |

**Two practical systems lessons:**
1. PCIe 3.0 x16 caps cold-expert streaming at a rock-steady **`13.2 GB/s`** — meaning even a 25% miss rate at `bs=1` adds `38.6 ms/tok` (~`25.9 tok/s` ceiling from H2D copy alone, before compute). Expert-cache hit rate dominates decode latency far more than kernel FLOPs.
2. Attempting `cache_slots = 4096` (`24.0 GiB`) fails with `torch.OutOfMemoryError` on the 11 GiB RTX 2080 Ti (`8.00 GiB` allocation request, `0` bytes free).

---

## 3. Edge Power Economics: Arrow Lake Intel Arc Vulkan 1.4 (`15.99 W` Measured Wall, `99.9%` 3-Node Linear Scaling)

Measured directly across **`benchmarks/receipts/m3_arc_vulkan_swarm.json`** (`magnitude-inference 0.3.43`) and **`benchmarks/receipts/m3_arc_vulkan_swarm_clean.json`** (`ollama-vulkan` / `libggml-vulkan.so` with `OLLAMA_VULKAN=1 OLLAMA_IGPU_ENABLE=1`, `22.6 GiB` UMA) running the identical **`Gemma-4-26B-A4B-Q3_K_L`** (`26B MoE / 4B active`, `13 GiB` GGUF, `160` completion tokens per node) on three Intel Arrow Lake Edge Nodes (`Intel(R) Graphics (ARL)`, Mesa Vulkan 1.4):

### 3.1 Clean 3-Node Scaling (`libggml-vulkan.so`) vs. `magnitude-inference 0.3.43` Root-Cause Diagnosis

| Engine & Run | Active Nodes | Idle Power | Avg Load Power | Peak Power | Prefill (`pp`) | Decode (`tg`) | Efficiency (`tok/s/W`) | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `magnitude 0.3.43` 1-node | `edge-node-1` | `10.55 W` | `16.15 W` | `22.94 W` | `0.56 tok/s` | `3.28 tok/s` | `0.203 tok/s/W` | Clean (`160` tok), cold prefill `112.6s` |
| `magnitude 0.3.43` 3-node | `edge-node-1..3` | `32.05 W` | `89.34 W` | `113.94 W` | `0.58–3.12` | `1.05 agg` (`6.86 sum`)* | `0.012 agg`* | Failed (`1/3`): `i915` `Fence expiration time out` -> `VK_ERROR_DEVICE_LOST` |
| **`ollama-vulkan` 1-node** | `edge-node-1` | `10.66 W` | **`15.99 W`** | `21.13 W` | **`126.92 tok/s`** (`226.6x`) | **`5.51 tok/s`** (`1.68x`) | **`0.3446 tok/s/W`** (`2.90 J/tok`) | **Clean `160/160` tok (`29.58s`)** |
| **`ollama-vulkan` 3-node swarm** | `edge-node-1..3` | `32.20 W` | **`53.95 W`** | `65.14 W` | **`131.6–141.2 tok/s`** | **`16.51 sum` (`15.96 wall`)** | **`0.3060 tok/s/W`** (`3.27 J/tok`) | **`3/3` CLEAN (`480` tok in `30.08s`, `2.996x` = `99.9%` scaling eff!)** |

**Root Cause of `magnitude-inference 0.3.43` 3-Node Failure (Kernel-Verified):**
`magnitude-inference 0.3.43` requested `19.86 GB` for `Gemma-4-26B-A4B-Q3_K_L` against an `18.50 GB` UMA budget (`whole_bank_short = 1.37 GB`), causing `i915` shmem GPU memory purging and triggering kernel `Fence expiration time out i915-0000:00:02.0` -> `vkGetQueryPoolResults: timestamp queries remained VK_NOT_READY` (`VK_ERROR_DEVICE_LOST`) on `edge-node-2` and `edge-node-3`. By contrast, `libggml-vulkan.so` (`OLLAMA_VULKAN=1 OLLAMA_IGPU_ENABLE=1`, `OLLAMA_FLASH_ATTENTION=1`, `q8_0` KV) fits cleanly inside the `22.6 GiB` (`18.8–20.3 GiB` available) Arrow Lake Vulkan UMA heap, delivering **`226.6x` faster prefill**, **`1.68x` faster decode**, **`1.70x` higher single-node `tok/s/W` (`0.3446`)**, and **`99.9%` 3-node linear scaling efficiency (`16.51 tok/s @ 53.95 W = 0.3060 tok/s/W`)** with bit-identical coherent output across all 3 nodes.

### 3.2 Comparing Edge Measured Wall Power vs. Turing Rated TDP
We do **not** report fabricated `tok/s/W` numbers where full-system wall-power receipts are absent. Instead, `charts/tok_per_watt_crown.png` keeps the two bases cleanly separated:
- **End-to-end MoE LLM decode (measured wall power):** Arrow Lake Edge Node 1 (`ollama-vulkan`) = `5.51 tok/s @ 15.99 W =` **`0.3446 tok/s/W`** (`2.90 J/tok`, `5.33 W` incremental above `10.66 W` idle); 3-node concurrent swarm = `16.51 tok/s @ 53.95 W =` **`0.3060 tok/s/W`** (`3.27 J/tok`).
- **End-to-end dense LLM prefill (`Qwen/Qwen3-1.7B`, measured GPU telemetry in `e2e_turing_llm_{2080ti,t4}.json`):** `FlashAttention-Turing` accelerates whole-model `S=4096` prefill by **`3.60x`** on RTX 2080 Ti (`12,135 pp tok/s`, `-2.40 GiB` VRAM) and **`3.40x`** on Tesla T4 (`3,475 pp tok/s`, `-2.40 GiB` VRAM), with exact greedy decode token match (`first_16_ids_exact_match = true`).
- **Attention kernel compute efficiency (measured kernel TFLOPS ÷ rated TDP):**
  - **Tesla T4 (`70 W` TDP):** `fa_turing_fork` `D=64 S=4096 non-causal` = `18.45 TFLOPS` (**`0.264 TFLOPS/W`**); `D=128 S=4096 non-causal` = `18.32 TFLOPS` (**`0.262 TFLOPS/W`**); `qsa_sm75_tc` `tq1024_sel16_dense_causal` = `20.16 TFLOPS` (**`0.288 TFLOPS/W`**).
  - **GeForce RTX 2080 Ti (`250 W` TDP):** `fa_turing_fork` `D=128 S=4096 non-causal` = `54.36 TFLOPS` (**`0.217 TFLOPS/W`**); `qsa_sm75_tc` `tq1024_sel32_gqa8_noncausal` = `48.78 TFLOPS` (**`0.195 TFLOPS/W`**).

The takeaway is crisp: RTX 2080 Ti wins absolute latency and throughput (`2.4x–3.5x` faster per kernel than T4), **Tesla T4 beats RTX 2080 Ti in kernel `TFLOPS/W` (`0.262–0.288` vs `0.195–0.217`)**, and **Arrow Lake Arc Vulkan 1.4 owns ultra-low-power 24x7 MoE serving (`15.99 W` per node / `53.95 W` for a 3-node `16.51 tok/s` swarm — less than a single T4's `70 W` TDP!)**.

Chart: `charts/tok_per_watt_crown.png` and `charts/rocev2_kv_transfer_latency.png`.
