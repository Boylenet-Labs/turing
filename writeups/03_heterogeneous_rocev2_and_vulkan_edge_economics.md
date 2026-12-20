# Heterogeneous RoCEv2 KV Transport, PCIe 3.0 Offload & Edge Vulkan Energy Economics

Kernel TFLOPS only solve half the serving problem. This writeup measures the other half — moving KV caches between nodes (`M2` + `P1-B` sync-window & `ΔPPL` audit), streaming MoE experts across PCIe 3.0 x16 (`FreeToken`), and comparing **CPU-only vs Intel Arrow Lake Arc Vulkan 1.4** using **RAPL package (`pkg`) and platform (`psys`) power** (gross and net of idle) alongside Turing rated TDP.

---

## 1. 25GbE `RoCEv2` Host-Staged KV-Slab Transport (`transport/mag_roce_kv`)

`transport/mag_roce_kv/` is a clean-room Apache-2.0 Rust + C/`libibverbs` prototype for Phase-0 25GbE RoCEv2 KV-cache snapshot handoff:

- **Binary wire format (`MAGKV01\0`):** 192-byte cacheline-aligned header, 64-byte aligned K/V/metadata slabs, zero-copy `KvSnapshotView`, and streaming SHA-256 end-to-end verification.
- **Native RC-QP `RDMA_WRITE_WITH_IMM`:** Credit-based flow control with persistent PD/MR reuse via `dlopen("libibverbs.so.1")` (plus optional `MAG_ROCE_LINK_IBVERBS=1` direct linking) and **zero silent fallback** between `rdma` and `tcp`.
- **Synthetic snapshot wire sizes (`qwen4-32b`, `seq_len=4096`):**

  | Encoding | Codec Mode | Wire Payload | Shrink vs FP16 |
  | --- | --- | ---: | ---: |
  | `fp16` | `DenseFp16` | `1024.00 MiB` | `1.00x` |
  | `k8v4` | `AffineK8V4` | `448.00 MiB` | **`2.29x`** |
  | `k4v4` | `RotatedK4V4` | `268.00 MiB` | **`3.82x`** |

### 1.1 Synchronized Common-Window Dual-Pair Fabric Ceiling (`p1b_rdma_sync_window.json`)

Superseding the unaligned-window `ws3e_dual_pair_roce_uncontended.json` run (where Round 3 sender aggregate was `24.319 + 22.179 = 46.498 Gbps`; earlier prose mixed Round 2 receiver `24.333` with Round 3 sender `22.179`), both pairs were started against a shared NTP-synced future epoch `t_go` (**start skew `0.00–0.54 ms`**) and sampled every `0.5s` via ConnectX-4 Lx hardware counters (`port_xmit_data * 4` / `port_rcv_data * 4`, calibrated `hw_tx_bytes / payload_bytes = 1.0142`, zero error-counter deltas) over interior common windows `CW ≈ 9.25s`:

- **Clean dual-pair `ib_write_bw` (`P1: rdma-host-1 -> t4-node-b`, `P2: t4-node-c -> t4-node-a`):**
  - Round 0 peak: `24.856 + 24.849 =` **`49.705 Gbps` RX / `49.704 Gbps` TX (`99.41%` of 50G)**
  - 3-round median: **`49.667 Gbps` RX / `49.666 Gbps` TX (`99.33%` of 50G)** at `4.4%–5.3%` single-core CPU.
- **Original orientation (`P2: t4-node-a -> t4-node-c`):** `40.327–43.516 Gbps` (`41.062 Gbps` median; Pair 2 dropped to `15.5–18.7 Gbps` during concurrent host compile load — note: exact causation is not isolated because `bd_roce_kv_xfer` vs `ib_write_bw` differed in the same direction).
- **CRC32C-verified `bd_roce_kv_xfer` (36/36 = 144 GiB bit-exact):** clean orientation CW HW median **`17.93 Gbps`** (`15.58 Gbps` app duty-cycled goodput; Pair 1 `24.46 Gbps`, Pair 2 `9.18–10.48 Gbps`).

### 1.2 Apples-to-Apples Server-Wire RDMA vs TCP (`p1b_tcp_vs_rdma_equiv.json`)

**Important measurement-artifact correction:** In `mag-roce-kv-bench`, `TcpFallbackTransport::send_snapshot` stops its client timer *after* the server finishes **two** single-threaded pure-Rust SHA-256 passes on a Broadwell host lacking SHA-NI (`no_sha_ni`: `152.5 / 154.7 / 158.8 MiB/s`, consuming **`85.0%–89.1%`** of elapsed TCP wall time), whereas `RdmaRoceV2Transport` stops *before* server double-SHA-256. Leading with the apples-to-apples **server wire receive** comparison removes that asymmetry:

| Encoding | Payload (MiB) | TCP Client (ms / Gbps) | **TCP Server Wire Recv (ms / Gbps)** | RDMA `slots=8` Client (ms / Gbps) | Client Ratio (artifact) | **Server Wire Ratio (RDMA/TCP)** | TCP Double-SHA Share (`MiB/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` (`iters=3`) | `1024.0` | `15,800.6 / 0.544` | **`2,370.8 / 3.623`** | `1,577.3 / 5.446` | `10.02x` | **`1.50x`** | `85.0%` (`152.5 MiB/s`) |
| `k8v4` (`iters=5`) | `448.0` | `6,508.6 / 0.577` | **`716.9 / 5.242`** | `598.4 / 6.280` | `10.88x` | **`1.20x`** | `89.0%` (`154.7 MiB/s`) |
| `k4v4` (`iters=5`) | `268.0` | `3,788.5 / 0.593` | **`414.2 / 5.428`** | `383.7 / 5.859` | `9.87x` | **`1.08x`** | `89.1%` (`158.8 MiB/s`) |

- Cross-encoding `tcp fp16` vs `rdma k4v4` server-wire ratio = **`6.17x`** (vs `41.18x` client-reported in P1-B; `39.45x` in earlier `m2_roce_kv_*.json` run).
- Raw 25GbE `iperf3` TCP (`MTU 9000`, `0` retransmits) = **`15.97 Gbps` (1-stream) / `24.36 Gbps` (4-stream)** vs **`24.85 Gbps` RoCEv2 `ib_write_bw`**.
- Historical `m2_roce_kv_*.json` client medians (`fp16: 1,389.74 ms`, `k8v4: 606.15 ms`, `k4v4: 362.87 ms` vs `tcp fp16: 14,315.30 ms`) remain archived in `benchmarks/receipts/` solely for audit continuity and SHA-256 verification proof (`RLIMIT_MEMLOCK` fail-closed confirmed zero silent TCP fallback).

### 1.3 Real `Qwen/Qwen3-1.7B` KV-Codec Quality (`ΔPPL`) & Layer 0–1 Rescue

Measured on RTX 2080 Ti (`p1b_kv_codec_ppl_2080ti.json`, `p1b_bonus_2080ti.json`; primary unseen split `S_ctx=2048, S_eval=512`, **`n=511` evaluated tokens** — expect `±0.5–0.8 pt` sampling noise floor on small ΔPPL differences):

| Codec | Qwen3-32B 4K Size | PPL | `ΔPPL` (%) | KL Mean (nats) | Top-1 Agree | 128-Tok Greedy Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` (baseline) | `1024 MiB` | `9.3411` | `+0.00%` | `0.00000` | `100.00%` | `128/128` |
| **`k8v4` (`AffineK8V4`)** | **`448 MiB`** | **`9.3348`** | **`-0.07%`** (near-lossless) | **`0.00065`** | **`97.65%`** | **`128/128`** |
| `k4v4_L01_fp16` (`2/28` L K FP16, `~+10.7%` raw 4b KV bits) | — | — | **`+1.35%`** (**`11x` improvement**) | **`0.02480`** | **`93.35%`** | — |
| `k4v4_v_g32` (ablation) | `292 MiB` | `10.5093` | `+12.51%` | `0.19448` | `83.56%` | `35/128` |
| `k4_rot_only` (ablation) | — | `10.5021` | `+12.43%` (`83%` of `k4v4`) | `0.18955` | `84.15%` | `37/128` |
| `k4v4` (`RotatedK4V4` surrogate) | `268 MiB` | `10.7398` | **`+14.97%`** | `0.21804` | `83.76%` | `43/128` |

- Note on precision/attribution: `k4_rot_only` accounts for **`83%`** of `k4v4`'s ΔPPL (NOT `100%`), and `k4v4` uses a quadrature-converged Gaussian Lloyd-Max centroid surrogate (since upstream `RotatedLloydMax` lacks a checked-in centroid table). On the contaminated secondary split (`ctx3584_eval512`), `k4_rot_only` (`+17.44%`) exceeded `k4v4` (`+16.43%`).
- Keeping just **Layers 0–1 Keys in FP16** (`k4v4_L01_fp16`, `2/28` layers K in FP16 ≈ `+10.7%` raw 4-bit KV bits, scales excluded) cuts ΔPPL **`11x`** (`+14.97% -> +1.35%`) because Layer 0 raw keys exhibit heavy kurtosis (`191.02` vs `37.76` Layer 14).
- **Production default recommendation:** **`k8v4` (`AffineK8V4`, `448 MiB`, `2.29x` shrink, near-lossless `-0.07%` ΔPPL, `128/128` greedy match)**.

### 1.4 KV-Transfer vs Prefill Recomputation Crossover (`p1b_kv_transfer_vs_recompute.json`)

- **Ideal raw line-rate vs measured `mag-roce-kv` crossover:** Measured `Qwen3-1.7B` prefill starts at **`S=512`**. Under **ideal raw `ib_write_bw` (zero codec overhead, linearly extrapolated below `S=512`)**, `wire+OOB` `S*` is `14 / 9 / 8` tokens on RTX 2080 Ti (`2–3` tokens on T4). Under **measured end-to-end `mag-roce-kv` (`roce_mag_kv_slots8`)**, RTX 2080 Ti `wire+OOB` `S*` rises to **`40,172.6` (`fp16`) / `154.3` (`k8v4`) / `46.3` (`k4v4`)** tokens!
- **Measured `S=32768` RTX 2080 Ti:** `k8v4` wire `529.7 ms` vs `4,947.2 ms` FA-Turing prefill (**`9.34x`**). Note T4 `S=8192` hit `85°C` thermal throttle (`5,796.4 ms`); unthrottled fit gives `~19.8x`, not `43.6x`.
- **Non-monotonic cross-scale `S* = 4,725`:** Comparing `1.7B` prefill against `32B` `fp16` KV footprint is **not** a single monotonic crossover (transfer wins at `S=512`, loses across `S=1024–4096`, wins again at `S >= 8192`).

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

1. PCIe 3.0 x16 caps cold-expert streaming at a rock-steady **`13.2 GB/s`** — meaning even a 25% miss rate at `bs=1` adds `38.6 ms/tok` (~`25.9 tok/s` ceiling from H2D copy alone, before compute).
2. Attempting `cache_slots = 4096` (`24.0 GiB`) fails with `torch.OutOfMemoryError` on the 11 GiB RTX 2080 Ti (`8.00 GiB` allocation request, `0` bytes free).

---

## 3. Edge Economics: Arrow Lake CPU-Only vs Intel Arc Vulkan 1.4 (`p1b_arl_*.json`)

Measured on three Intel Core Ultra 5 235T Arrow Lake nodes (`30.1 GiB` usable RAM, Mesa `26.2.4` / Vulkan `1.4.354`) running **`Gemma-4-26B-A4B-Q3_K_L`** (`13 GiB` GGUF, `160` completion tokens/node) and **`qwen3-coder-30b-a3b:16k`** (`qwen35moe` 34.7B `Q4_K_M`, `20 GiB`). All Arrow Lake power metrics below are **Intel RAPL counters (`pkg` and platform `psys`), NOT external wall-meter readings**.

### 3.1 3-Node Scaling (`ollama-vulkan`, `3x` Reps) & Legacy `magnitude 0.3.43` Baseline

| Engine & Run | Active Nodes | Idle `pkg` / `psys` | Avg Load `pkg` / `psys` | Prefill (`pp`) | Decode (`tg`) | `pkg` Eff (`tok/s/W`) | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `magnitude 0.3.43` 1-node | `edge-node-1` | `10.55 W` / n/a | `16.15 W` *(pk `22.94`)* / n/a | `0.56 tok/s` *(cold)* | `3.28 tok/s` | `0.203` | Clean (`160` tok, `112.6s` cold pp) |
| `magnitude 0.3.43` 3-node | `edge-node-1..3` | `32.05 W` / n/a | `89.34 W` *(pk `113.94`)* / n/a | `0.58–3.12` | `1.05 agg` (`6.86 sum`)* | `0.012 agg`* | Failed (`1/3`): `i915` timeouts -> `VK_ERROR_DEVICE_LOST` |
| `ollama-vulkan` 1-node (`m3_clean`) | `edge-node-1` | `10.66 W` / n/a | `15.99 W` *(Rep 1 RAPL ramp)* | `126.92 tok/s` *(warm)* | `5.51 tok/s` | `0.3446` | Clean `160/160` tok (`29.58s`) |
| **`ollama-vulkan` 1-node (`3x` reps)** | `edge-node-1` | `10.93 / 32.43 W` *(cold)* | **`19.76 / 47.30 W`** *(steady med)* | `141.76 tok/s` *(warm)* | **`5.50 tok/s`** | `0.278` *(steady)* | **`3/3` clean** (`15.97–20.18 W pkg`) |
| **`ollama-vulkan` 3-node (`3x` reps)** | `edge-node-1..3` | `48.60 / 129.16 W` *(post-warmup RAPL)* | **`52.81 / 132.10 W`** *(med)* | `131.6–142.3 tok/s` | **`16.51 sum` (`16.09 sync-wall` med)** | **`0.3059`** | **`3/3` CLEAN (`480` tok in `29.84s`; `2.996x` sum / `2.926x` = `97.5%` wall eff)** |

*\*Footnote for `magnitude 0.3.43` 3-node failure row:* `6.86 sum = 2.422 + 4.442` (summing `edge-node-1`'s completed stream with `edge-node-2`'s aborted 25-token corrupted stop), and `1.05 agg = 185 total tokens / 176.553 s` (`0.012 agg = 1.05 / 89.34 W`).

- **Output consistency note:** `m3_arc_vulkan_swarm_clean.json` produced **coherent outputs across all 3 nodes (`714–725` chars)** — NOT bit-identical strings (`edge-node-2` returned `725` chars vs `714` on nodes 1 & 3).
- **Version & RAPL-ramp caveats:** `edge-node-2` ran Ollama `0.40.12` while nodes 1 & 3 ran `0.40.18` (`5.43–5.51 tok/s`, `<1.5%` spread). Rep 1 single-node `15.97–15.99 W pkg` caught a RAPL ramp from idle; steady-state Reps 2–3 read `19.76–20.18 W pkg / 47.30–47.94 W psys`.

### 3.2 CPU-Only vs Vulkan 1.4 on `edge-node-1` — Matched Whole-Run Windows

Cold idle baseline on `edge-node-1` (`p1b_arl_cpu_diag_followup.json` `.cold_idle`): **`10.93 W pkg / 32.43 W psys`**. Comparing **matched whole-run averaging windows** across both backends (`avg_*_w_all` for CPU `cpu_gemma4_sustained`; `sustained_640tok.power.avg_*_w` for Vulkan):

| Backend / Model | `tg_tok_s` (sust.) | Cold `pp` | Whole-Run `pkg` / `psys` | **Gross J/tok** (`pkg` / `psys`) | **Net-of-Idle J/tok** (`pkg` / `psys`) |
| --- | ---: | ---: | --- | --- | --- |
| **CPU-only** — `Gemma-4-26B` (`avg_*_w_all`) | **`13.51`** | **`43.86`** | `38.06 / 74.87 W` | **`2.82` / `5.54`** | **`2.01` / `3.14`** |
| **Vulkan 1.4** — `Gemma-4-26B` (`sustained_640tok`) | `5.41` | `31.59` | **`22.12 / 51.16 W`** | `4.09` / `9.46` | `2.07` / `3.46` |
| **Vulkan 1.4** — `qwen35moe` 34.7B (20 GiB, burst) | `4.78–5.29` | — | `21.47–21.67 / 50.98–51.18 W` | `4.06–4.53` / `9.64–10.71` | — |
| **CPU-only** — `qwen35moe` 34.7B (20 GiB) | **OOM kill (`n=1`)** | — | — | — | — |

**Key energy finding:** On **matched whole-run windows** against the receipt-backed `10.93 W pkg / 32.43 W psys` cold idle baseline, **CPU-only beats Vulkan 1.4 on BOTH gross (`2.82 / 5.54` vs `4.09 / 9.46 J/tok`) AND net-of-idle (`2.01 / 3.14` vs `2.07 / 3.46 J/tok`) energy!** *(Note: comparing CPU's second-half-only `steady_half2` = `43.78 / 82.45 W` against Vulkan's whole-run window would create an artifact flip `2.43 / 3.70 J/tok`, which is why matched windows are required. Separate burst `p1b_arl_cpu_vs_vulkan.json` Vulkan `5.49 tok/s` reads `9.61–9.91 psys J/tok` gross.)*
- **`n=1` caveats:** CPU-only OOM (`5,160.48 + 15,015.23 = 20,175.71 MiB` = **`5.04 + 14.66 = 19.70 GiB` binary**) occurred at `n=1` with 100% swap + resident runners; continuous batching (`conc=4` = `8.97 tok/s` vs `conc=1` `5.42`, `conc=2` `5.31`) is `n=1` with no CPU `conc=4` arm.

### 3.3 Controlled `magnitude 0.3.43` UMA Repro (`edge-node-3`, `p1b_mag_uma_experiments.json`)

The earlier hypothesis blaming `whole_bank_short = 1.37 GB` is **disproved** by controlled A/B/C testing (`n=1`/arm, collinear `form` & alloc size caveat):
- **`host.maxBytes = 16 GiB`** (`form=Some(Resident)`): `1` new `i915` fence timeout -> HTTP 500 `device_lost` (`VK_NOT_READY`).
- **`host.maxBytes = 14 GiB`** (`form=None`, larger shortfall, `device_allocated_bytes = 13,559,914,496 B` = `12.63 GiB` / `13.56 GB` SI): **`0` `i915` timeouts**, coherent output (`3.64 tok/s`).
- **`devices["vulkan:..."].maxBytes = 14 GiB`**: **silently stripped to `{}`** (`device_allocated_bytes = 14,928,351,232 B` = `13.90 GiB` / `14.93 GB` SI) -> `4` `i915` timeouts + silent `<pad>` Unicode corruption.

*(Note: `14 GiB` binary = `15.03 GB` SI, so the failing `14.93 GB` SI report sits just below `14 GiB` decimal equivalent.)*

### 3.4 Comparing Arrow Lake RAPL Power vs Turing Rated TDP
- **Pretrained LLM prefill (`Qwen3-1.7B`, `p0a_2080ti_3way.json` / `p0a_t4_3way.json`):** `FlashAttention-Turing` (`C_patched`) saves **`-2.34 GiB` (`-2,400.1 MiB`)** at `S=4096` vs `A_sdpa` (`MATH`) on both GPUs (`B_upstream` and `C_patched` tie at `3,500.73 MiB`, `0.00 MiB` fork delta). Speedups: `3.61x` 2080 Ti vs `A_sdpa` (`+0.77%` vs `B_upstream`); T4 `3.67x` vs `A_sdpa` (`+1.29%` vs `B_upstream`; T4 `S=8192`: `6.43x` replacing throttled `10.89x`).
- **Kernel `TFLOPS / Rated TDP-Watt` (kept separate from RAPL):** Tesla T4 (`70 W` TDP) achieves `0.262–0.288 TFLOPS/W` vs RTX 2080 Ti (`250 W` TDP) `0.195–0.217 TFLOPS/W`.

Charts: `charts/rocev2_kv_vs_recompute_crossover.png`, `charts/rocev2_kv_transfer_latency.png`, and `charts/tok_per_watt_crown.png`.
