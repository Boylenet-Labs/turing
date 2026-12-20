# Hardware Compatibility Matrix — Boylenet Turing

Every entry is strictly grounded in `README.md` and JSON receipts under `benchmarks/receipts/`. Hardware without live receipts in this repository is explicitly marked **UNTESTED**.

## Verified Silicon & Software Stacks

| Component | Exact Measured Specs / Versions | Status | Representative Receipts |
| --- | --- | :---: | --- |
| NVIDIA GeForce RTX 2080 Ti (`sm_75`) | `11,263.56 MiB` (`11.00 GiB`) VRAM, PyTorch `2.11.0+cu128`, CUDA `12.8`, PCIe 3.0 x16 offload tested | **VERIFIED** | `p0a_2080ti_3way.json`, `p0c_2080ti_crossover.json`, `p1a_*_2080ti.json`, `m1_qsa_2080ti.json`, `humming_fork4_2080ti.json` |
| NVIDIA Tesla T4 (`sm_75`) | `15,095.06 MiB` (`14.74 GiB`) VRAM, PCI `0x1EB810DE`, driver `595.112.07`, PyTorch `2.11.0+cu128`, CUDA `12.8` (CTranslate2 validation also tested CUDA `12.4` + `13.0`) | **VERIFIED (thermal/power caveats disclosed)** | `p0a_t4_3way.json`, `p0c_t4_crossover.json`, `p1a_*_t4.json`, `vllm_47549_t4_receipt.json`, `ctranslate2_2064_t4_receipt.json` |
| ConnectX-4 Lx 25GbE (`RoCEv2`) | `2x` & `4x` adapters; 2-pair aggregate synchronized common-window `ib_write_bw` (`49.705 Gbps` peak = `24.856 + 24.849 Gbps`, `99.41%` of 50G / `49.667 Gbps` median) & `mag-roce-kv-bench` (synthetic KV slabs) | **VERIFIED** | `p1b_rdma_sync_window.json`, `p1b_tcp_vs_rdma_equiv.json`, `ws3e_dual_pair_roce_uncontended.json` |
| Intel Arrow Lake Edge Nodes (1x & 3x) | `30.1 GiB` RAM, Intel Arc Vulkan 1.4 (`Ollama 0.40.18` on nodes 1 & 3, `0.40.12` on node 2), RAPL `pkg`/`psys` power telemetry | **VERIFIED** | `p1b_arl_3x_scaling.json`, `p1b_arl_cpu_vs_vulkan.json`, `p1b_arl_cpu_diag_followup.json`, `m3_arc_vulkan_swarm_clean.json` |
| CI Offline Verification | Python 3.12, `pytest`, `ruff`, Rust `cargo test` (`mag-roce-kv`) | **VERIFIED** | `.github/workflows/ci.yml` (`ubuntu-latest`) |

## Preserved `NO-GO`, `SKIPPED_*`, Thermal & Failure States

| Track / Hardware | Observed State | Receipt / Writeup |
| --- | :---: | --- |
| `FA-Turing` serving on Tesla T4 (`p1a_fa_turing_serve_t4.json`) | **NOT THERMAL-PURE** (`80-84°C`, dynamic SM clock drop `410.9-990.0 MHz` across 12 blocks; `SwPowerCap` on T4 runs) | `p1a_fa_turing_serve_t4.json` |
| `E2E Qwen3-1.7B` `S=8192` SDPA baseline | `SKIPPED_VRAM_SPILL` (RTX 2080 Ti), `SKIPPED_THERMAL` (Tesla T4) | `e2e_turing_llm_2080ti.json`, `e2e_turing_llm_t4.json` |
| `Humming sm_75` `MXFP4` | `NONFINITE_OUTPUT` | `humming_fork4_*.json` |
| `SageAttention` INT8 QK + FP16 PV on `sm_75` | **`NO-GO`** (`1.29x` kernel / `1.05-1.14x` LLM e2e ceiling) | `writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md` |
| `ExLlamaV3` `Config<128,true>` & `hgemm_f16acc` (RTX 2080 Ti & Tesla T4) | RTX 2080 Ti: `Config<64,true>` `7/72` wins, `Config<128,true>` `0/72` wins; Tesla T4: `71/72` losing in checked-in JSON | `p0c_2080ti_crossover.json`, `p0c_t4_crossover.json` |
| `vLLM 0.35.0` `fp8_e5m2` on `TRITON_ATTN` (`sm_75`) | Blocked (`TRITON_ATTN` lacks `sm_75` FP8; FlashInfer fell back without `flashinfer-cubin`/`nvcc`) | `p1a_vllm_serve_*.json` |
| Arrow Lake CPU-only on `20 GiB` MoE (`qwen35moe` 34.7B) | OOM-killed (`19.70 GiB` resident + swap); Vulkan ran at `4.78-5.29 tok/s` | `p1b_arl_cpu_vs_vulkan.json` |

## Untested Hardware (PRs Welcome)

| Platform / Component | Status | Notes |
| --- | :---: | --- |
| Other Turing SKUs (`RTX 2060/2070/2080`, `Quadro RTX`, `GTX 16xx`) | **UNTESTED** | No receipts checked in. |
| NVIDIA Pascal (`sm_61`), Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`) | **UNTESTED** | Kernels specifically target Turing `sm_75` limitations. |
| Non-ConnectX-4 Lx RDMA NICs (ConnectX-5/6/7, Intel E810, Broadcom) | **UNTESTED** | No `RoCEv2` receipts bundled for other NICs. |
