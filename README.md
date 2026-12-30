# Boylenet Turing

*Extending the useful life of Turing GPUs.*

[![CI](https://github.com/Boylenet-Labs/turing/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Boylenet-Labs/turing/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Turing (`sm_75`) CUDA kernels, 25GbE `RoCEv2` KV-cache transport, upstream PR patches, and honest `NO-GO` proofs — backed by live silicon receipts from Tesla T4, GeForce RTX 2080 Ti, and Intel Arrow Lake Arc Vulkan 1.4.**

No unverified numbers; synthetic KV slabs and fitted/extrapolated points are explicitly labeled alongside exact failure states (`MXFP4 NONFINITE_OUTPUT`, Triton 3.6 `CompilationError`, `OutOfResources` 98 KiB SMEM, `RLIMIT_MEMLOCK`, `SKIPPED_VRAM_SPILL`, `SKIPPED_THERMAL`, and `SageAttention NO-GO`). Results below are separated by workload class: **attention/GEMM kernels**, **synthetic 28-layer Transformers**, **pretrained models (`Qwen3-1.7B` / `Gemma-4-26B`)**, and **real serving engines (`vLLM`, `FreeToken`, `ExLlamaV3`, `Ollama`)**.

---

## Two-Minute Evaluation Path

```bash
# 1. Verify zero secrets, private IPs, host paths, or absolute symlinks
python3 .github/scripts/opsec_hygiene_check.py

# 2. Verify receipt integrity, syntax, chart references, and Rust transport tests
pytest -v tests/test_repo_integrity.py

# 3. Verify README/docs binary GiB math, hype hygiene, receipt recalculations, and pending-marker gates
pytest -v tests/test_readme_receipt_consistency.py

# 4. Regenerate all 9 publication charts directly from benchmarks/receipts/
python3 benchmarks/generate_charts.py

# 5. Run standalone Rust KV-slab codec & transport unit tests directly
cargo test --manifest-path transport/mag_roce_kv/Cargo.toml
```

---

## Measured Headline Results

### A. Pretrained Models & Real Serving Engines

| Workload Class / Track | Silicon | Key Measured Result | Baseline / Reference | Source Receipt |
| --- | --- | --- | --- | --- |
| **Pretrained LLM Prefill — `FlashAttention-Turing` 3-Way Attribution** (`Qwen/Qwen3-1.7B` FP16, 28L, `logits_to_keep=1`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti (`S=4096`):** upstream `ssiu` (`B_upstream`, `9ef98fc`) already gets **`3.58x`** (`3.5808x`, `12,045.0 pp tok/s`, **`3,500.73 MiB`**) vs `A_sdpa` (`3,363.8`, `5,900.79 MiB`; `1.0531x` vs `A_sdpa_eff`); Fork #1 (`C_patched`, `4558dc3`) achieves **`3.61x`** (`3.6082x`, `12,137.2 pp tok/s`, **`+0.77%` / `1.0077x`** vs `B_upstream`; `S=512` `C/B=0.963x`, `S=2K–16K` `+0.58%–0.88%`). **`-2.34 GiB` (`-2,400.1 MiB`) VRAM at `S=4096` is vs `A_sdpa` (`MATH`) — `B_upstream` and `C_patched` are identical (`3,500.73 MiB`, `0.00 MiB` fork delta).** Native `S=8192`: `10,934.9 pp tok/s`, **`3.62 GiB` (`3,710.8 MiB`)** (`e2e_turing_llm_2080ti.json`: `3,711.4 MiB`, `A_sdpa` = `SKIPPED_VRAM_SPILL`). **Tesla T4 (`residual_ge80c_or_throttled_after_rerun_count=0`, 76 throttled trials archived incl. fake `10.89x`; caveat: 19/23 accepted e2e prefill rows started `>66°C` up to `73°C`, 22/23 `SwPowerCap`):** `S=4096`: **`C/A=3.67x`** (`3.6716x`, `3,840.1 -> 1,045.9 ms`), **`C/A_eff=1.068x`**, **`C/B=1.013x`**, **`-2.34 GiB` vs `A_sdpa`** (`0.00 MiB` `C` vs `B`); `S=8192`: `A=14,863.5 ms -> C=2,310.8 ms` (**`C/A=6.43x`**, **`C/A_eff=1.115x`**, **`C/B=1.002x`**; `e2e_turing_llm_t4.json` retains `SKIPPED_THERMAL`); `S=16384`: **`C/A_eff=1.251x`**, `C/B=0.995x`. **Quality (both GPUs):** 3,123-tok PPL `30.9371 / 30.9371 / 30.9389 / 30.9388`, **`128/128` `C_vs_B` greedy parity**. **Decode bonus (`T_q=1`):** `A_sdpa_eff` `repeat_interleave` lifts T4 decode **`+9.9%–24.0%`** (`18.56–19.06` short / `15.60` `S=4096` vs `16.67–16.95` / `12.70` `A_sdpa`). **Correctness fix (both GPUs):** `0/6 -> 6/6` CUDAGraph mutation tracking, stream `7 -> 45` data-race fix, **`2/7 -> 7/7` guards** (upstream already passed `fwd_causal_sq_gt_sk_nan_poison` & `fwd_cpu_tensor`; Fork #1 fixes `hd=256`, non-contig, `fp32`, `bf16`, `fp16 lse`), `20 -> 0` repeat `cudaFuncSetAttribute`. | PyTorch `2.11.0` SDPA (`A_sdpa` MATH / `A_sdpa_eff` EFFICIENT_ATTENTION) + upstream `ssiu` (`9ef98fc`) | [`p0a_2080ti_3way.json`](benchmarks/receipts/p0a_2080ti_3way.json), [`p0a_t4_3way.json`](benchmarks/receipts/p0a_t4_3way.json), [`p0a_cudagraph_and_guards.json`](benchmarks/receipts/p0a_cudagraph_and_guards.json), [`ptxas_compare.json`](benchmarks/receipts/ptxas_compare.json), [`e2e_turing_llm_2080ti.json`](benchmarks/receipts/e2e_turing_llm_2080ti.json), [`e2e_turing_llm_t4.json`](benchmarks/receipts/e2e_turing_llm_t4.json) |
| **Real Serving — 4-Engine Matrix (`Qwen3-1.7B`, `in=512, c=1..8`; `out=128` 2080 Ti / `out=64` T4)** | RTX 2080 Ti / Tesla T4 | **`FreeToken` (`fix/sm75-extend-tile-smem`, `c50c63e`):** upstream `7406070` & `c1574b3` both CRASH (`OutOfResources: 98304 > 65536 B SMEM`); isolated 2-file fix serves cleanly at **`582.5` out tok/s** (2080 Ti, `8.49 GiB`) / **`181.3`** (T4, `11.37 GiB`, `<=75°C`). **`vLLM 0.35.0` (`TRITON_ATTN`):** `fp16_auto` **`503.5`** (2080 Ti, `8.64 GiB`) / **`156.8`** (T4, `11.64 GiB`, `<=78°C`); `fp8_e5m2` blocked on `TRITON_ATTN` (`sm_75`; FlashInfer fell back to Triton due to missing `flashinfer-cubin`/`nvcc`). **`ExLlamaV3` (`4.01/6.01 bpw` EXL3; receipt `exllamav3_version="unknown"`):** `upstream` `497.7`/`229.2`, `fork2 default` `496.1`/`227.5`, **`fork2 f16acc=1` `529.1`/`230.8` out tok/s** (`c=2,4` slightly slower; opt-in `96<=M<=128` gate shouldn't fire on `c=8` decode) at **`2.71 GiB` (2080 Ti) / `2.47 GiB` (T4)** (`PPL=11.162 / 11.1596`, identical across variants). **`FA-Turing` (`StaticCache` + `FORCED28`):** `FORCED28` 28-layer CUDAGraph prefill `tracks_input_mutation`: `B_upstream` **`0/4`** vs `C_patched` **`4/4`** on **BOTH GPUs** (`13,224.8` / `3,433.1 pp tok/s`); async stream isolation `B_upstream` `FAIL` (`NaN`/`30.89`) vs `C_patched` `PASS` (`0.0`); `StaticCache` CUDAGraph `c=8` decode **`4.43x`** on 2080 Ti (`122.2 -> 541.2` out tok/s, `4.72 GiB`; `B_upstream`: `541.8`) / **`1.72x`** on T4 (`94.9 -> 163.0` out tok/s, **`4.59 GiB` / `4,697 MiB`**, eager was `4.20 GiB`; `100%` exact token parity). **T4 `FA-Turing` thermal disclosure:** despite NVML `SwThermalSlowdown` staying clear, **12 telemetry blocks reached `80–84°C` with dynamic SM clock drop (`410.9–990.0 MHz` across all 12 blocks; `604–745 MHz` on `c=8` decode, e.g., `C_patched c=8` at `83°C / 617.3 MHz` vs `B_upstream` at `80°C / 745.4 MHz`, explaining `163.0` vs `176.4 tok/s`)** — do not treat T4 `FA-Turing` serving as thermal-pure. | Same-model serving baselines (`c=1,2,4,8`; all T4 runs show `SwPowerCap` `0x04`) | [`p1a_freetoken_serve_2080ti.json`](benchmarks/receipts/p1a_freetoken_serve_2080ti.json), [`p1a_freetoken_serve_t4.json`](benchmarks/receipts/p1a_freetoken_serve_t4.json), [`p1a_vllm_serve_2080ti.json`](benchmarks/receipts/p1a_vllm_serve_2080ti.json), [`p1a_vllm_serve_t4.json`](benchmarks/receipts/p1a_vllm_serve_t4.json), [`p1a_exllamav3_serve_2080ti.json`](benchmarks/receipts/p1a_exllamav3_serve_2080ti.json), [`p1a_exllamav3_serve_t4.json`](benchmarks/receipts/p1a_exllamav3_serve_t4.json), [`p1a_fa_turing_serve_2080ti.json`](benchmarks/receipts/p1a_fa_turing_serve_2080ti.json), [`p1a_fa_turing_serve_t4.json`](benchmarks/receipts/p1a_fa_turing_serve_t4.json) |
| **Edge Pretrained MoE Serving — Arrow Lake Intel Arc Vulkan 1.4 vs CPU-Only** (`Gemma-4-26B-A4B-Q3_K_L`, 13 GiB GGUF) | 1x & 3x Arrow Lake Edge Nodes (30.1 GiB RAM) | **3-node Vulkan 1.4 (`3/3` clean, `3x` reps):** **`16.51 tok/s` summed** (`2.996x` = `99.9%` sum-scaling) / **`16.09 tok/s` sync-wall median** (`2.926x` = `97.5%`, `15.96` in `m3_arc_vulkan_swarm_clean.json`) at steady **`52.81 W` RAPL `pkg` / `132.10 W` RAPL `psys`**. **CPU-only `OLLAMA_VULKAN=0` wins RAM-fitting throughput AND matched-window energy:** `14.27` burst / `13.51` sustained tok/s (`2.50–2.60x` faster decode, `1.39x` faster cold prefill `43.86 vs 31.59`). Matched whole-run sustained windows (`cold_idle = 10.93 W pkg / 32.43 W psys` from `p1b_arl_cpu_diag_followup.json`): **CPU (`avg_*_w_all = 38.06 / 74.87 W`)** achieves **`2.82 / 5.54` gross** and **`2.01 / 3.14` net J/tok (`pkg/psys`)**, beating **Vulkan (`22.12 / 51.16 W`, `5.41 tok/s`)** at **`4.09 / 9.46` gross** and **`2.07 / 3.46` net J/tok** *(mixing CPU `steady_half2 = 43.78/82.45 W` against Vulkan's whole-run window would create an artifact flip `2.43/3.70`)*! **Vulkan fits 20 GiB MoE (`qwen35moe` 34.7B `Q4_K_M`, `4.78–5.29 tok/s`)** where CPU-only (`n=1`, 100% swap + resident runners) OOM-killed attempting **`5.04 + 14.66 = 19.70 GiB` (`20,175.7 MiB`)** RAM. Power is **RAPL `psys` platform power**, not external wall meter; Rep 1 `15.97–15.99 W pkg` reflects RAPL ramp (Reps 2–3 steady = `19.76–20.18 W pkg / 47.30–47.94 W psys`). Mixed Ollama versions (`edge-node-2`: `0.40.12`, nodes 1 & 3: `0.40.18`, `<1.5%` spread). | `magnitude 0.3.43` (`0.56 pp / 3.28 tg`, `i915` timeouts; `edge-node-3` A/B/C: `host.maxBytes=14 GiB` `n=1` avoids hang) | [`p1b_arl_3x_scaling.json`](benchmarks/receipts/p1b_arl_3x_scaling.json), [`p1b_arl_cpu_vs_vulkan.json`](benchmarks/receipts/p1b_arl_cpu_vs_vulkan.json), [`p1b_arl_cpu_diag_followup.json`](benchmarks/receipts/p1b_arl_cpu_diag_followup.json), [`p1b_arl_sustained_batching.json`](benchmarks/receipts/p1b_arl_sustained_batching.json), [`p1b_mag_uma_experiments.json`](benchmarks/receipts/p1b_mag_uma_experiments.json), [`m3_arc_vulkan_swarm_clean.json`](benchmarks/receipts/m3_arc_vulkan_swarm_clean.json) |
| **Pretrained KV-Codec Quality (`ΔPPL`)** (`Qwen/Qwen3-1.7B` FP16, `S_ctx=2048, S_eval=512`, **`n=511` tokens**) | RTX 2080 Ti | **`k8v4` (`AffineK8V4`, `448 MiB`, `2.29x`):** **`-0.07%` ΔPPL** (near-lossless, `KL=0.00065` nats, `128/128` greedy match; note `±0.5–0.8 pt` noise floor at `n=511`). **`k4v4` (`RotatedK4V4`, `268 MiB`, `3.82x`):** **`+14.97%` ΔPPL** (`43/128` greedy, `k4_rot_only = 83%` of ΔPPL; NOT 100%). **Layer 0–1 rescue (`k4v4_L01_fp16`, 2/28 L K in FP16 ≈ `+10.7%` raw 4-bit KV bits, scales excluded):** **`+1.35%` ΔPPL** (**`11x` improvement** over `+14.97%`, `93.35%` top-1). | FP16 baseline (`PPL=9.3411`) | [`p1b_kv_codec_ppl_2080ti.json`](benchmarks/receipts/p1b_kv_codec_ppl_2080ti.json), [`p1b_bonus_2080ti.json`](benchmarks/receipts/p1b_bonus_2080ti.json) |

### B. Synthetic Transformers, Isolated Kernels & Microbenchmarks

| Workload Class / Track | Silicon | Key Measured Result | Baseline / Reference | Source Receipt |
| --- | --- | --- | --- | --- |
| **Synthetic 28L Transformer — `qsa_sm75_tc`** (`D=256`, `RMSNorm + QKV/O + SwiGLU`, non-pretrained weights) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti:** **`7.09x`** whole-model (`S=4096`: `1,564 -> 11,080 pp tok/s`, attn share `89.8% -> 22.5%`); **Tesla T4:** **`7.54x`** (`S=2048`: `132.4 -> 997.5 pp tok/s`, attn share `94.7% -> 32.1%`) | Triton 3.6 `tl.dot` in synthetic 28L Transformer | [`e2e_turing_llm_2080ti.json`](benchmarks/receipts/e2e_turing_llm_2080ti.json), [`e2e_turing_llm_t4.json`](benchmarks/receipts/e2e_turing_llm_t4.json) |
| **Kernel — `qsa_sm75_tc` (`M1`)** (`m16n8k8` inline-PTX sparse QSA, `hd=256`) | Tesla T4 / RTX 2080 Ti | **T4:** **`52.12x`** FP16 (`0.427 ms`, `20.16 TF`), **`24.43x`** K8V5 (`2.951 ms`, `10.84 TF`), **`52/52` PASS**; **2080 Ti:** **`40.16x`** K8V5 (`0.359 ms`, `23.95 TF`), **`48.78 TFLOPS`** FP16 (`0.704 ms`, `30.20x`), **`52/52` PASS** | Triton 3.6 `tl.dot` (`0.26–0.73` T4 / `0.60–1.62` 2080 Ti TF) | [`m1_qsa_t4.json`](benchmarks/receipts/m1_qsa_t4.json), [`m1_qsa_2080ti.json`](benchmarks/receipts/m1_qsa_2080ti.json) |
| **Kernel — `FlashAttention-Turing` 54-Shape Attribution** (`D=64/96/128`) | RTX 2080 Ti / Tesla T4 | **54 kernel shapes (both GPUs, T4 `residual_hot=0`):** RTX 2080 Ti `C/B`: `D=64` `1.01x–1.78x` (**med `1.0293x`**, bimodal `B` latency `-43.87%` at `B=1,S=512,D=64` noncausal), `D=96` `1.01x–1.57x` (**med `1.0508x`**), `D=128` `0.90x–1.22x` (**med `1.0292x`**). T4 `C/B` (all 18/D): `D=64` **med `1.0324x`**, `D=96` **med `1.0739x`**, `D=128` **med `1.0418x`** (`B=1` causal highlights: `D=96 S=512` `1.249x`, `D=128 S=4096` `1.062x`). Tiny dispatch (`S=64,D=64`): `1.97x` 2080 Ti (`64.6 -> 32.7 µs`), `1.40x` T4 (`76.2 -> 54.4 µs`). | Upstream `ssiu` (`9ef98fc`) — *note: missing upstream LICENSE & PR #27 `hd=256` clash* | [`p0a_2080ti_3way.json`](benchmarks/receipts/p0a_2080ti_3way.json), [`p0a_t4_3way.json`](benchmarks/receipts/p0a_t4_3way.json), [`fa_turing_fork_2080ti.json`](benchmarks/receipts/fa_turing_fork_2080ti.json), [`fa_turing_fork_t4.json`](benchmarks/receipts/fa_turing_fork_t4.json) |
| **Kernel — `ExLlamaV3 fa75` & `hgemm_f16acc` 72-Shape Crossover (`9dfc771`)** | Tesla T4 / RTX 2080 Ti | **`fa75`:** **`15.43x`** T4 (`12.81 TF`), **`13.81x`** / **`47.84 TF`** 2080 Ti. **`hgemm_f16acc` (72 shapes):** **`7/72` wins on RTX 2080 Ti** (`Config<64,true>`: **6/7** in `M=96–128, N=4096` at `1.26–1.36x`, driven by a **cuBLAS dip** at `N=4096, K=11008`: `fp16acc 33.31 -> 23.61 -> 30.92 TF`; 7th is isolated `(1,4096,4096)` at `1.064x` vs `ext.hgemm`; `Config<64>` is **SMEM-limited**, not reg-limited; `Config<128,true>` rejected **`0/72` wins**). **Tesla T4:** **`71/72` losing in checked-in JSON** (1 swept win at `(4096,11008,4096)` where cuBLAS drops to **`5.71 TF`** recomputed from `64.72 ms`; control `(4096,4096,4096)`: `13.999 / 14.001 / 15.072 TF`). Opt-in **`EXL3_HGEMM_F16ACC=1` gated strictly `batch==1 && 96 <= M <= 128 && blocks*2 >= sms && blocks <= sms`**. | PyTorch `2.11.0` SDPA / `cuBLAS` FP32 & FP16 acc | [`fa75_t4.json`](benchmarks/receipts/fa75_t4.json), [`fa75_2080ti.json`](benchmarks/receipts/fa75_2080ti.json), [`p0c_2080ti_crossover.json`](benchmarks/receipts/p0c_2080ti_crossover.json), [`p0c_t4_crossover.json`](benchmarks/receipts/p0c_t4_crossover.json), [`p0c_occupancy_ptxas.json`](benchmarks/receipts/p0c_occupancy_ptxas.json) |
| **Kernel — `Humming sm_75` Precision Ladder** (`m8n8k32` / `m8n8k16` / `m16n8k8`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti:** `W4A4 gs=0: 155.86 TOPS` (`2.51x` @ `M=2048`), `W4A4 gs=128: 137.34`, `W4A8: 126.69`, `W8A8: 116.65`. **Tesla T4:** **`W4A4: 54.21 TOPS` peak (`M=512`) / `48.16 TOPS` (`2.46x` vs FP16 @ `M=2048`)**, `W8A8: 37.87` (`M=2048`, `40.68` @ `M=512`), `W4A8: 36.50` (`M=2048`, `46.19` @ `M=512`), `MoE W4A16: 14.16` (`M=512`; `13.85` in baseline patch run). *(Fork PR test notes cite `1,869` CPU-stubbed vs `1,655` earlier T4; test logs not bundled in `benchmarks/receipts/`.)* Cubin patch off regresses decode `-14.5%` to `-95.5%`. | `cuBLAS FP16` (`19.60–26.22` T4 / `62.08` 2080 Ti TOPS); `MXFP4` `NONFINITE` | [`humming_fork4_2080ti.json`](benchmarks/receipts/humming_fork4_2080ti.json), [`humming_fork4_t4_full.json`](benchmarks/receipts/humming_fork4_t4_full.json) |
| **Roofline Audit — `SageAttention` INT8 QK + FP16 PV** (`eed55af`) | Tesla T4 (static roofline) | **`NO-GO`**: **`1.29x`** kernel ceiling (`hd=128`), **`1.05x–1.14x`** LLM e2e prefill ceiling | FP16 FlashAttention (`8.86 vs 6.89 ps·N²`) | [`writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md`](writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md) |
| **PCIe 3.0 x16 Offload — `FreeToken-SM75`** (`qwen3.5-35B` BF16 experts) | RTX 2080 Ti | **`13.2 GB/s`** sustained H2D copy (`0.965 ms/layer` @ 25% miss, `3.819 ms/layer` @ 100% miss) | `bs=1..32`, `cache_slots=256` (`1.5 GiB`) | [`freetoken_offload_2080ti.txt`](benchmarks/receipts/freetoken_offload_2080ti.txt) |
| **Fabric & Transport — Sync-Window Dual-Pair 25GbE `RoCEv2` + `MAGKV01`** (synthetic KV slabs) | 2x & 4x ConnectX-4 Lx 25GbE | **Synchronized common-window `ib_write_bw` (CW≈9.25s, clean skew `<=0.06 ms`, all rounds `<=0.54 ms`):** **`49.705 Gbps` peak (`99.41%` of 50G) / `49.667 Gbps` median (`99.33%`)** (`24.856 + 24.849 Gbps` in r0); CRC32C `bd_roce_kv_xfer` CW HW median **`17.93 Gbps`** (app duty-cycled `15.58 Gbps`). **Apples-to-apples server wire RDMA/TCP (`mag-roce-kv-bench`):** `fp16` **`1.50x`**, `k8v4` **`1.20x`**, `k4v4` **`1.08x`** *(client-reported `39.45x` / `41.18x` compares `tcp fp16` vs `rdma k4v4` with double-SHA-256 timer artifact on Broadwell `no_sha_ni`: `152.5–158.8 MiB/s`, `85%–89%` of elapsed time!)*. Raw 25GbE `iperf3` TCP `15.97` (1-str) / `24.36 Gbps` (4-str). **Crossover `S*` (`wire+OOB`):** ideal raw `ib_write_bw` (zero codec overhead, linearly extrapolated below measured `S=512`) = **`14 / 9 / 8` tok** (2080 Ti) & **`2–3` tok** (T4), vs measured end-to-end **`mag-roce-kv` (`roce_mag_kv_slots8`)** = **`40,172.6 / 154.3 / 46.3` tok** (2080 Ti); cross-scale `S*=4,725` is non-monotonic. | Superseded unaligned `ws3e` r3 sender: `24.319 + 22.179 = 46.498 Gbps` | [`p1b_rdma_sync_window.json`](benchmarks/receipts/p1b_rdma_sync_window.json), [`p1b_tcp_vs_rdma_equiv.json`](benchmarks/receipts/p1b_tcp_vs_rdma_equiv.json), [`p1b_kv_transfer_vs_recompute.json`](benchmarks/receipts/p1b_kv_transfer_vs_recompute.json), [`m2_roce_kv_k4v4.json`](benchmarks/receipts/m2_roce_kv_k4v4.json), [`ws3e_dual_pair_roce_uncontended.json`](benchmarks/receipts/ws3e_dual_pair_roce_uncontended.json) |
| **Dual-Turing Upstream Validations** (`vLLM #47549 / FlashInfer 0.7.7`, `CTranslate2 #2064`) | Tesla T4 | **`FlashInfer 0.7.7` T4:** **`59/59 PASS`** (FP16/FP8 paged prefill+decode, `hd=256`; `e5m2` `1.07–1.10x` vs FP16, `e4m3fn` `2.78–5.41x`); **`CTranslate2` `4.7/4.8/4.9.4`:** **`54/54 PASS`** on T4 (`6/6` positive controls) | Upstream SM75 regression checks (`CUDA 12.4` + `12.8` + `13.0`) | [`vllm_47549_t4_receipt.json`](benchmarks/receipts/vllm_47549_t4_receipt.json), [`ctranslate2_2064_t4_receipt.json`](benchmarks/receipts/ctranslate2_2064_t4_receipt.json) |

---

## Claims & Hardware-Environment Crossover Matrix

Performance claims in this repository are **shape-, dtype-, workload-, and hardware-environment-specific**. Synthetic KV slabs and analytical/fitted models are separated from pretrained LLM and real serving-engine measurements; all headline claims resolve to strict RFC 8259 finite JSON receipts under `benchmarks/receipts/`.

### Hardware & Environment Matrix (Measured Receipt Metadata)

| Environment | Compute / Interconnect | Total Memory / VRAM | Software Stack | Primary Receipt Schemas / Scope |
| --- | --- | ---: | --- | --- |
| **Workstation Turing (`RTX 2080 Ti`)** | `sm_75`, `68` SMs, PCIe 3.0 x16 | `11,263.6 MiB` (`11.00 GiB`) | PyTorch `2.11.0+cu128` / `CUDA 12.8` (`p0a`, `p0c`, `p1a_exllamav3`, `p1a_fa_turing`); `2.14.0+cu130` / `CUDA 13.0` (`p1a_vllm_serve`); unrecorded in `p1a_freetoken_serve` | `p0a_2080ti_3way.json`, `p0c_crossover_v1`, `p1a_*_2080ti.json` |
| **Server Turing (`Tesla T4`)** | `sm_75`, `40` SMs, passive cooling | `15,095.1 MiB` (`14.74 GiB`) | PyTorch `2.11.0+cu128` / `CUDA 12.8` (`p0a`, `p0c`, `p1a_exllamav3`, `p1a_fa_turing`); `2.14.0+cu130` / `CUDA 13.0` (`p1a_vllm_serve`); unrecorded in `p1a_freetoken_serve` | `p0a_t4_3way.json`, `p0c_crossover_v1`, `p1a_*_t4.json` *(note `SwPowerCap` / `SwThermalSlowdown` in `p0a_t4_3way.json` & `FA-Turing` `80–84°C` disclosures)* |
| **Edge Arrow Lake (`Core Ultra 5 235T`)** | `14C/14T`, Intel Graphics (`ARL`) | `30 GiB` unified RAM | Mesa `26.2.4`, Vulkan `1.4.354`, Ollama `0.40.12`/`0.40.18` | `boylenet.m3.arc_vulkan_3node_clean.v2`, `bd.p1b.arl_cpu_vs_vulkan.v1` |
| **25GbE Fabric (`ConnectX-4 Lx`)** | `2x` & `4x` 25GbE `RoCEv2` + `MAGKV01` | Host-pinned KV slabs | `ib_write_bw`, `mag-roce-kv-bench` (CRC32C) | `bd.p1b.rdma_sync_common_window.v2`, `bd.p1b.kv_transfer_vs_recompute.v1` |

### Claims & Crossover Matrix

| Claim Area | Regime / Crossover Boundary | Below / Outside Crossover | At / Above Crossover (or Validated Regime) | Source Receipt |
| --- | --- | --- | --- | --- |
| **`FA-Turing` Prefill (`Qwen3-1.7B` FP16)** | Sequence length `S=512..16384` vs `A_sdpa` (`MATH`) & `B_upstream` (`9ef98fc`) | Short `S=512` on 2080 Ti: `C/B=0.963x` (overhead-sensitive) | `S=4096`: `C/A=3.61x` (2080 Ti) / `3.67x` (T4), `C/B=1.0077x` / `1.013x`; `S=8192` T4: `C/A=6.43x`; **`128/128` `C_vs_B`** greedy parity *(note `p0a_t4_3way.json` records `48/128` `C_vs_A` on one decode case vs `128/128` `C_vs_B`)* | `p0a_2080ti_3way.json`, `p0a_t4_3way.json` |
| **`ExLlamaV3 hgemm_f16acc` (72 shapes, `9dfc771`)** | `batch==1 && 96 <= M <= 128 && blocks*2 >= sms && blocks <= sms` | T4: `Config<64,true>` `71/72` losing (`1` win at `(4096,11008,4096)` on cuBLAS dip); `Config<128,true>` `1/72` wins on T4 at `(4096,11008,4096)` (`10.357 TF`, **`1.8148–1.8151x`** vs all three baselines) and **`0/72` wins on RTX 2080 Ti** (rejected) | 2080 Ti: `7/72` wins (`Config<64,true>`: `6/72` in `M=96–128, N=4096` + `(1,4096,4096)`); opt-in `EXL3_HGEMM_F16ACC=1` | `p0c_2080ti_crossover.json`, `p0c_t4_crossover.json` |
| **25GbE `RoCEv2` KV Transfer vs Recompute (`S*`, `wire+OOB`, `fp16 / k8v4 / k4v4`)** | `Qwen3-1.7B` same-scale crossover `S*` tokens *(ideal `ib_write_bw` omits codec overhead & extrapolates below `S=512`)* | Below `S*`: local prefill recompute beats transfer | Above `S*`: transfer wins — 2080 Ti `FA-Turing`: ideal `13.7 / 8.7 / 7.9` tok vs `mag-roce-kv` (`slots=8`) `40,172.6` *(extrapolated beyond the measured `32,768` max)* `/ 154.3 / 46.3` tok; T4 `FA-Turing` unthrottled fit: ideal `2.3 / 2.1 / 2.0` tok vs `mag-roce-kv` `17.2 / 7.8 / 7.0` tok | `p1b_kv_transfer_vs_recompute.json` |
| **Arrow Lake MoE Serving (Vulkan 1.4 vs CPU-only)** | Model RAM footprint vs `30 GiB` unified system memory | Fits in RAM (`Gemma-4-26B-A4B-Q3_K_L`, `13 GiB` GGUF): CPU-only wins throughput (`13.51` vs `5.41` tok/s) & matched-window net energy (`2.01 / 3.14` vs `2.07 / 3.46` J/tok `pkg/psys`) | Exceeds RAM headroom (`qwen35moe` 34.7B `Q4_K_M`, `20 GiB`): Vulkan serves (`4.78–5.29` tok/s) where CPU-only (`n=1`) terminated with `signal: killed` *(OOM causation unconfirmed in `p1b_arl_cpu_diag_followup.json`)* | `p1b_arl_cpu_vs_vulkan.json`, `p1b_arl_cpu_diag_followup.json`, `p1b_arl_sustained_batching.json` |
| **Receipt Verification Contract** | Strict RFC 8259 finite JSON + automated README arithmetic checks | Reject `NaN`/`Infinity`, hype terms, non-binary `MiB -> GiB` math, and stale pending markers | Verified via `tests/test_repo_integrity.py`, `tests/test_readme_receipt_consistency.py`, and `.github/scripts/opsec_hygiene_check.py` | `benchmarks/receipts/*.json` |

---

## Visual Benchmarks

![P0-A 3-way attribution: upstream ssiu vs patched fork vs SDPA](charts/fa_turing_3way_attribution.png)

![ExLlamaV3 hgemm_f16acc M=1..4096 crossover and Config<128,true> rejection](charts/exl3_hgemm_m_crossover.png)

![25GbE RoCEv2 KV transfer vs prefill recomputation and KV-codec ΔPPL rescue](charts/rocev2_kv_vs_recompute_crossover.png)

![ExLlamaV3 fa75 vs PyTorch 2.11 SDPA on Turing](charts/fa75_vs_sdpa_turing.png)

![qsa_sm75_tc (M1) vs Triton 3.6 scalar-FMA baseline](charts/m1_qsa_tc_vs_triton36.png)

![Humming sm_75 precision ladder and cubin patch regression](charts/humming_sm75_precision_ladder.png)

![SageAttention sm_75 Amdahl roofline NO-GO proof](charts/sage_attention_amdahl_roofline.png)

![Heterogeneous silicon efficiency: Arrow Lake RAPL pkg/psys gross & net-of-idle vs Turing TDP](charts/tok_per_watt_crown.png)

![25GbE RoCEv2 KV-slab server-wire vs client double-SHA latency and 49.7 Gbps sync window](charts/rocev2_kv_transfer_latency.png)

---

## Upstream Giveback Forks & Readiness Triage (`mcboyle/*`)

Triage grades follow our cross-family upstream-readiness review (no external PRs opened yet):

| Repository Fork | Branch | Commit | Upstream | Triage | Key Turing (`sm_75`) Contribution | PR Draft |
| --- | --- | --- | --- | :---: | --- | --- |
| [`mcboyle/cubecl`](https://github.com/mcboyle/cubecl/tree/fix/sm75-flex32-typed-ext-codegen) | `fix/sm75-flex32-typed-ext-codegen` | `97f37c5` | `tracel-ai/cubecl` | **`MERGE_READY`** *(nits)* | 7 prod lines fixing `flex32` typed-ext codegen (`Refs #2305`); RED->GREEN tests + `fmt`/`clippy`/`rustdoc` clean | — |
| [`mcboyle/magnitude`](https://github.com/mcboyle/magnitude/tree/feat/turing-sm75-layer1) | `feat/turing-sm75-layer1` | `0d44acf` | `magnitudedev/magnitude` | **`TWEAK_FIRST`** | Layer-1 `seismic-cuda` PTX emission (`2x m16n8k8`, soft BF16 + NaN preserve), rebased on `00fe9be` + `.changeset`; needs human summary + `ptxas`/T4 check | [`patches/magnitude.md`](patches/magnitude.md) |
| [`mcboyle/exllamav3`](https://github.com/mcboyle/exllamav3/tree/fix/turing-sm75-f16acc-dp4a-smem) | `fix/turing-sm75-f16acc-dp4a-smem` | `9dfc771` | `turboderp-org/exllamav3` | **`SPLIT_PR`** | Device-aware `dp4a` SMEM cap (`63 KiB`), `INT8_GEMV_MODE` `cc >= 8.0` guard, opt-in `EXL3_HGEMM_F16ACC=1` (`96 <= M <= 128`); split `dp4a`+`config.py` onto `dev` | [`patches/exllamav3.md`](patches/exllamav3.md) |
| [`mcboyle/humming`](https://github.com/mcboyle/humming/tree/fix/sm75-w4a4-smem-wsl2-lcuda) | `fix/sm75-w4a4-smem-wsl2-lcuda` | `e78ec9e` | `vllm-project/humming` | **`SPLIT_PR`** | 64 KiB SMEM budget (`W4A4` `155.86 TOPS` 2080 Ti / `54.21 TOPS` T4 peak) + WSL2 `-l:libcuda.so.1`; split WSL2 link fix from SM75 heuristics | [`patches/humming.md`](patches/humming.md) |
| [`mcboyle/FreeToken`](https://github.com/mcboyle/FreeToken/tree/fix/sm75-extend-tile-smem) | `fix/sm75-extend-tile-smem` *(+ `feat/sm75-qsa-tensor-core-backend`)* | `c50c63e` *(+ `439be9a`)* | `FlashML-org/FreeToken` | **`SPLIT_PR`** | Isolated 2-file extend-tile SMEM fix (`+23/-3`, fixes `98304 > 65536 B` crash: **`582.5` / `181.3` out tok/s** on 2080 Ti / T4, `5F->18P` RED->GREEN); keep `qsa_sm75_tc` backend (`c1574b3`/`439be9a`) as separate issue per Roadmap `#79` | [`patches/freetoken.md`](patches/freetoken.md) |
| [`mcboyle/flash-attention-turing`](https://github.com/mcboyle/flash-attention-turing/tree/fix/sm75-stream-smem-guards-perf) | `fix/sm75-stream-smem-guards-perf` | `4558dc3` | `ssiu/flash-attention-turing` | **`SPLIT_PR`** *(blocked)* | Stream propagation (`0/6 -> 6/6` CUDAGraph), exact SMEM (`32 KiB` `hd=64`), cached attrs, guards, `exp2f`; blocked on upstream missing `LICENSE` & PR `#27` `hd=256` clash | [`patches/flash_attention_turing.md`](patches/flash_attention_turing.md) |

Validation report drafts: **`vLLM` (`#55380`/`#47549`, `#43577`/`#43576`)** and **`CTranslate2` (`#2064`)** are graded **`TWEAK_FIRST`** prior to external posting.

---

## PR #2 Status

All Marathon V2 tracks (`P0-A` 3-way dual-GPU with `residual_ge80c_or_throttled_after_rerun_count=0` and pre-temp/`SwPowerCap` caveats disclosed, `P0-C` 72-shape crossover, `P1-A` 4-engine real serving dual-GPU — 2080 Ti thermal-pure; T4 `FreeToken`/`vLLM`/`ExLlamaV3` `<=78°C` `SwPowerCap`-only, `FA-Turing` T4 `80–84°C` clock-drop caveat disclosed, `P1-B` Arrow Lake CPU-vs-Vulkan & 25GbE `RoCEv2` sync-window + `ΔPPL`, and `P1-C` / cross-family audit remediations) are **COMPLETE** and backed by strict RFC 8259 JSON receipts in `benchmarks/receipts/`. Zero `PENDING_` slots remain.

---

## Repository Map

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Turing `sm_75` microarchitectural constraints, MMA matrix, PCIe 3.0 / 25GbE ceilings, and placement rules.
- [`analyzers/sm75_32k_dual_regime.py`](analyzers/sm75_32k_dual_regime.py) & [`tests/test_sm75_32k_dual_regime.py`](tests/test_sm75_32k_dual_regime.py) — Standalone pure-stdlib Turing `sm_75` 64 KiB SMEM/register occupancy calculator, exhaustive 32-lane XOR-swizzle (`phys_col16 = col16 ^ (r & 7) ^ (col16 >> 3)`) bank-conflict prover for `STS.128` & `ldmatrix`, bit-exact `0x6400` unpack verifier, and analytical E35 vs shared-FP16 32K KV-amplification crossover analyzer over dense `M=1..16` (equal-BW byte parity at `M=5`, dense window `(4, 5)`; optimistic `0.85/0.80` 2x-occ edge dense window `(8, 9)` / powers-of-two `(8, 16)`).
- [`analyzers/sm75_unbiased_kv_codec.py`](analyzers/sm75_unbiased_kv_codec.py) & [`tests/test_sm75_unbiased_kv_codec.py`](tests/test_sm75_unbiased_kv_codec.py) — Standalone pure-stdlib Turing `sm_75` normalized `SignFWHT128` transform, symmetric odd-grid L2-MMSE vs unbiased inner-product scale solver (1/2/3/4/6-bit), self-consistent reference `uint32` bitplane codecs (`K4V6` 168 B, `K4V4` 132 B, `K2V3` 84 B, `K3V2` 84 B, `K2V2` 68 B, `K1V1` 36 B/kv), and 32K–1M GQA KV-cache VRAM/bandwidth planner for Tesla T4 (`15,095.1 MiB` usable / `15,360 MiB` reported).
- [`analyzers/sm75_1bit_scale_estimators.py`](analyzers/sm75_1bit_scale_estimators.py) & [`docs/sm75_kv_scale_estimators.md`](docs/sm75_kv_scale_estimators.md) — Pure-stdlib 1-bit key scale estimators (AM-GM bounded, constant-norm, damped-gain), softmax-invariant key mean-centering, and orthogonal logit-noise estimate, with the `K3V2` vs `K2V3` trade-off (synthetic data only).
- [`analyzers/hetero_allocator.py`](analyzers/hetero_allocator.py), [`tests/test_sm75_hetero_allocator_and_k1v2.py`](tests/test_sm75_hetero_allocator_and_k1v2.py) & [`docs/sm75_hetero_kv_allocator.md`](docs/sm75_hetero_kv_allocator.md) — Pure-stdlib `K1V2-s_cn` (`52 B/kv`) asymmetric codec with Rust bitplane parity (`mag-roce-kv`), zero-calibration `sigma_perp`-guided heterogeneous layer allocator (`K3V2`/`K2V2`/`K1V2_CN`/`K1V1_CN` with Pareto guidance), and `512K`/`768K`/`1M` Tesla T4 residency planner explicitly accounting for the `2,004.0 MiB` untied FP16 `embed_tokens + lm_head` boundary.
- [`kernels/qsa_sm75_tc/`](kernels/qsa_sm75_tc/) — Standalone Apache-2.0 inline-PTX `sm_75` Tensor Core sparse QSA prefill extension (`FP16` + fused `K8V5`).
- [`transport/mag_roce_kv/`](transport/mag_roce_kv/) — Standalone Apache-2.0 Rust + C/`libibverbs` 25GbE `RoCEv2` KV-snapshot codec and transport (`MAGKV01\0`).
- [`writeups/`](writeups/) — Three deep-dives grounded in measured receipts:
  1. [`01_solving_triton36_sm75_scalar_fma_qsa.md`](writeups/01_solving_triton36_sm75_scalar_fma_qsa.md)
  2. [`02_turing_sm75_precision_ladder_and_sage_nogo.md`](writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md)
  3. [`03_heterogeneous_rocev2_and_vulkan_edge_economics.md`](writeups/03_heterogeneous_rocev2_and_vulkan_edge_economics.md)
- [`patches/`](patches/) — OPSEC-scrubbed upstream PR descriptions matching the `mcboyle/*` forks.
- [`benchmarks/`](benchmarks/) — Scrubbed JSON/text receipts + reproducible `generate_charts.py`.
- [`tests/test_repo_integrity.py`](tests/test_repo_integrity.py) & [`tests/test_readme_receipt_consistency.py`](tests/test_readme_receipt_consistency.py) — Integrity, finite-JSON, binary-GiB, hype, link, OPSEC, arithmetic-recalculation, and `cargo test` suites.
- [`reproducers/triton_sm75_tl_dot/`](reproducers/triton_sm75_tl_dot/) — Minimal 25-line PTX reproducer proving Triton 3.x `sm_75` scalar-FMA lowering (`0` `mma` instructions).

## Orchestra Multi-System Receipts (2026-12-21)

Sanitized, hash-verified multi-system follow-up results are documented in [`docs/orchestra_20261221_receipts.md`](docs/orchestra_20261221_receipts.md) with machine-readable summary [`benchmarks/receipts/orchestra_20261221_summary.json`](benchmarks/receipts/orchestra_20261221_summary.json):

- **Div 8 Gen 3 Fused `sm_75` Triton Kernels on Tesla T4 (`H3C`, `BOARD`):** `160/160` paired cells recomputed (`0` mismatches), `153/160` strict parity (`RMSNorm 90/90`, `RoPE/KV 47/54`, `MoE 16/16`), `78/78` built-in `--bench` PASS, `20/20` unique PTX kernels `0` register spills, and `F59` cross-device replication vs Workstation RTX 2080 Ti (including honest negative result where persistent Triton MoE `fp16` trailed per-expert cuBLAS on `8/8` graph cells at `0.056–0.146×`).
- **Cross-Silicon Speculative Swarm Infrastructure (`H3B`, `BOARD`):** Live `RPC_COMPAT_OK` ×3 between Dual-Socket Xeon Skylake-SP `llama-server` (`-t 8`) and Tesla T4 `ggml-rpc-server`, Skylake-SP 14B `K=0` baseline (`4.0323` / `4.0311 tok/s`, `n=2` prompts), and fail-closed UPS guard aborts (`92.00%` active / `88.0%` preflight) deferring the full `K=0, 4, 8` sweep.

---

## Related Public Boylenet Repositories

- [Boylenet Labs Portfolio](https://boylenet-labs.github.io/portfolio.html) — Cross-repository index of public benchmarks, hardware receipts, and technical reports.
- [`Boylenet-Labs/usbc-net`](https://github.com/Boylenet-Labs/usbc-net) — High-throughput Linux xHCI Debug Capability (DbC) USB-C networking drivers, XDP forwarding, and 2-node bringup.
- [`Boylenet-Labs/multipath`](https://github.com/Boylenet-Labs/multipath) — Asymmetric USB-C + Ethernet multipath MPTCP scheduler (`usbc_blest`), eBPF transparent upgrade, FRR OSPF/BFD templates, and `netns` harness.
- [`Boylenet-Labs/security-showcase`](https://github.com/Boylenet-Labs/security-showcase) — Runtime DLP, AppArmor/bubblewrap containment, SHA-bound CI provenance gates, and upstream Linux `xhci_dbc` RCA (`Bugzilla #222348`).

## Documentation & Governance

- [Quick Start](docs/QUICKSTART.md)
- [Hardware Compatibility](docs/HARDWARE_COMPATIBILITY.md)
- [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
