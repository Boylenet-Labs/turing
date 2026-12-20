# boylenet-turing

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
| **Pretrained LLM Prefill — `FlashAttention-Turing` 3-Way Attribution** (`Qwen/Qwen3-1.7B` FP16, 28L, `logits_to_keep=1`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti (`S=4096`):** upstream `ssiu` (`B_upstream`, `9ef98fc`) already gets **`3.58x`** (`3.5808x`, `12,045.0 pp tok/s`) vs `A_sdpa` (`3,363.8`, `1.0531x` vs `A_sdpa_eff`); Fork #1 (`C_patched`, `4558dc3`) achieves **`3.61x`** (`3.6082x`, `12,137.2 pp tok/s`, **`+0.77%` / `1.0077x`** vs `B_upstream`, `+0.6–0.9%` across `S=2K–16K`), **`-2.34 GiB` (`-2,400.1 MiB`)** VRAM (`5,900.8 -> 3,500.7 MiB`), native `S=8192` (`10,934.9 pp tok/s`, **`3.62 GiB` / `3,710.8 MiB`**; `e2e_turing_llm_2080ti.json`: `3,711.4 MiB`, `A_sdpa` = `SKIPPED_VRAM_SPILL`). **Tesla T4 (100% thermal-pure, `residual_hot=0`, 76 throttled trials archived incl. fake `10.89x`):** `S=4096`: **`C/A=3.67x`** (`3.6716x`, `3,840.1 -> 1,045.9 ms`), **`C/A_eff=1.068x`**, **`C/B=1.013x`**, **`-2.34 GiB` (`-2,400.1 MiB`)**; `S=8192`: `A=14,863.5 ms -> C=2,310.8 ms` (**`C/A=6.43x`**, **`C/A_eff=1.115x`**, **`C/B=1.002x`**; `e2e_turing_llm_t4.json` retains `SKIPPED_THERMAL`); `S=16384`: **`C/A_eff=1.251x`**, `C/B=0.995x`. **Quality (both GPUs):** 3,123-tok PPL `30.9371 / 30.9371 / 30.9389 / 30.9388`, **`128/128` `C_vs_B` greedy parity**. **Decode bonus (`T_q=1`):** `A_sdpa_eff` `repeat_interleave` lifts T4 decode **`+12%–23%`** (`18.56–19.06` short / `15.60` `S=4096` vs `15.57–16.95` / `12.64–13.50 tok/s`). **Correctness fix (both GPUs):** `0/6 -> 6/6` CUDAGraph mutation tracking, stream `7 -> 45` data-race fix, **`5/7 -> 7/7` guards** (`hd=256`, non-contig, `fp32`, `bf16`, `fp16 lse`, CPU), `20 -> 0` repeat `cudaFuncSetAttribute`. | PyTorch `2.11.0` SDPA (`A_sdpa` MATH / `A_sdpa_eff` EFFICIENT_ATTENTION) + upstream `ssiu` (`9ef98fc`) | [`p0a_2080ti_3way.json`](benchmarks/receipts/p0a_2080ti_3way.json), [`p0a_t4_3way.json`](benchmarks/receipts/p0a_t4_3way.json), [`p0a_cudagraph_and_guards.json`](benchmarks/receipts/p0a_cudagraph_and_guards.json), [`ptxas_compare.json`](benchmarks/receipts/ptxas_compare.json), [`e2e_turing_llm_2080ti.json`](benchmarks/receipts/e2e_turing_llm_2080ti.json), [`e2e_turing_llm_t4.json`](benchmarks/receipts/e2e_turing_llm_t4.json) |
| **Real Serving — 4-Engine Matrix (`Qwen3-1.7B`, `in=512, c=1..8`; `out=128` 2080 Ti / `out=64` T4 thermal-pure)** | RTX 2080 Ti / Tesla T4 | **`FreeToken` (`fix/sm75-extend-tile-smem`, `c50c63e`):** upstream `7406070` & `c1574b3` both CRASH (`OutOfResources: 98304 > 65536 B SMEM`); isolated 2-file fix serves cleanly at **`582.5` out tok/s** (2080 Ti, `8.49 GiB`) / **`181.3`** (T4, `11.37 GiB`, `thermal_pure=True`). **`vLLM 0.35.0` (`TRITON_ATTN`):** `fp16_auto` **`503.5`** (2080 Ti, `8.64 GiB`) / **`156.8`** (T4, `11.64 GiB`); `fp8_e5m2` BLOCKED on `sm_75`. **`ExLlamaV3 1.7.5` (`4.01/6.01 bpw` EXL3):** `upstream` `497.7`/`229.2`, `fork2 default` `496.1`/`227.5`, **`fork2 f16acc=1` `529.1`/`230.8` out tok/s** at **`2.71 GiB` (2080 Ti) / `2.47 GiB` (T4)** (`PPL=11.162 / 11.1596`, identical across variants). **`FA-Turing` (`StaticCache` + `FORCED28`):** `FORCED28` 28-layer CUDAGraph prefill `tracks_input_mutation`: `B_upstream` **`0/4`** vs `C_patched` **`4/4`** on **BOTH GPUs** (`13,224.8` / `3,433.1 pp tok/s`); async stream isolation `B_upstream` `FAIL` (`NaN`/`30.89`) vs `C_patched` `PASS` (`0.0`); CUDAGraph `c=8` decode **`4.43x`** on 2080 Ti (`122.2 -> 541.2` out tok/s, `4.72 GiB`) / **`1.72x`** on T4 (`94.9 -> 163.0` out tok/s, `4.20 GiB`, `100%` exact token parity). | Same-model serving baselines (`c=1,2,4,8`; T4 `thermal_pure=True`, `0` throttle hits) | [`p1a_freetoken_serve_2080ti.json`](benchmarks/receipts/p1a_freetoken_serve_2080ti.json), [`p1a_freetoken_serve_t4.json`](benchmarks/receipts/p1a_freetoken_serve_t4.json), [`p1a_vllm_serve_2080ti.json`](benchmarks/receipts/p1a_vllm_serve_2080ti.json), [`p1a_vllm_serve_t4.json`](benchmarks/receipts/p1a_vllm_serve_t4.json), [`p1a_exllamav3_serve_2080ti.json`](benchmarks/receipts/p1a_exllamav3_serve_2080ti.json), [`p1a_exllamav3_serve_t4.json`](benchmarks/receipts/p1a_exllamav3_serve_t4.json), [`p1a_fa_turing_serve_2080ti.json`](benchmarks/receipts/p1a_fa_turing_serve_2080ti.json), [`p1a_fa_turing_serve_t4.json`](benchmarks/receipts/p1a_fa_turing_serve_t4.json) |
| **Edge Pretrained MoE Serving — Arrow Lake Intel Arc Vulkan 1.4 vs CPU-Only** (`Gemma-4-26B-A4B-Q3_K_L`, 13 GiB GGUF) | 1x & 3x Arrow Lake Edge Nodes (30.1 GiB RAM) | **3-node Vulkan 1.4 (`3/3` clean, `3x` reps):** **`16.51 tok/s` summed** (`2.996x` = `99.9%` sum-scaling) / **`16.09 tok/s` sync-wall median** (`2.926x` = `97.5%`, `15.96` in `m3_arc_vulkan_swarm_clean.json`) at steady **`52.81 W` RAPL `pkg` / `132.10 W` RAPL `psys`**. **CPU-only `OLLAMA_VULKAN=0` wins RAM-fitting throughput:** `14.27` burst / `13.51` sustained tok/s (`2.50–2.60x` faster decode, `1.39x` faster cold prefill `43.86 vs 31.59`) and **gross** J/tok (`2.83–3.24` pkg / `5.29–6.10` psys vs Vulkan `3.83–4.09` pkg / `9.32–9.46` psys). **Net of idle (`10.62 W pkg / 31.90 W psys`), Vulkan beats CPU on sustained energy:** **`2.13` pkg / `3.56` psys J/tok** vs CPU **`2.45` pkg / `3.74` psys J/tok**! **Vulkan fits 20 GiB MoE (`qwen35moe` 34.7B `Q4_K_M`, `4.78–5.29 tok/s`)** where CPU-only (`n=1`, 100% swap + resident runners) OOM-killed at `5.04 + 14.66 = 19.70 GiB` (`20,175.7 MiB`, `20.32 GB` anon-rss). Power is **RAPL `psys` platform power**, not external wall meter; Rep 1 `15.97–15.99 W pkg` reflects RAPL ramp (Reps 2–3 steady = `19.76–20.18 W pkg / 47.30–47.94 W psys`). Mixed Ollama versions (`edge-node-2`: `0.40.12`, nodes 1 & 3: `0.40.18`, `<1.5%` spread). | `magnitude 0.3.43` (`0.56 pp / 3.28 tg`, `i915` timeouts; `edge-node-3` A/B/C: `host.maxBytes=14 GiB` `n=1` avoids hang) | [`p1b_arl_3x_scaling.json`](benchmarks/receipts/p1b_arl_3x_scaling.json), [`p1b_arl_cpu_vs_vulkan.json`](benchmarks/receipts/p1b_arl_cpu_vs_vulkan.json), [`p1b_arl_sustained_batching.json`](benchmarks/receipts/p1b_arl_sustained_batching.json), [`p1b_mag_uma_experiments.json`](benchmarks/receipts/p1b_mag_uma_experiments.json), [`m3_arc_vulkan_swarm_clean.json`](benchmarks/receipts/m3_arc_vulkan_swarm_clean.json) |
| **Pretrained KV-Codec Quality (`ΔPPL`)** (`Qwen/Qwen3-1.7B` FP16, `S_ctx=2048, S_eval=512`, **`n=511` tokens**) | RTX 2080 Ti | **`k8v4` (`AffineK8V4`, `448 MiB`, `2.29x`):** **`-0.07%` ΔPPL** (near-lossless, `KL=0.00065` nats, `128/128` greedy match; note `±0.5–0.8 pt` noise floor at `n=511`). **`k4v4` (`RotatedK4V4`, `268 MiB`, `3.82x`):** **`+14.97%` ΔPPL** (`43/128` greedy, `k4_rot_only = 83%` of ΔPPL; NOT 100%). **Layer 0–1 rescue (`k4v4_L01_fp16`, ~`+7%` bytes):** **`+1.35%` ΔPPL** (**`11x` improvement** over `+14.97%`, `93.35%` top-1). | FP16 baseline (`PPL=9.3411`) | [`p1b_kv_codec_ppl_2080ti.json`](benchmarks/receipts/p1b_kv_codec_ppl_2080ti.json), [`p1b_bonus_2080ti.json`](benchmarks/receipts/p1b_bonus_2080ti.json) |

### B. Synthetic Transformers, Isolated Kernels & Microbenchmarks

| Workload Class / Track | Silicon | Key Measured Result | Baseline / Reference | Source Receipt |
| --- | --- | --- | --- | --- |
| **Synthetic 28L Transformer — `qsa_sm75_tc`** (`D=256`, `RMSNorm + QKV/O + SwiGLU`, non-pretrained weights) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti:** **`7.09x`** whole-model (`S=4096`: `1,564 -> 11,080 pp tok/s`, attn share `89.8% -> 22.5%`); **Tesla T4:** **`7.54x`** (`S=2048`: `132.4 -> 997.5 pp tok/s`, attn share `94.7% -> 32.1%`) | Triton 3.6 `tl.dot` in synthetic 28L Transformer | [`e2e_turing_llm_2080ti.json`](benchmarks/receipts/e2e_turing_llm_2080ti.json), [`e2e_turing_llm_t4.json`](benchmarks/receipts/e2e_turing_llm_t4.json) |
| **Kernel — `qsa_sm75_tc` (`M1`)** (`m16n8k8` inline-PTX sparse QSA, `hd=256`) | Tesla T4 / RTX 2080 Ti | **T4:** **`52.12x`** FP16 (`0.427 ms`, `20.16 TF`), **`24.43x`** K8V5 (`2.951 ms`, `10.84 TF`), **`52/52` PASS**; **2080 Ti:** **`40.16x`** K8V5 (`0.359 ms`, `23.95 TF`), **`48.78 TFLOPS`** FP16 (`0.704 ms`, `30.20x`), **`52/52` PASS** | Triton 3.6 `tl.dot` (`0.26–0.73` T4 / `0.60–1.62` 2080 Ti TF) | [`m1_qsa_t4.json`](benchmarks/receipts/m1_qsa_t4.json), [`m1_qsa_2080ti.json`](benchmarks/receipts/m1_qsa_2080ti.json) |
| **Kernel — `FlashAttention-Turing` 54-Shape Attribution** (`D=64/96/128`) | RTX 2080 Ti / Tesla T4 | **54 kernel shapes (both GPUs, T4 `residual_hot=0`):** RTX 2080 Ti `C/B`: `D=64` `1.01x–1.78x` (med `1.0339x`, `+43.87%` @ `B=1,S=512,D=64` noncausal), `D=96` `1.01x–1.57x` (med `1.0510x`), `D=128` `0.90x–1.22x` (med `1.0324x`). T4 `C/B` (`B=1`, causal): `D=64 S=512` `1.097x`, `D=96 S=512` `1.249x`, `D=96 S=4096` `1.043x`, `D=128 S=2048` `1.073x`, `D=128 S=4096` `1.062x` (`B=4`: `1.039x`). Tiny dispatch (`S=64,D=64`): `1.97x` 2080 Ti (`64.6 -> 32.7 µs`), `1.40x` T4 (`76.2 -> 54.4 µs`). | Upstream `ssiu` (`9ef98fc`) — *note: missing upstream LICENSE & PR #27 `hd=256` clash* | [`p0a_2080ti_3way.json`](benchmarks/receipts/p0a_2080ti_3way.json), [`p0a_t4_3way.json`](benchmarks/receipts/p0a_t4_3way.json), [`fa_turing_fork_2080ti.json`](benchmarks/receipts/fa_turing_fork_2080ti.json), [`fa_turing_fork_t4.json`](benchmarks/receipts/fa_turing_fork_t4.json) |
| **Kernel — `ExLlamaV3 fa75` & `hgemm_f16acc` 72-Shape Crossover (`9dfc771`)** | Tesla T4 / RTX 2080 Ti | **`fa75`:** **`15.43x`** T4 (`12.81 TF`), **`13.81x`** / **`47.84 TF`** 2080 Ti. **`hgemm_f16acc` (72 shapes):** **`7/72` wins on RTX 2080 Ti** (`Config<64,true>`, `M=96–128, N=4096`: `1.26–1.36x`, driven by a **cuBLAS dip** `33.31 -> 23.61 -> 30.96 TF`; `Config<64>` is **SMEM-limited**, not reg-limited; `Config<128,true>` rejected **`0/72` wins**). **Tesla T4:** **`71/72` losing in checked-in JSON** (`70/72` if un-swept `M=3968` cliff counted; 1 swept win at `(4096,11008,4096)` where cuBLAS drops to **`5.71 TF`** recomputed from `64.72 ms`). Opt-in **`EXL3_HGEMM_F16ACC=1` gated strictly `batch==1 && 96 <= M <= 128 && blocks*2 >= sms && blocks <= sms`**. | PyTorch `2.11.0` SDPA / `cuBLAS` FP32 & FP16 acc | [`fa75_t4.json`](benchmarks/receipts/fa75_t4.json), [`fa75_2080ti.json`](benchmarks/receipts/fa75_2080ti.json), [`p0c_2080ti_crossover.json`](benchmarks/receipts/p0c_2080ti_crossover.json), [`p0c_t4_crossover.json`](benchmarks/receipts/p0c_t4_crossover.json), [`p0c_occupancy_ptxas.json`](benchmarks/receipts/p0c_occupancy_ptxas.json) |
| **Kernel — `Humming sm_75` Precision Ladder** (`m8n8k32` / `m8n8k16` / `m16n8k8`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti:** `W4A4 gs=0: 155.86 TOPS` (`2.51x` @ `M=2048`), `W4A4 gs=128: 137.34`, `W4A8: 126.69`, `W8A8: 116.65`. **Tesla T4:** **`W4A4: 54.21 TOPS` peak (`M=512`) / `48.16 TOPS` (`2.46x` vs FP16 @ `M=2048`)**, `W8A8: 37.87` (`M=2048`, `40.68` @ `M=512`), `W4A8: 36.50` (`M=2048`, `46.19` @ `M=512`), `MoE W4A16: 14.16` (`M=512`; `13.85` in baseline patch run). Tests: `1,869` CPU-stubbed (`1,572 + 297`) vs `1,655` recorded on earlier T4 run. Cubin patch off regresses decode `-14.5%` to `-95.5%`. | `cuBLAS FP16` (`19.60–26.22` T4 / `62.08` 2080 Ti TOPS); `MXFP4` `NONFINITE` | [`humming_fork4_2080ti.json`](benchmarks/receipts/humming_fork4_2080ti.json), [`humming_fork4_t4_full.json`](benchmarks/receipts/humming_fork4_t4_full.json) |
| **Roofline Audit — `SageAttention` INT8 QK + FP16 PV** (`eed55af`) | Tesla T4 (static roofline) | **`NO-GO`**: **`1.29x`** kernel ceiling (`hd=128`), **`1.05x–1.14x`** LLM e2e prefill ceiling | FP16 FlashAttention (`8.86 vs 6.89 ps·N²`) | [`writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md`](writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md) |
| **PCIe 3.0 x16 Offload — `FreeToken-SM75`** (`qwen3.5-35B` BF16 experts) | RTX 2080 Ti | **`13.2 GB/s`** sustained H2D copy (`0.965 ms/layer` @ 25% miss, `3.819 ms/layer` @ 100% miss) | `bs=1..32`, `cache_slots=256` (`1.5 GiB`) | [`freetoken_offload_2080ti.txt`](benchmarks/receipts/freetoken_offload_2080ti.txt) |
| **Fabric & Transport — Sync-Window Dual-Pair 25GbE `RoCEv2` + `MAGKV01`** (synthetic KV slabs) | 2x & 4x ConnectX-4 Lx 25GbE | **Synchronized common-window `ib_write_bw` (CW≈9.25s, skew ≤0.54 ms):** **`49.705 Gbps` peak (`99.41%` of 50G) / `49.667 Gbps` median (`99.33%`)** (`24.856 + 24.849 Gbps` in r0); CRC32C `bd_roce_kv_xfer` CW HW median **`17.93 Gbps`** (app duty-cycled `15.58 Gbps`). **Apples-to-apples server wire RDMA/TCP (`mag-roce-kv-bench`):** `fp16` **`1.50x`**, `k8v4` **`1.20x`**, `k4v4` **`1.08x`** *(client-reported `39.45x` / `41.18x` is a double-SHA-256 timer artifact on Broadwell `no_sha_ni`: `152.5–158.8 MiB/s`, `85%–89%` of elapsed time!)*. Raw 25GbE `iperf3` TCP `15.97` (1-str) / `24.36 Gbps` (4-str). Crossover `S* < 512` (`14/9/8` tok, `2–3` T4) is **linear extrapolation below measured `S=512`**; cross-scale `S*=4,725` is non-monotonic. | Superseded unaligned `ws3e` r3 sender: `24.319 + 22.179 = 46.498 Gbps` | [`p1b_rdma_sync_window.json`](benchmarks/receipts/p1b_rdma_sync_window.json), [`p1b_tcp_vs_rdma_equiv.json`](benchmarks/receipts/p1b_tcp_vs_rdma_equiv.json), [`p1b_kv_transfer_vs_recompute.json`](benchmarks/receipts/p1b_kv_transfer_vs_recompute.json), [`m2_roce_kv_k4v4.json`](benchmarks/receipts/m2_roce_kv_k4v4.json), [`ws3e_dual_pair_roce_uncontended.json`](benchmarks/receipts/ws3e_dual_pair_roce_uncontended.json) |
| **Dual-Turing Upstream Validations** (`vLLM #47549 / FlashInfer 0.7.7`, `CTranslate2 #2064`) | Tesla T4 + RTX 2080 Ti | **`FlashInfer 0.7.7` T4:** **`59/59 PASS`** (FP16/FP8 paged prefill+decode, `hd=256`; `e5m2` `1.07–1.10x` vs FP16, `e4m3fn` `2.78–5.41x`); **`CTranslate2` `4.7/4.8/4.9.4`:** **`54/54 PASS`** on T4 (`81/81` combined dual-Turing, `6/6` positive controls) | Upstream SM75 regression checks (`CUDA 12.4` + `12.8` + `13.0`) | [`vllm_47549_t4_receipt.json`](benchmarks/receipts/vllm_47549_t4_receipt.json), [`ctranslate2_2064_t4_receipt.json`](benchmarks/receipts/ctranslate2_2064_t4_receipt.json) |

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

All Marathon V2 tracks (`P0-A` 3-way thermal-pure dual-GPU, `P0-C` 72-shape crossover, `P1-A` 4-engine real serving dual-GPU thermal-pure, `P1-B` Arrow Lake CPU-vs-Vulkan & 25GbE `RoCEv2` sync-window + `ΔPPL`, and `P1-C` / cross-family audit remediations) are **COMPLETE** and backed by strict RFC 8259 JSON receipts in `benchmarks/receipts/`. Zero `PENDING_` slots remain.

---

## Repository Map

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Turing `sm_75` microarchitectural constraints, MMA matrix, PCIe 3.0 / 25GbE ceilings, and placement rules.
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

## Related Public Boylenet Repositories

- [`mcboyle/boylenet-usbc-net`](https://github.com/mcboyle/boylenet-usbc-net) — High-throughput Linux xHCI Debug Capability (DbC) USB-C networking drivers, XDP forwarding, and 2-node bringup.
- [`mcboyle/boylenet-multipath`](https://github.com/mcboyle/boylenet-multipath) — Asymmetric USB-C + Ethernet multipath MPTCP scheduler (`usbc_blest`), eBPF transparent upgrade, FRR OSPF/BFD templates, and `netns` harness.
- [`mcboyle/boylenet-security-showcase`](https://github.com/mcboyle/boylenet-security-showcase) — Runtime DLP, AppArmor/bubblewrap containment, SHA-bound CI provenance gates, and upstream Linux `xhci_dbc` RCA (`Bugzilla #222348`).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
