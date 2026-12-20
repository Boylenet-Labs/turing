# boylenet-turing

**Production-grade Turing (`sm_75`) CUDA kernels, 25GbE `RoCEv2` KV-cache transport, upstream PR patches, and honest `NO-GO` proofs — backed by live silicon receipts from Tesla T4, GeForce RTX 2080 Ti, and Arrow Lake Arc Vulkan 1.4.**

Every number in this repository traces directly to a scrubbed JSON/text receipt in [`benchmarks/receipts/`](benchmarks/receipts/) or a static first-principles audit. Zero synthetic benchmarks, zero extrapolated speedups, and explicit reporting of failures (`MXFP4 NONFINITE_OUTPUT`, Triton 3.6 `CompilationError`, `RLIMIT_MEMLOCK`, and `SageAttention NO-GO`).

---

## Two-Minute Evaluation Path

```bash
# 1. Verify zero secrets, private IPs, host paths, or absolute symlinks
python3 .github/scripts/opsec_hygiene_check.py

# 2. Verify receipt integrity, syntax, chart references, and Rust transport tests
pytest -v tests/test_repo_integrity.py

# 3. Regenerate all 6 publication charts directly from benchmarks/receipts/
python3 benchmarks/generate_charts.py

# 4. Run standalone Rust KV-slab codec & transport unit tests directly
cargo test --manifest-path transport/mag_roce_kv/Cargo.toml
```

---

## Measured Headline Results

| Workload / Track | Silicon | Key Measured Result | Baseline / Reference | Source Receipt |
| --- | --- | --- | --- | --- |
| **`FlashAttention-Turing` End-to-End Real LLM** (`Qwen/Qwen3-1.7B` FP16, 28L, `logits_to_keep=1`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti:** `3.60x` whole-model prefill (`S=4096`: `3,370 -> 12,135 pp tok/s`, **`-2.40 GiB`** VRAM), native `S=8192` (`10,925 pp tok/s`, `3.71 GiB`) where SDPA spills; **Tesla T4:** `3.40x` (`1,023 -> 3,475 pp tok/s`, `-2.40 GiB`); `128`-tok greedy decode `first_16_ids_exact_match=true` on both | PyTorch `2.11.0` SDPA (`Qwen/Qwen3-1.7B`) | [`e2e_turing_llm_2080ti.json`](benchmarks/receipts/e2e_turing_llm_2080ti.json), [`e2e_turing_llm_t4.json`](benchmarks/receipts/e2e_turing_llm_t4.json) |
| **`qsa_sm75_tc` End-to-End 28-Layer Transformer** (`D=256`, `RMSNorm` + `QKV/O` + `SwiGLU MLP`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti:** **`7.09x`** whole-model (`S=4096`: `1,564 -> 11,080 pp tok/s`, attn share `89.8% -> 22.5%`); **Tesla T4:** **`7.54x`** (`S=2048`: `132.4 -> 997.5 pp tok/s`, attn share `94.7% -> 32.1%`) | Triton 3.6 `tl.dot` in full 28L Transformer | [`e2e_turing_llm_2080ti.json`](benchmarks/receipts/e2e_turing_llm_2080ti.json), [`e2e_turing_llm_t4.json`](benchmarks/receipts/e2e_turing_llm_t4.json) |
| **`qsa_sm75_tc` (`M1`)** — inline-PTX `m16n8k8` sparse QSA (`hd=256`) | Tesla T4 | **`52.12x`** FP16 (`0.427 ms`, `20.16 TF`), **`24.43x`** K8V5 (`2.951 ms`, `10.84 TF`), **`52/52` PASS** | Triton 3.6 `tl.dot` (`0.26–0.73 TF`) | [`m1_qsa_t4.json`](benchmarks/receipts/m1_qsa_t4.json) |
| **`qsa_sm75_tc` (`M1`)** — inline-PTX `m16n8k8` sparse QSA (`hd=256`) | RTX 2080 Ti | **`40.16x`** K8V5 (`0.359 ms`, `23.95 TF`), **`48.78 TFLOPS`** FP16 (`0.704 ms`, `30.20x`), **`52/52` PASS** | Triton 3.6 `tl.dot` (`0.60–1.62 TF`) | [`m1_qsa_2080ti.json`](benchmarks/receipts/m1_qsa_2080ti.json) |
| **`ExLlamaV3 fa75` & `hgemm_f16acc` Fork #2** (`D=256` / GeForce `2x` FP16-acc) | Tesla T4 / RTX 2080 Ti | **`fa75`:** **`15.43x`** T4 (`12.81 TF`), **`13.81x`** / **`47.84 TF`** 2080 Ti; **`hgemm_f16acc` (`48/48` pytest on both):** **`1.29x`** (`26.84 vs 20.77 TF`) on 2080 Ti at `M=128`, **caught `0.64x` regression at `M>=512`** (`Config<64,true>`) before upstreaming | PyTorch `2.11.0` SDPA / `cuBLAS` FP32 & FP16 acc | [`fa75_t4.json`](benchmarks/receipts/fa75_t4.json), [`fa75_2080ti.json`](benchmarks/receipts/fa75_2080ti.json), [`exl3_fork2_2080ti.json`](benchmarks/receipts/exl3_fork2_2080ti.json) |
| **`FlashAttention-Turing`** (`D=64/96/128`, exact SMEM + `exp2f` + streams) | RTX 2080 Ti / Tesla T4 | **`54.36 TFLOPS`** RTX 2080 Ti (`D=128, S=4096`); **`18.45 TFLOPS`** T4 (`D=64, S=4096`) | Upstream `ssiu/flash-attention-turing` | [`fa_turing_fork_2080ti.json`](benchmarks/receipts/fa_turing_fork_2080ti.json), [`fa_turing_fork_t4.json`](benchmarks/receipts/fa_turing_fork_t4.json) |
| **`Humming sm_75` precision ladder** (`m8n8k32` / `m8n8k16` / `m16n8k8`) | RTX 2080 Ti / Tesla T4 | **RTX 2080 Ti**: `W4A4 gs=0: 155.86 TOPS` (`2.51x`), `W4A8: 126.69`, `W8A8: 116.65`; **Tesla T4**: `W4A4: 48.16 TOPS` (`2.46x`), `W8A8: 37.87`, `W4A8: 36.50`, `MoE W4A16: 14.16` (`1,655/1,655` pytest); cubin patch off regresses decode `-14.5%` to `-95.5%` | `cuBLAS FP16` (`19.60–26.22` T4 / `62.08` 2080 Ti TOPS); `MXFP4` `NONFINITE` | [`humming_fork4_2080ti.json`](benchmarks/receipts/humming_fork4_2080ti.json), [`humming_fork4_t4_full.json`](benchmarks/receipts/humming_fork4_t4_full.json) |
| **`SageAttention` INT8 QK + FP16 PV** (`eed55af` static audit) | Tesla T4 (roofline) | **`NO-GO`**: **`1.29x`** kernel ceiling (`hd=128`), **`1.05x–1.14x`** LLM e2e prefill ceiling | FP16 FlashAttention (`8.86 vs 6.89 ps·N²`) | [`writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md`](writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md) |
| **`FreeToken-SM75` PCIe 3.0 x16 offload** (`qwen3.5-35B` BF16 experts) | RTX 2080 Ti | **`13.2 GB/s`** sustained H2D copy (`0.965 ms/layer` @ 25% miss, `3.819 ms/layer` @ 100% miss) | `bs=1..32`, `cache_slots=256` (`1.5 GiB`) | [`freetoken_offload_2080ti.txt`](benchmarks/receipts/freetoken_offload_2080ti.txt) |
| **Arrow Lake Intel Arc Vulkan 1.4 Swarm (`M3`)** (`Gemma-4-26B-A4B-Q3_K_L`, `libggml-vulkan.so`) | 1x & 3x Edge Nodes (`22.6 GiB` UMA) | **1-node:** `126.92 pp / 5.51 tg tok/s` @ **`15.99 W`** (**`0.3446 tok/s/W`**, `2.90 J/tok`, **`226.6x`** faster prefill than `magnitude 0.3.43`); **3-node concurrent (`3/3` clean):** **`16.51 tok/s`** (**`2.996x` = `99.9%` scaling eff**) @ `53.95 W` (`0.3060 tok/s/W`) | `magnitude 0.3.43` (`0.56 pp / 3.28 tg`, `i915` `device_lost` on 2/3 nodes) | [`m3_arc_vulkan_swarm_clean.json`](benchmarks/receipts/m3_arc_vulkan_swarm_clean.json), [`m3_arc_vulkan_swarm.json`](benchmarks/receipts/m3_arc_vulkan_swarm.json) |
| **`M2` + Dual-Pair 25GbE `RoCEv2` Transport** (`MAGKV01\0` SHA-256 + Raw Dual-Pair) | 2x & 4x ConnectX-4 Lx 25GbE | **Single-QP KV-slab:** `362.87 ms` `k4v4` (**`39.4x`** vs TCP FP16), `606.15 ms` `k8v4` (`23.6x`), `1389.74 ms` `fp16` (`10.3x`, SHA-256 bit-exact); **Uncontended Dual-Pair Peak:** **`46.498 Gbps`** (`24.333 + 22.179 Gbps`, **`93.0%`** of 50 Gbps line rate, `CRC32C` match) | TCP FP16 baseline (`14,315.3 ms`, `0.60 Gbps`); zero silent TCP fallback | [`m2_roce_kv_k4v4.json`](benchmarks/receipts/m2_roce_kv_k4v4.json), [`ws3e_dual_pair_roce_uncontended.json`](benchmarks/receipts/ws3e_dual_pair_roce_uncontended.json) |
| **Dual-Turing Upstream Validations** (`vLLM #47549 / FlashInfer 0.7.7`, `CTranslate2 #2064`) | Tesla T4 + RTX 2080 Ti | **`FlashInfer 0.7.7` T4:** **`59/59 PASS`** (FP16/FP8 paged prefill+decode, Qwen3.6-27B `hd=256`; `e5m2` `1.07–1.10x` vs FP16, `e4m3fn` `2.78–5.41x`); **`CTranslate2` `4.7/4.8/4.9.4`:** **`54/54 PASS`** on T4 (`81/81` combined dual-Turing, `6/6` positive controls) | Upstream SM75 regression checks (`CUDA 12.4` + `12.8` + `13.0`) | [`vllm_47549_t4_receipt.json`](benchmarks/receipts/vllm_47549_t4_receipt.json), [`ctranslate2_2064_t4_receipt.json`](benchmarks/receipts/ctranslate2_2064_t4_receipt.json) |

---

## Visual Benchmarks

![ExLlamaV3 fa75 vs PyTorch 2.11 SDPA on Turing](charts/fa75_vs_sdpa_turing.png)

![qsa_sm75_tc (M1) vs Triton 3.6 scalar-FMA baseline](charts/m1_qsa_tc_vs_triton36.png)

![Humming sm_75 precision ladder and cubin patch regression](charts/humming_sm75_precision_ladder.png)

![SageAttention sm_75 Amdahl roofline NO-GO proof](charts/sage_attention_amdahl_roofline.png)

![Heterogeneous silicon efficiency: measured edge tok/s/W and Turing kernel TFLOPS/W](charts/tok_per_watt_crown.png)

![25GbE RoCEv2 KV-slab transfer latency and wire compression](charts/rocev2_kv_transfer_latency.png)

---

## Upstream Giveback Forks (`mcboyle/*`)

| Repository Fork | Branch | Commit | Upstream | Key Turing (`sm_75`) Contribution | PR Draft |
| --- | --- | --- | --- | --- | --- |
| [`mcboyle/flash-attention-turing`](https://github.com/mcboyle/flash-attention-turing/tree/fix/sm75-stream-smem-guards-perf) | `fix/sm75-stream-smem-guards-perf` | `34a5ca6` | `ssiu/flash-attention-turing` | Stream propagation (CUDA Graphs), exact SMEM sizing (`32 KiB` `hd=64`), cached `cudaFuncSetAttribute`, input guards, `exp2f` softmax | [`patches/flash_attention_turing.md`](patches/flash_attention_turing.md) |
| [`mcboyle/exllamav3`](https://github.com/mcboyle/exllamav3/tree/fix/turing-sm75-f16acc-dp4a-smem) | `fix/turing-sm75-f16acc-dp4a-smem` | `660cd51` | `turboderp-org/exllamav3` | Device-aware `dp4a` SMEM cap (`63 KiB`), `INT8_GEMV_MODE` `cc >= 8.0` guard, `hgemm_f16acc` `Config<64, true>` (`48 KiB`), `EXL3_GEMM_H_ACC` | [`patches/exllamav3.md`](patches/exllamav3.md) |
| [`mcboyle/magnitude`](https://github.com/mcboyle/magnitude/tree/feat/turing-sm75-layer1) | `feat/turing-sm75-layer1` | `7b31b28` | `magnitudedev/magnitude` | Layer-1 `seismic-cuda` PTX emission (`PtxTarget::TURING`, `2x m16n8k8`, IEEE-754 RN-even soft BF16 + NaN preservation); `117` lib tests passing | [`patches/magnitude.md`](patches/magnitude.md) |
| [`mcboyle/humming`](https://github.com/mcboyle/humming/tree/fix/sm75-w4a4-smem-wsl2-lcuda) | `fix/sm75-w4a4-smem-wsl2-lcuda` | `4b1935d` | `vllm-project/humming` | Enforce 64 KiB SMEM budget for `W4A4`/`W3A4`/`W8A8` MoE (`155.86 TOPS` RTX 2080 Ti) + WSL2 `-l:libcuda.so.1` link fix | [`patches/humming.md`](patches/humming.md) |
| [`mcboyle/FreeToken`](https://github.com/mcboyle/FreeToken/tree/feat/sm75-qsa-tensor-core-backend) | `feat/sm75-qsa-tensor-core-backend` | `c1574b3` | `FlashML-org/FreeToken` | Standalone `qsa_sm75_tc` backend (`FREETOKEN_QSA_SM75_TC`) + 64 KiB Triton `BLOCK_N` SMEM clamp (`32` CPU tests passing) | [`patches/freetoken.md`](patches/freetoken.md) |

---

## Repository Map

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Turing `sm_75` microarchitectural constraints, MMA matrix, PCIe 3.0 / 25GbE ceilings, and placement rules.
- [`kernels/qsa_sm75_tc/`](kernels/qsa_sm75_tc/) — Standalone Apache-2.0 inline-PTX `sm_75` Tensor Core sparse QSA prefill extension (`FP16` + fused `K8V5`).
- [`transport/mag_roce_kv/`](transport/mag_roce_kv/) — Standalone Apache-2.0 Rust + C/`libibverbs` 25GbE `RoCEv2` KV-snapshot codec and transport (`MAGKV01\0`).
- [`writeups/`](writeups/) — Three deep-dives grounded 100% in measured receipts:
  1. [`01_solving_triton36_sm75_scalar_fma_qsa.md`](writeups/01_solving_triton36_sm75_scalar_fma_qsa.md)
  2. [`02_turing_sm75_precision_ladder_and_sage_nogo.md`](writeups/02_turing_sm75_precision_ladder_and_sage_nogo.md)
  3. [`03_heterogeneous_rocev2_and_vulkan_edge_economics.md`](writeups/03_heterogeneous_rocev2_and_vulkan_edge_economics.md)
- [`patches/`](patches/) — OPSEC-scrubbed upstream PR descriptions matching the 5 `mcboyle/*` forks.
- [`benchmarks/`](benchmarks/) — Scrubbed JSON/text receipts + reproducible `generate_charts.py`.
- [`tests/test_repo_integrity.py`](tests/test_repo_integrity.py) — Integrity, finite-JSON, link, OPSEC, syntax, and `cargo test` suite.
- [`reproducers/triton_sm75_tl_dot/`](reproducers/triton_sm75_tl_dot/) — Minimal 25-line PTX reproducer proving Triton 3.x `sm_75` scalar-FMA lowering (`0` `mma` instructions).

## Related Public Boylenet Repositories

- [`mcboyle/boylenet-usbc-net`](https://github.com/mcboyle/boylenet-usbc-net) — High-throughput Linux xHCI Debug Capability (DbC) USB-C networking drivers, XDP forwarding, and 2-node bringup.
- [`mcboyle/boylenet-multipath`](https://github.com/mcboyle/boylenet-multipath) — Asymmetric USB-C + Ethernet multipath MPTCP scheduler (`usbc_blest`), eBPF transparent upgrade, FRR OSPF/BFD templates, and `netns` harness.
- [`mcboyle/boylenet-security-showcase`](https://github.com/mcboyle/boylenet-security-showcase) — Runtime DLP, AppArmor/bubblewrap containment, SHA-bound CI provenance gates, and upstream Linux `xhci_dbc` RCA (`Bugzilla #222348`).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
