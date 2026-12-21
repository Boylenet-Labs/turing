# Orchestra Multi-System Receipts (2026-12-21)

This note records sanitized, hash-verified multi-system receipts for fused Turing (`sm_75`) Triton kernels and cross-silicon speculative decoding infrastructure. Machine-readable summary: [`benchmarks/receipts/orchestra_20261221_summary.json`](../benchmarks/receipts/orchestra_20261221_summary.json).

All internal addresses, hostnames, UPS unit identifiers, and local filesystem paths are scrubbed; existing PR #1 and PR #2 receipts and `SHA256SUMS` entries remain untouched.

---

## 1. Div 8 Gen 3 Fused `sm_75` Triton Kernels on Tesla T4 (`H3C`, `BOARD`)

- **Device:** Tesla T4 (`sm_75`, 320 GB/s theoretical HBM/GDDR6 peak, 40 SMs, 4 MiB L2).
- **Reference comparison (`F59`):** Paired 1:1 against Workstation RTX 2080 Ti (`sm_75`, 616 GB/s peak, 68 SMs, 5.5 MiB L2; receipt SHA-256 prefix `6d358d482f76`).
- **Raw T4 receipt SHA-256 prefix:** `d1021609891d`.
- **Verification totals:**
  - **`160/160` paired cells recomputed** (`0` arithmetic mismatches).
  - **`153/160` strict parity PASS** (`2080 Ti`: `158/160`).
  - **`78/78` built-in `--bench` PASS**.
  - **`20/20` unique compiled PTX kernels verified via `ptxas` (`rc=0`, `0` spill stores, `0` spill loads)**.

### Kernel Family Summary (Tesla T4)

| Family / Mode | Parity | CUDA-Graph Speedup | Bandwidth / Latency Notes |
| --- | :---: | ---: | --- |
| `RMSNorm + residual` (`fp16`) | `30/30` | `3.60–12.06×` | DRAM-bound (`M=512..2048`): `198.96–237.30 GB/s` (`62.17–74.16%` of 320 GB/s); L2-resident `M=128` flagged up to `679.14 GB/s` |
| `RMSNorm + residual` (`int8_per_row`) | `30/30` | `5.62–16.34×` | DRAM-bound: `180.62–244.50 GB/s` (`56.44–76.41%`) |
| `RMSNorm + residual` (`int8_static`) | `30/30` | `4.48–12.72×` | DRAM-bound: `198.22–248.20 GB/s` |
| `RoPE + KV write` (`fp16`) | `25/25` | `9.15–24.98×` | `S=1` decode `4.854–5.005 µs` |
| `RoPE + KV write` (`k8v4_div_rn`, all) | `20/25` | `9.92–43.77×` | `25/25` V4 byte-exact; `k8v4_div_rn` **`10/10` exact** on `S=1` decode (`35.27–43.77×`, `5.121–8.602 µs`) |
| `RoPE + KV write` (`k8v4_fast_mul`) | `2/4` | `39.31–57.56×` | 2 `B=1, S=32` misses (`V4` `cos=0.99976`, abs err `0.2402`); **`div_rn` retained as default** |
| **Persistent MoE GEMM (`fp16`)** | `8/8` | **`0.056–0.146×` (slower)** | **Negative result:** `6.40–26.13 GB/s` (`2.00–8.16%`); slower than per-expert cuBLAS on `8/8` eager (`0.095–0.456×`) and `8/8` graph cells |
| **Persistent MoE GEMM (`w4a16`)** | `8/8` | `0.557–2.764×` vs unfused | **Mixed/negative vs cuBLAS:** beats unfused PyTorch on `7/8` (`E=16, tok=128` loses at `0.557×`), but reaches **`0.048–0.138×` of pre-unpacked FP16 cuBLAS** |

### Cross-Device `F59` Replication (`Tesla T4 / Workstation RTX 2080 Ti`)

Theoretical hardware ratios (`T4 / 2080 Ti`): DRAM peak `0.5195`, SM count `0.5882`, L2 cache `0.7273`.

| Metric | Paired `n` | Median Ratio (`T4 / 2080 Ti`) | Range |
| --- | ---: | ---: | --- |
| `RMSNorm` FP16 DRAM-bound GB/s (`M=512..2048`) | 10 | **`0.4635`** | `[0.4085, 0.4806]` |
| `RMSNorm` FP16 DRAM-bound latency | 10 | **`2.1574`** | `[2.0808, 2.4482]` |
| `RMSNorm` all cells latency | 90 | `1.9353` | `[0.4768, 3.7302]` |
| `RoPE + KV` all cells latency | 54 | `1.6441` | `[0.5305, 4.0769]` |
| `RoPE + KV` `bt>=32` GB/s | 32 | `0.5763` | `[0.2453, 1.8852]` |
| `MoE` all cells latency (12 matched-routing pairs: `2.1344`) | 16 | `2.1679` | `[1.7320, 2.5289]` |
| `MoE` all cells GB/s | 16 | `0.4669` | `[0.4207, 0.5775]` |

- **Negative-regime takeaway:** Do **not** replace `cuBLAS` / `Humming` / `EXL3` with the persistent Triton MoE GEMM kernel on `sm_75` until Tensor Core HMMA and warp-specialized dequant pipelining are added.
- **Audit disclosures (non-blocking advisories):**
  - Receipt stitches three separately cached stages (`RMSNorm` + `RoPE` + `MoE`, true elapsed sum `284.9 s`; reported `84.914 s` covers final stage + cache load).
  - External UPS watchdog samples (`48`, peak `84%`) cover the final stage only.
  - Thermal monitor logged `478` samples, peak `81°C`, zero hardware/software thermal slowdowns (the `80°C` threshold flag tripped during the final MoE cell).
  - Four `E=128` MoE cells routed slightly different active-expert counts between GPUs; restricting latency ratio to the `12` identically routed pairs shifts the median from `2.1679` to `2.1344`.
  - Root cause of `k8v4_div_rn` cross-environment mismatches remains a hypothesis (not proven).

---

## 2. Live Cross-Silicon Speculative Swarm Infrastructure (`H3B`, `BOARD`)

- **Topology:** Dual-Socket Xeon Skylake-SP (`llama-server`, `-t 8`) paired with Tesla T4 (`ggml-rpc-server`, `K ∈ {4, 8}`, `n_predict=128`).
- **Live compatibility checks:** **`RPC_COMPAT_OK` ×3** across the compatibility probe, Attempt 1, and Attempt 2 (note: `rpc_compat_detail` repeated `RPC_COMPAT_OK` without logging build or protocol versions, and `lossless_claim_allowed=false` across all receipts).
- **Completed Skylake-SP 14B `K=0` baseline (`n=2` prompts, `128` tokens each):**
  - `exp_code_1`: **`4.0323 tok/s`** (`31,743.932 ms` decode, `2,245.529 ms` prompt eval).
  - `exp_reason_1`: **`4.0311 tok/s`** (`31,753.473 ms` decode, `3,007.043 ms` prompt eval).
- **Honest fail-closed UPS guard aborts (full `K=0, 4, 8` sweep deferred):**
  - Attempt 1 (`5f0f8f9e6b78`): aborted fail-closed on missing UPS draw reading (`UPS_15A_DRAW_INVALID: None`).
  - Attempt 2 (`ef021b29228b`): aborted fail-closed mid-baseline at **`92.00% >= 90.00%`** external UPS load cap (`exp_summ_1`).
  - Post-move preflight (`24f6b5f470c0`): aborted before lease acquisition (`lease_acquired=false`) at **`88.0% > 85.0%`** preflight start cap (observed `82% → 80% → 87% → 88% → 88%` across distinct idle scrapes).
- **Note:** No speculative speedup or lossless acceptance claim is made until the full `K=0, 4, 8` matrix completes under sustained UPS headroom.
