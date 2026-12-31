# `int4_g128_flashdecode_v2` — GQA-Fused `int32`-Vectorized Triton Split-K INT4-G128 FlashDecode v2

Standalone, Apache-2.0 Triton + PyTorch implementation of a **GQA-fused, `int32`-vectorized Split-K INT4-G128 FlashDecode** kernel (`head_dim=128`, `group_size=128`), validated across two independent cloud `NVIDIA L4` (`sm_89`) replicas on public synthetic workloads.

## What Changed From v1 Scalar `uint8` to v2 GQA-Fused `int32`

1. **GQA-fused `BLOCK_H=16` query tiles:** Each `(batch, h_kv, split_k)` program loads K and V once and serves all `G` query heads (`GQA 1:1 .. 8:1`, up to `16:1`) via native Tensor Core `tl.dot` MMA — cutting KV load and unpack amplification up to `8×` at `GQA 8:1`.
2. **Coalesced `int32` sub-vector packing:** Each `head_dim=128` token packs into `16 × int32` words where nibble `j` (bits `4j..4j+3`) of word `c` stores channel `d = 16j + c`, feeding eight contiguous 16-wide `tl.dot` calls with zero in-loop shuffle or transpose.
3. **Algebraic scale/min factoring:** Tensor Core `tl.dot` operates directly on exact integer nibbles `0..15` cast to FP16, applying K bias (`sum(Q * k_min)`) and V `scale`/`min` once per tile instead of per token.
4. **Cold-L2 benchmarking discipline:** Both Cold-L2 (`256 MiB` L2 flush buffer zeroed strictly outside CUDA event pairs) and Warm-L2 timings are measured against PyTorch FP16 Eager, PyTorch FP16 SDPA (`enable_gqa=True`), and the live v1 scalar `uint8` Triton kernel.

## Hardware & Software Provenance

- **Data classification:** `PUBLIC_SYNTHETIC_ONLY` (deterministic seed `20261231` for accuracy suite).
- **Accelerator:** 2 independent `NVIDIA L4` instances (`sm_89`, `58` SMs, `23,034 MiB` / `22.49 GiB` physical VRAM, `22.03 GiB` CUDA `total_memory`, `72.00 W` power limit, `2,040 MHz` max SM clock, `300.0 GB/s` nominal peak bandwidth).
- **Software stack:** Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Triton `3.8.0`.
- **Recorded receipt:** [`w11_l4_dual_replica_receipt.json`](w11_l4_dual_replica_receipt.json).
- **Compute cost estimate:** At observed `2.73 CU/hr`, execution windows (`87.79 s + 90.65 s = 178.44 s`) estimate to **`0.1353 CU` (`~0.14 CU`)** and wall windows (`140.59 s + 147.55 s = 288.14 s`) estimate to **`0.2185 CU` (`~0.22 CU`)**; disconnect snapshots showed `0.0 CU` delta due to cloud billing lag.

## Measured Dual-Replica `NVIDIA L4` Results

### Accuracy Suite (`12/12 PASS`, Identical Across Both Replicas)

- Covers `S=1` (`GQA 1:1`), `S=127`, `S=128`, `S=129` (tail + empty splits across `B=2, num_splits=8`), `S=1025`, `S=4097`, `S=8193`, `S=16384`, and extreme `5.0×` query logits (`c12_S4097_extreme_logits`).
- **Zero NaN/Inf** across all 12 cases.
- **Min cosine similarity vs FP32 dequantized reference:** `0.9999992` (`c12_S4097_extreme_logits`, `max_abs=0.008399`).

### Cold-L2 & Warm-L2 Benchmarks (`H_q=32, H_kv=4, D=128, GQA 8:1`)

| Shape (`B, S`) | KV Comp vs FP16 | Replica 1 `v2_cold` (ms, `sp`) | Replica 2 `v2_cold` (ms, `sp`) | Cold Rel Diff | `v2` vs SDPA Cold (`r1 / r2`) | `v2` vs SDPA Warm (`r1 / r2`) | `v2` vs `v1` Cold (`r1 / r2`) | FP16-eq BW GB/s (`r1 / r2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1, S=4097` | `3.758×` | `0.0468` (`16`) | `0.0446` (`32`) | `4.81%` *(unmatched `sp`)* | `1.323× / 1.405×` | `0.614× / 0.595×` | `1.690× / 1.787×` | `179.11 / 188.16` |
| `B=1, S=8192` | `3.765×` | `0.0656` (`64`) | `0.0700` (`32`) | `6.49%` *(unmatched `sp`)* | `1.593× / 1.520×` | `0.611× / 0.617×` | `2.050× / 1.930×` | `255.60 / 239.54` |
| `B=1, S=16384` | `3.765×` | `0.1120` (`64`) | `0.1112` (`64`) | `0.72%` | `1.747× / 1.752×` | `0.637× / 0.710×` | `2.271× / 2.283×` | `299.52 / 301.87` |
| `B=4, S=4097` | `3.758×` | `0.1092` (`16`) | `0.1005` (`8`) | `8.30%` *(unmatched `sp`)* | `1.765× / 1.924×` | `0.672× / 0.633×` | `2.628× / 2.739×` | `307.47 / 333.92` |
| `B=4, S=8192` | `3.765×` | `0.1728` (`32`) | `0.1735` (`32`) | `0.40%` | `2.143× / 2.128×` | `1.956× / 2.002×` | `3.066× / 3.255×` | `388.36 / 386.86` |
| **`B=4, S=16384`** | **`3.765×`** | **`0.3065` (`32`)** | **`0.3056` (`32`)** | **`0.29%`** | **`2.193× / 2.199×`** | **`2.084× / 2.094×`** | **`3.929× / 3.969×`** | **`437.86 / 439.25`** |
| `B=16, S=4097` | `3.758×` | `0.3294` (`8`) | `0.3298` (`8`) | `0.12%` | `2.074× / 2.070×` | `1.971× / 2.042×` | `3.665× / 3.565×` | `407.53 / 407.03` |
| `B=16, S=8192` | `3.765×` | `0.6970` (`8`) | `0.6847` (`8`) | `1.78%` | `1.698× / 1.728×` | `1.767× / 1.748×` | `3.499× / 3.457×` | `385.14 / 392.05` |
| `B=16, S=16384` | `3.765×` | `1.3356` (`8`) | `1.3069` (`8`) | `2.17%` | `1.642× / 1.680×` | `1.609× / 1.633×` | `3.576× / 3.658×` | `401.97 / 410.80` |

### Honest Caveats & Regime Boundaries

- **Kernel specialization provenance:** The packaged Triton kernels pass `S` and `BLOCKS_PER_SPLIT` as runtime integers (preventing per-token JIT recompilation during autoregressive decode); the recorded Wave 11 `NVIDIA L4` receipt was captured with identical tile math and launch grids using `tl.constexpr` specialization prior to packaging.
- **Warm-L2 slowdown & launch-overhead caveat:** Under Warm-L2, `v2` is **slower** than PyTorch FP16 SDPA (**`0.595×–0.710×`**) on 4 of 9 shapes in both replicas — all three `B=1` shapes (`S=4097`: `0.0657 / 0.0679 ms` vs `0.0403 / 0.0404 ms`, `S=8192`: `0.0709 / 0.0704 ms` vs `0.0433 / 0.0435 ms`, `S=16384`: `0.0791 / 0.0795 ms` vs `0.0504 / 0.0564 ms`) plus `B=4, S=4097` (`0.0827 / 0.0873 ms` vs `0.0556 / 0.0553 ms`) — because L2 caches the small KV working set for FP16 SDPA while the ungraphed two-kernel `v2` launch exposes Python validation and kernel-launch overhead. On the remaining 5 shapes (`B=4, S=8192/16384` and all `B=16`), `v2` beats FP16 SDPA under Warm-L2 by `1.609×–2.094×`. At `B=1, S=4097` (`0.0468 / 0.0446 ms` cold vs `0.0657 / 0.0679 ms` warm) and `B=1, S=8192` (`0.0656 / 0.0700 ms` cold vs `0.0709 / 0.0704 ms` warm), `v2_cold_ms < v2_warm_ms` because the cold-L2 loop's `256 MiB` `zero_()` allows the CPU to enqueue work ahead of the GPU. Because `v2_best_sp` in the recorded receipt was chosen from the flat warm-L2 sweep (`0.0657 / 0.0657 / 0.0667 ms`), 3/9 shapes selected different splits across replicas (`4.81%–8.30%` cold variance).
- **Matched-split reproducibility:** Across the 6/9 shapes where both independent sweeps selected the same `num_splits`, cold-L2 `v2_cold_ms` agreed within **`0.12%–2.17%`** (peak shape `B=4, S=16384`: `0.29%`). `fp16_sdpa_cold_ms` agreed within `0.02%–1.80%` across all 9 shapes. Recorded values are per-shape means (`20/20/15` cold-L2 iters for SDPA/`v2`/`v1`, `15/30/25/15` warm-L2 iters for eager/SDPA/`v2`/`v1`) without per-iteration spread, and `v1` swept splits over `{4, 16, 32}` while `v2` swept `{4, 8, 16, 32, 64}`.
- **Effective bandwidth accounting:** At `B=4, S=16384`, effective INT4 KV+IO bandwidth (`total_int4_bytes / v2_cold_ms`, excluding scratch buffers and repeated metadata reads) is `116.52 / 116.89 GB/s` (`38.84% / 38.96%` of `300 GB/s` L4 nominal peak), while `v2_cold_fp16_eq_gbs` (`kv_fp16_bytes / v2_cold_ms`, KV-only denominator) is `437.86 / 439.25 GB/s` (so `116.52 × 3.765` differs slightly from `437.86` because of the Q+O numerator difference and rounding).
- **GPU scope & CI notes:** Live mode requires `sm_80+` (`props.major >= 8`), refuses Tesla T4 (`sm_75`), requires finite `--cu-per-hour > 0`, and records `roofline_peak_gbs: null` / `v2_cold_pct_roofline: null` for unrecognized GPU names (avoiding silent fallback to `300 GB/s` or substring collisions such as `L4` matching `L40`/`L40S`). Local `mypy --strict` on this package uses `MYPYPATH=kernels/int4_g128_flashdecode_v2` to avoid a module-name collision with `kernels/qsa_sm75_tc/bench_and_verify.py`. Standard CPU CI executes all pure-Python tests (19/19) unconditionally without installing `torch`; the 11 PyTorch-gated tests and `--cpu-check` CLI run whenever `torch` is installed.

## Usage & Reproduction

```bash
# CPU-only deterministic 12-case verification (requires PyTorch; no CUDA/Triton needed)
python3 kernels/int4_g128_flashdecode_v2/bench_and_verify.py --cpu-check --out-json /tmp/w11_cpu_check.json

# Live CUDA + Triton accuracy + Cold-L2 / Warm-L2 benchmark (non-T4 GPU required)
python3 kernels/int4_g128_flashdecode_v2/bench_and_verify.py --out-json /tmp/w11_l4_run.json
```

## License

Apache License 2.0 (see [`LICENSE`](LICENSE)).
