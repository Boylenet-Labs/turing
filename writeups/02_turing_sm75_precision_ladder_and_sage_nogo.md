# The Turing (`sm_75`) Precision Ladder & Honest `SageAttention` `NO-GO` Proof

This writeup documents two complementary sides of disciplined kernel engineering on Turing: (1) unlocking Turing's full native quantization ladder up to **`155.86 TOPS` (`W4A4` INT4 Tensor Cores on RTX 2080 Ti)** and **`54.21 TOPS` peak (`M=512`) / `48.16 TOPS` (`M=2048`) on Tesla T4** in `humming` while diagnosing a `-14.5%` to `-18.0%` cubin-patch regression on T4 (and `0.945 ms` vs `0.042 ms` collapse on RTX 2080 Ti), and (2) killing a tempting INT8 attention port (`SageAttention`) *before* burning engineering hours because Amdahl's Law caps it at **`1.29x`**.

---

## 1. Humming `sm_75` Precision Ladder (`N=K=4096`, PyTorch `2.11.0+cu128`, CUDA `12.8`)

Measured across `benchmarks/receipts/humming_t4_*.json`, `benchmarks/receipts/humming_2080ti_*.json`, `benchmarks/receipts/humming_fork4_2080ti.json`, and `benchmarks/receipts/humming_fork4_t4_full.json`:

### 1.1 Peak Compute & Decode Bandwidth (Cubin Patch Enabled: `patch_cubin_disabled="0"`)

| Rung (MMA Shape) | Tesla T4 `M=1` BW | Tesla T4 Peak TOPS (Receipt) | RTX 2080 Ti `M=1` BW | RTX 2080 Ti Peak TOPS | Verification |
| --- | ---: | ---: | ---: | ---: | --- |
| `cuBLAS FP16` (baseline) | `184.29 GB/s` | `26.22 TOPS` (`M=512`, `t4_patch`; `19.60` `M=2048`, `fork4_t4_full`) | `441.07 GB/s` | `62.08 TOPS` (`M=2048`) | Baseline |
| `W8A16` (`m16n8k8`) | `208.67 GB/s` | `25.52 TOPS` (`M=512`, `t4_patch`) / `27.84` (`M=512`, `fork4_t4_full`) | `396.91 GB/s` | `52.83 TOPS` (`M=2048`) | `3/3 PASS` |
| `W4A16_f32acc` (`m16n8k8`) | `165.88 GB/s` | `28.41 TOPS` (`M=128`, `t4_patch`) / `27.99` (`M=128`, `fork4_t4_full`) | `316.71 GB/s` | `58.43 TOPS` (`M=512`) | `3/3 PASS` |
| `W4A16_f16acc` (`m16n8k8`) | `167.97 GB/s` | `29.16 TOPS` (`M=128`, `t4_patch`) / `26.47` (`M=128`, `fork4_t4_full`) | `321.95 GB/s` | **`95.61 TOPS`** (`M=512`) | `3/3 PASS` |
| `W8A8` (`m8n8k16`) | `211.80 GB/s` | `39.41 TOPS` (`M=512`, `t4_patch`) / **`40.68`** (`M=512`, `fork4_t4_full`; `37.87` @ `M=2048`) | `400.03 GB/s` | **`116.65 TOPS`** (`M=2048`) | `3/3 PASS` |
| `W4A8` (`m8n8k16`) | `110.54 GB/s` | `43.67 TOPS` (`M=512`, `t4_patch`) / **`46.19`** (`M=512`, `fork4_t4_full`; `36.50` @ `M=2048`) | `13.84 GB/s` (`M=32`: `236.33`) | **`126.69 TOPS`** (`M=2048`) | `3/3 PASS` |
| `MoE_W4A16_64E_top8` | `225.20 GB/s` | `13.85 TOPS` (`M=512`, `humming_t4_patch.json`) / **`14.16 TOPS`** (`M=512`, `humming_fork4_t4_full.json`) | `446.66 GB/s` (`M=8`: `556.20`) | `46.19 TOPS` (`M=512`) | `3/3 PASS` |
| `W8A8_MoE_64E_top8` (`mcboyle/humming` fix) | — *(not in `fork4_t4_full` schema)* | — | — | **`66.68 TOPS`** (`M=512`) | `3/3 PASS` (2080 Ti) |
| `W4A4` (`m8n8k32`, `mcboyle/humming` fix) | — | **`54.21 TOPS` peak (`M=512`) / `48.16 TOPS` (`M=2048`, `2.46x` vs FP16)** (`humming_fork4_t4_full.json`, `W4A4_m8n8k32`) | — | **`155.86 TOPS`** (`gs=0`, `M=2048`) / **`137.34 TOPS`** (`gs=128`, `M=2048`) | `3/3 PASS` (both GPUs) |
| `MXFP4xFP16` (`m16n8k8`) | `NONFINITE_OUTPUT` | — | `NONFINITE_OUTPUT` | — | **FAIL** (honest report) |

Two upstream bugs blocked `W4A4` and WSL2 builds before `mcboyle/humming` (`patches/humming.md`, commit `e78ec9e`):
1. **64 KiB SMEM overflow:** `Sm75Heuristics.get_base_config` doubled `warp_shape_k` even for 4-bit activations (`81,920–92,160 B > 65,536 B`), triggering `CUDA_ERROR_INVALID_VALUE` in `cuFuncSetAttribute`. Fixing the guard + clamping `output_chunk_rows=64` for MoE + adding `_fit_smem_budget` unlocked `W4A4` on **both** RTX 2080 Ti (`155.86 TOPS` `gs=0`, `137.34 TOPS` `gs=128`) and Tesla T4 (`54.21 TOPS` peak at `M=512`, `48.16 TOPS` at `M=2048`) plus `W8A8_MoE` (`66.68 TOPS`) on RTX 2080 Ti.
2. **WSL2 `libcuda.so.1` link failure:** `build_device_info_extension` and `init_humming_launcher` hardcoded `-lcuda`, failing on WSL2 hosts that only ship `/usr/lib/wsl/lib/libcuda.so.1`. Our `get_linux_cuda_driver_link_args` helper links `-l:libcuda.so.1` cleanly with zero hardcoded `RPATH`/`RUNPATH`.

*Precision comparison caveat:* Ratios such as `2.46x` (`48.16 / 19.60` at `M=2048`) and `2.51x` (`155.86 / 62.08` at `M=2048`) compare **INT4 TOPS vs FP16 TFLOPS**, which reflects Turing's architectural `2x` INT4 Tensor Core rate plus quantization bandwidth savings.

**Historical Receipt Note & `MXFP4` Status:**
- `benchmarks/receipts/humming_fork4_t4.json` is retained strictly as a **superseded historical harness error** (`TypeError("LayerConfig.__init__() got an unexpected keyword argument 'group_size'")`); all live T4 `W4A4` numbers above come from the clean replacement receipt `benchmarks/receipts/humming_fork4_t4_full.json` (`patch_cubin_disabled="0"`). Note that `humming_fork4_t4_full.json` uses the unified rung key `W4A4_m8n8k32` (not split `gs=0`/`gs=128` keys) and omits `W8A8_MoE_64E_top8`.
- Test-count reconciliation (from fork PR verification notes; raw pytest logs not bundled in `benchmarks/receipts/`): CPU-stubbed runs recorded `1,572` (`test_sm75_heuristics.py` + `test_jit_infrastructure.py`) + `297` (`test_sm8x_heuristics.py`) = **`1,869` tests**; the separate earlier T4 pytest invocation recorded `1,655 / 1,655` passed.
- `MXFP4xFP16` produces `NONFINITE_OUTPUT` during benchmarking on both Tesla T4 and GeForce RTX 2080 Ti (reproduced in both `humming_fork4_2080ti.json` and `humming_fork4_t4_full.json`), so it must stay marked unsupported on `sm_75`.

### 1.2 Impact of Disabling Humming's Cubin Patch (`patch_cubin_disabled="1"` vs `"0"`)

Toggling `HUMMING_DISABLE_PATCH_CUBIN` (`PATCH=1` disabling the patch vs `PATCH=0` keeping it enabled; recorded verbatim in JSON metadata as `"patch_cubin_disabled": "1"` vs `"0"`) produces a dramatic decode-bandwidth regression whenever the cubin patch is disabled:

| GPU | Rung / Shape | Patch Enabled (`"0"`) | Patch Disabled (`"1"`) | Delta |
| --- | --- | ---: | ---: | ---: |
| Tesla T4 | `W8A16` `M=1` | `208.67 GB/s` (`0.0806 ms`) | `178.50 GB/s` (`0.0942 ms`) | **`-14.5%`** |
| Tesla T4 | `W8A16` `M=8` | `206.72 GB/s` (`0.0819 ms`) | `174.45 GB/s` (`0.0970 ms`) | **`-15.6%`** |
| Tesla T4 | `W8A16` `M=32` | `184.18 GB/s` (`0.0940 ms`) | `151.00 GB/s` (`0.1147 ms`) | **`-18.0%`** |
| Tesla T4 | `W8A8` `M=1` | `211.80 GB/s` (`0.0794 ms`) | `178.14 GB/s` (`0.0944 ms`) | **`-15.9%`** |
| Tesla T4 | `W8A8` `M=8` | `209.75 GB/s` (`0.0805 ms`) | `177.69 GB/s` (`0.0951 ms`) | **`-15.3%`** |
| RTX 2080 Ti | `W8A16` `M=1` | `396.91 GB/s` (`0.0424 ms`) | `17.80 GB/s` (`0.9451 ms`) | **`-95.5%`** |
| RTX 2080 Ti | `W8A16` `M=32` | `396.84 GB/s` (`0.0437 ms`) | `331.18 GB/s` (`0.0523 ms`) | **`-16.5%`** |
| RTX 2080 Ti | `W8A8` `M=1` | `400.03 GB/s` (`0.0420 ms`) | `17.90 GB/s` (`0.9393 ms`) | **`-95.5%`** |
| RTX 2080 Ti | `W4A16_f16acc` `M=512` | `95.61 TOPS` (`0.1797 ms`) | `78.31 TOPS` (`0.2194 ms`) | **`-18.1%`** |
| RTX 2080 Ti | `MoE_W4A16` `M=1` | `446.66 GB/s` (`0.0776 ms`) | `218.86 GB/s` (`0.1583 ms`) | **`-51.0%`** |

Keeping Humming's cubin patch **enabled** (`patch_cubin_disabled="0"`) is essential on Turing `sm_75` — especially for low-batch decode (`M <= 32`) where every percent of memory bandwidth converts directly into tokens/sec.

---

## 2. Why `SageAttention` INT8 on Turing Is an Honest `NO-GO`

A static first-principles audit of `thu-ml/SageAttention` (`eed55af`, v2.2.0) evaluated whether porting its `qk_int8_sv_f16` CUDA kernel (~240 LOC minimal / ~600–900 LOC tuned) to `sm_75` would justify the maintenance cost.

### 2.1 Feasibility vs. Physics
- **Yes, it can compile after porting:** `m16n8k32.s8` maps to `8x m8n8k16.s8` (bit-identical `RS[0..7]`), `m16n8k16.f16` maps to `4x m16n8k8.f16`, `ldmatrix.m8n8.{x2,x4}[.trans]` is native on `sm_75`, and dynamic SMEM (`20 KiB` at `hd=64`, `40 KiB` at `hd=128`) fits inside `64 KiB` (though `hd=128` is capped to 1 CTA/SM = 12.5–25% warp occupancy).
- **No, the "`2x` INT8 Tensor Core speedup" does NOT exist:** SageAttention's `qk_int8_sv_f16` only quantizes `QK^T` (50% of attention FLOPs). Both `PV` (`50%` of FLOPs) and online softmax `exp2` on T4's SFU (`~1.02 T-exp2/s`) stay unquantized.

### 2.2 First-Principles Amdahl Roofline on Tesla T4 (`D=128`)
Using Tesla T4 peak rates (`65 TFLOPS` FP16, `130 TOPS` INT8, `1.02 T-exp2/s` SFU):

- **Ideal FP16 FlashAttention:** `3.94 (QK^T) + 3.94 (PV) + 0.98 (exp2) = 8.86 ps * N^2`
- **Ideal Sage INT8 QK + FP16 PV:** `1.97 (QK^T) + 3.94 (PV) + 0.98 (exp2) = 6.89 ps * N^2`
- **Theoretical kernel ceiling:** `8.86 / 6.89 =` **`1.29x`** (`1.25x` at `D=64`) — *before* quantization overhead, *before* non-overlapped sync global loads (no `cp.async`), and *before* 1-CTA/SM occupancy loss!

### 2.3 Extra HBM Traffic & End-to-End LLM / DiT Ceilings
On-the-fly quantization (`k.mean` + quantize `Q` + fused subtract-mean quantize `K`) adds `8S` bytes (MHA) or `3.625S` bytes (GQA-8) of extra HBM traffic:
- **Break-even sequence length on T4 (`D=128`):** `N ≈ 2,080` (non-causal MHA), `N ≈ 4,160` (causal MHA), `N ≈ 1,885` (causal GQA-8).
- **LLM decode (`qo_len=1`):** Zero decode, split-K, or paged-KV kernels exist repo-wide -> `10x–100x` catastrophic regression.
- **LLM end-to-end prefill ceiling (GQA-8, `D=128`):** `1.05x` @ 16K, `1.09x` @ 32K, `1.14x` @ 64K (`131K` FP16 KV cache OOMs 16 GB T4 on 7B+ models).
- **Video DiT end-to-end step ceiling (non-causal FP16 MHA, `D=128`):** `1.10x` @ 16K, `1.15x` @ 32K, `1.20x` @ 64K (and modern video DiTs are BF16-native, which fails compile on `sm_75` due to `__hadd2`/`__hsub2` on `nv_bfloat162`).

**Evidence Boundary (Rule 6/7):** All SageAttention numbers above are *optimistic idealized upper bounds* from static source inspection (`COULD NOT LOOK`: no `sm_75` port built or executed because the ceiling itself fails ROI). **VERDICT: `NO-GO`** unless deploying a dedicated FP16-native non-causal DiT batch pipeline at `N >= 16K` pinned exclusively to T4s.

Charts: `charts/humming_sm75_precision_ladder.png` and `charts/sage_attention_amdahl_roofline.png`.
