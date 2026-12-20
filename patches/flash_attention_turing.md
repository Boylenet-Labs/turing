# fix(sm75): stream propagation, exact SMEM sizing, cached attrs, input guards, and exp2f softmax

> **Upstream Readiness Triage:** **`SPLIT_PR` (blocked)** — Do not open upstream as one bundle until **(1)** upstream adds a repository **`LICENSE`** file (currently absent), **(2)** the **`head_dim=256` rejection** is coordinated with open upstream **PR #27** (`Add support for head_dim = 256`, which touches the same `flash_api.cpp` entry checks), and **(3)** the 6 independent fixes are split into focused PRs (stream propagation & CUDAGraph fix first).

## Summary

Addresses six correctness and performance issues in the `sm_75` FP16 FlashAttention-2 extension on branch `fix/sm75-stream-smem-guards-perf` (base `9ef98fc`, commit **`4558dc3`**, superseding earlier CPU-only commit `34a5ca6`):

1. **Current CUDA stream propagation (fixes CUDA Graphs & multi-stream corruption):** Adds `cudaStream_t stream` to `Flash_fwd_params`, enters `c10::cuda::CUDAGuard(q.device())`, sets `params.stream = at::cuda::getCurrentCUDAStream().stream()` across `mha_fwd`, `mha_bwd`, `mha_varlen_fwd`, and `mha_varlen_bwd`, and passes `params.stream` to every forward/backward kernel launch.
2. **Exact dynamic SMEM sizing:** Replaces hardcoded `65,536 B` with compile-time exact sizes — Forward: **`32,768 B`** (`hdim=64`), **`36,864 B`** (`hdim=96`), **`49,152 B`** (`hdim=128`); Backward: `40,960 B` (`hdim=64`), `53,248 B` (`hdim=96`), `65,536 B` (`hdim=128`). Verified at runtime via profiler on both RTX 2080 Ti and Tesla T4. *(Note: `fwd hd=64` remains register-limited at 234–254 regs/thread × 256 threads = 1 CTA/SM even after halving SMEM.)*
3. **One-time per-specialization per-device `cudaFuncSetAttribute` cache:** Lock-free atomic acquire/release fast path keyed by specialization, `KernelKind`, and device index; cuts repeated attribute calls over 20 iterations from **`20 -> 0`**.
4. **Skip unnecessary `torch::zeros` on fully overwritten buffers:** Preserves zero-init only where kernels can early-return (`seqlen_k == 0`, causal `seqlen_q > seqlen_k`, varlen padding tails).
5. **Input validation guards & latent varlen backward fix:** Rejects unsupported `head_dim` (e.g. `256` — **coordinate with open PR #27**), `float32`/`bfloat16`, CPU tensors, and non-contiguous transposed BHSD layouts (previously silently returning zeros or corrupted outputs). Adds `&& params.cu_seqlens_k == nullptr` to backward `is_even_MN`.
6. **Forward online softmax & epilogue micro-optimizations:** Pre-multiplies `softmax_scale_log2` on host, replaces `expf` with `exp2f`, hoists `row_scale[i]`, and multiplies by `1.0f / rL[i]`.

## Live Hardware Verification (3-Way Attribution: `A_sdpa` / `A_sdpa_eff` / `B_upstream` / `C_patched`)

Built with `nvcc 12.4.131`, `g++-13`, `PyTorch 2.11.0+cu128`, CUDA `12.8`, `-arch=sm_75 -O3 --use_fast_math --ptxas-options=-v` (zero local-memory spills across all 42 compiled kernels in both builds).

### Correctness, Stream Isolation & CUDAGraphs (Both RTX 2080 Ti & Tesla T4)

| Check | Upstream `ssiu` (`B`, `9ef98fc`) | Patched Fork (`C`, `4558dc3`) |
| --- | :---: | :---: |
| `async_stream_isolated_pass` | **`False`** (leaks to default stream `7`) | **`True`** (stays on caller stream `45`) |
| CUDAGraph `fwd` mutation tracking | **`0 / 6`** | **`6 / 6`** |
| Forced 28L `Qwen3-1.7B` prefill CUDAGraph (`FORCED28`, both GPUs, `c=1..8`) | `tracks_input_mutation = 0/4` (`NaN`/stale) | **`tracks_input_mutation = 4/4`** (`13,224.8` / `3,433.1 pp tok/s`) |
| `StaticCache` CUDAGraph `c=8` decode (`out tok/s`, both GPUs; *not fork-exclusive — `B_upstream` matches*) | `541.8` (2080 Ti) / `176.4` (T4, `80°C`) | **`4.43x`** 2080 Ti (`122.2 -> 541.2`, `4.72 GiB`) / **`1.72x`** T4 (`94.9 -> 163.0`, `4.59 GiB`, `83°C / 617.3 MHz` dynamic drop) |
| Dynamic SMEM `hd=64` / `hd=128` (profiler) | `65,536 B` / `65,536 B` | **`32,768 B` / `49,152 B`** |
| Repeated `cudaFuncSetAttribute` (20 warm iters) | `20` | **`0`** |
| `head_dim=256` guard (silent all-zero bug on `B`) | `raised = False` (silent zeros) | **`raised = True`** (`RuntimeError`) |

### Performance Attribution (`residual_ge80c_or_throttled_after_rerun_count = 0` on P0-A; P0-A/P1-A thermal caveats disclosed below)

- **Pretrained `Qwen/Qwen3-1.7B` FP16 (`S=4096`, RTX 2080 Ti):**
  - `A_sdpa` (MATH fallback): `1,217.67 ms` (`3,363.8 pp tok/s`, `5,900.79 MiB`)
  - `A_sdpa_eff` (`repeat_interleave`): `358.10 ms` (`11,438.0 pp tok/s`, `3,504.73 MiB`)
  - `B_upstream` (`ssiu`, `9ef98fc`): **`340.06 ms` (`12,045.0 pp tok/s`, `3.5808x` vs `A_sdpa`, `1.0531x` vs `A_sdpa_eff`, `3,500.73 MiB`)**
  - `C_patched` (`4558dc3`): **`337.47 ms` (`12,137.2 pp tok/s`, `3.6082x` vs `A_sdpa`, `1.0611x` vs `A_sdpa_eff`, `+0.77%` / `1.0077x` vs `B_upstream`)**; VRAM saved = **`-2.34 GiB` (`-2,400.1 MiB`)**.
  - Across `S=2048..16384`: `C_patched` beats `B_upstream` by **`+0.58%` to `+0.88%`** (`S=8192`: `3,710.79 MiB = 3.62 GiB`, `A_sdpa` = `SKIPPED_VRAM_SPILL`).
- **Pretrained `Qwen/Qwen3-1.7B` FP16 (Tesla T4, `residual_ge80c_or_throttled_after_rerun_count = 0`; 76 pre-cool throttled trials archived honestly incl. fake `10.89x` at `84°C / 300 MHz`; caveat: 19/23 accepted prefill rows started `>66°C` up to `73°C`, 22/23 `SwPowerCap`):**
  - `S=4096`: `A_sdpa = 3,840.05 ms`, `A_sdpa_eff = 1,116.84 ms`, `B_upstream = 1,059.40 ms`, `C_patched = 1,045.87 ms` (**`C/A = 3.6716x`**, **`C/A_eff = 1.0679x`**, **`C/B = 1.0129x`**, **`-2.34 GiB` vs `A_sdpa`**; `0.00 MiB` `C` vs `B`).
  - `S=8192`: `A_sdpa = 14,863.45 ms` (`76°C`) -> `C_patched = 2,310.82 ms` (**`C/A = 6.4321x`**, **`C/A_eff = 1.1153x`**, **`C/B = 1.0017x`**).
  - `S=16384`: `A_sdpa = SKIPPED_VRAM_SPILL`, `A_sdpa_eff = 7,366.72 ms`, `B_upstream = 5,856.75 ms`, `C_patched = 5,887.34 ms` (**`C/A_eff = 1.2513x`**, `C/B = 0.9948x`).
- **Quality & Guard Matrix (Both GPUs):**
  - `3,123`-token multi-passage PPL (`3,122` scored, identical on T4 & 2080 Ti): `A_sdpa = 30.9371`, `A_sdpa_eff = 30.9371`, `B_upstream = 30.9389`, `C_patched = 30.9388`.
  - `128/128` `C_vs_B` greedy token parity across all 5 prompts on both GPUs; guards **`2/7 -> 7/7` PASS** (upstream already passed `fwd_causal_sq_gt_sk_nan_poison` & `fwd_cpu_tensor`; Fork #1 fixes `hd=256`, non-contig, `fp32`, `bf16`, and `fp16 lse`).
  - **Decode discovery (`T_q=1`):** `A_sdpa_eff` `repeat_interleave` lifts T4 decode **`+9.9%–24.0%`** (`18.56–19.06` short / `15.60` `S=4096` vs `16.67–16.95` / `12.70` `A_sdpa`).
- **54 kernel shapes (`C_patched / B_upstream`, 18 rows per `D`):**
  - RTX 2080 Ti: `D=64` `1.01x–1.78x` (**med `1.0293x`**, bimodal `B` latency `-43.87%` @ `B=1, S=512, D=64` noncausal), `D=96` `1.01x–1.57x` (**med `1.0508x`**), `D=128` `0.90x–1.22x` (**med `1.0292x`**).
  - Tesla T4: `D=64` **med `1.0324x`**, `D=96` **med `1.0739x`**, `D=128` **med `1.0418x`** (`B=1` causal highlights: `D=96 S=512` `1.249x`, `D=128 S=4096` `1.062x`, `B=4`: `1.039x`).
  - Tiny dispatch (`S=64, D=64`, 500 calls): **`1.97x`** on 2080 Ti (`64.56 -> 32.73 µs`), **`1.40x`** on T4 (`76.18 -> 54.42 µs`).

## Notes / Out of Scope
- Upstream repository currently has **no `LICENSE` file** — clarify licensing before external patch submission.
- Open upstream **PR #27** adds `head_dim=256` support and touches `flash_api.cpp` entry checks; rebase/drop the `head_dim=256` rejection if PR #27 merges first.
- Serving features (`kv_cache`, paged `block_table`, split-KV decode, sliding window, softcap) remain out of scope.
