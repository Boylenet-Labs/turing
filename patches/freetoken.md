# feat(qsa): add sm_75 tensor core backend and 64 KiB SMEM clamp

> **Upstream Readiness Triage:** **`SPLIT_PR` (backend -> issue)** — Per upstream policy (*"One change per PR"*, *"Features not on the Roadmap should start as an issue"*, and *"pure agent PRs are closed"*): split the tiny `attend.py` 64 KiB `BLOCK_N` Triton clamp (plus the separate `OutOfResources` extend-tile SMEM clamp reproduced when serving `Qwen3-1.7B` on `sm_75`) into its own focused PR; pitch the `2,473`-line standalone `qsa_sm75_tc` backend (currently zero production callers in model code, not on Roadmap `#79`) as an issue first. Human author must understand, run on real hardware, and defend every line. Use **`Assisted-by:`** (NOT `Co-authored-by:`) if adding commit attribution.

## Summary

Addresses Turing (`sm_75`) support requested in Issue #446 and the `tl.dot` scalar-FMA bottleneck reported for RTX 2080 / Turing `qsa_sparse` (`head_dim=256`) in Issue #663 (`10` files changed, **`+2,473 / -5`**):

1. **Vendored Apache-2.0 `sm_75` Tensor Core QSA prefill extension (`python/freetoken/kernel/cuda/qsa_sm75_tc/`):** inline-PTX `mma.sync.aligned.m16n8k8` + `ldmatrix.sync.aligned.m8n8.x4(.trans)`, `32,768 B` static SMEM (2 CTAs/SM inside 64 KiB, zero opt-in), FP16 + fused `K8V5` dequantization, optional `fp16_acc_pv=True` for GeForce RTX 20xx. *(License note: verify original-vs-vendored Apache-2.0 attribution header consistency before upstreaming.)*
2. **Env-gated & capability-gated dispatch (`FREETOKEN_QSA_SM75_TC`):** stdlib-only `dispatch.py`, zero `.item()`/`.cpu()` syncs.
3. **`sm_75` 64 KiB SMEM safety clamp in `python/freetoken/kernel/triton/qsa/attend.py`:** clamps `BLOCK_N` down to `16` until `2 * num_stages * block_n * head_dim * elem_bytes + 2048 <= smem_budget`, zero impact on `sm_80+` or ROCm.
4. **Honest scope boundary:** `qsa_sm75_tc` consumes **block-level** `block_indices`/`block_counts`, whereas upstream `qsa_sparse_paged_attention` consumes **token-level** `logical_indices`. Because they are not interchangeable without changing semantics, `qsa_sparse_paged_attention` remains on SMEM-clamped Triton. No production caller is wired in this branch.

## Measured Hardware Receipts (`head_dim=256`, `sm_75`)

Environment: PyTorch `2.11.0+cu128`, CUDA `12.8`, Triton `3.6.0` (where `tl.dot` on `sm_75` emits scalar FP16 FMA with 0 Tensor Core `mma` instructions).

- **Important baseline note:** The standalone kernel receipts below compare against the `BLOCK_M=16, BLOCK_N=16, num_warps=4, num_stages=2` Triton baseline (chosen to fit Turing's 64 KiB SMEM); note that **dense PyTorch SDPA still beats sparse `qsa_sm75_tc` on 3 of 5 T4 rows** (`tq512_sel16_gqa8_causal`, `tq1024_sel32_gqa8_causal`, `tq2048_sel32_gqa8_causal`) and 2 of 5 RTX 2080 Ti rows where the effective KV window is small.
- All `52/52` standalone verification checks passed on both GPUs (`rel_l2 <= 0.000361`, `cos_sim >= 0.99999982`, `cuda_graph_capture: PASS`):
  - **Tesla T4:** `12.25x–52.12x` FP16 (`20.16 TF` @ `tq1024_sel16_dense_causal`, `2.62x` vs dense SDPA), `13.91x–24.43x` K8V5.
  - **RTX 2080 Ti:** `20.59x–37.46x` FP16 (`48.78 TF` @ `tq1024_sel32_gqa8_noncausal`, `2.37x` vs dense SDPA), `22.30x–40.16x` K8V5.
- **Serving-level root cause found, fixed & dual-GPU A/B verified (`Qwen3-1.7B`, dense Triton attention — NOT QSA):** both upstream `main` (`7406070`) and `c1574b3` (`tc=0` & `tc=1`) crash identically during `_warmup_prefill()` on **both RTX 2080 Ti and Tesla T4** with **`OutOfResources: out of resource: shared memory, Required: 98304, Hardware limit: 65536`**.
  - **Root cause:** `python/freetoken/kernel/triton/attention.py:162-163` (`_select_extend_tile`) unconditionally returned `(128, 64)` when `head_dim <= 128` without checking `fits(128, 64)` (`hd=96/128`: `(128, 64)` = `98,304 B` FAIL -> `(64, 32)` = `49,152 B` OK).
  - **Minimal standalone branch (`fix/sm75-extend-tile-smem`, commit `c50c63ebd573d56fac43ab54c898a6c768dec71d`, 2 files `+23/-3`, `Assisted-by: Antigravity`, layered variant `439be9a1800a189105993cc36acfdc6c248545cc`):** RED->GREEN `test_select_extend_tile_is_shared_memory_aware` (`5 failed, 13 passed` -> **`18 passed`**). Preserves `sm_89`/`A100`/`H100` byte-identically.
  - **Dual-GPU `ft serve` + `ft bench serve` (`in=512, c=1..8`):** **`582.5` out tok/s** on RTX 2080 Ti (`out=128`, `8.49 GiB`, `TPOT=10.9 ms`) and **`181.3` out tok/s** on Tesla T4 (`out=64`, `11.37 GiB`, `TPOT=27.6 ms`, `thermal_pure=True`), byte-exact cross-GPU SHA-256 parity.
  - **ABI & kernel-level supplement (`cu128`, separate from `ft bench serve`):** `qsa_sm75_tc/_ext.so` links `libcudart.so.12`, so inside `cu130` venv it cleanly falls back; under `cu128` (`tq=256`), `tc1` runs **`85.58x`** (2080 Ti) / **`39.36x`** (T4) vs the pure-Python reference fallback loop (NOT Triton). End-to-end `ft bench serve` A/B numbers for **QSA** remain pending (no fitting 11–16 GiB pretrained QSA model available).

## Files Changed (`10` files, `+2,473 / -5`)

- `python/freetoken/kernel/cuda/__init__.py` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/README.md` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/__init__.py` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/binding.cpp` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/dispatch.py` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/qsa_sm75_tc.cu` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/qsa_sm75_tc.cuh` (new)
- `python/freetoken/kernel/cuda/qsa_sm75_tc/setup.py` (new)
- `python/freetoken/kernel/triton/qsa/attend.py` (modified: `sm_75` 64 KiB SMEM clamp + one-time notice; tidy blank-line/import/re-export diff before PR)
- `tests/test_qsa_sm75_tc_dispatch.py` (new: `32` CPU tests + `1` optional CUDA test)

## Verification

- `python3 -m py_compile` and `ruff check` on all 6 added/modified Python files: passed.
- `pytest --noconftest tests/test_qsa_sm75_tc_dispatch.py -v`: `32 passed, 1 skipped` (CUDA test skips cleanly when `torch`/CUDA/`_ext` are absent).
- **Pending before upstream PR:** split `attend.py` clamp cleanly, run `pytest tests/models/qwen4_exp/test_qsa_backend.py tests/models/qwen4_exp/test_qsa_kernels.py` on `sm_75` and `sm_80+`, and file `qsa_sm75_tc` backend proposal as an issue.
