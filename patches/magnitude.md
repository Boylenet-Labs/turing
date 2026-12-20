# feat(seismic-cuda): add Layer-1 Turing `sm_75` PTX emission support

> **Upstream Readiness Triage:** **`TWEAK_FIRST`** — Before opening an upstream PR: **(1)** the contributor must write the summary in their own words (no AI-drafted placeholder section), and **(2)** run **`ptxas -arch=sm_75`** plus a live Tesla T4 check on the emitted PTX (confirming admission lowering does not route Turing into Layer-3 NVRTC failures).

## Summary

Magnitude currently gates CUDA admission at Ampere (`sm_80`), preventing Turing GPUs (`sm_75` — e.g. Tesla T4, RTX 20xx) from emitting valid `seismic-cuda` PTX even though Turing supports PTX 7.1, `mma.sync.aligned.m16n8k8`, and IEEE-equivalent software BF16 conversion. This PR adds **Layer 1 (`seismic-cuda` PTX emission) only**, keeping all `sm_80+` and `sm_100f` output byte-identical while continuing to reject Volta (`sm_70`) and pre-CUDA-12 drivers. Layer 2 (`seismic-collectives`) and Layer 3 (NVRTC `.cu`/`.cuh` model kernels & `coverage.rs`) remain out of scope for follow-up PRs.

- **Labels:** `type: feature request` (or enhancement), `os: linux`, `backend: cuda`
- **Changeset:** `.changeset/feat-seismic-cuda-sm75-layer1.md` (`"@magnitudedev/cli": patch`)
- **Base branch:** `main` @ `00fe9bead73ec1649b7473d3dd7aeecd298c4a85`
- **Fork commit:** `0d44acf24c3adfd666b8d01dac180a106cd057f4`

---

## Technical Details (AI-Assisted)

### Changes

- **`inference/seismic/backends/cuda/src/profile.rs`:** adds `ComputeCapability::SM75`, lowers `admit_device_with` floor from `SM80` to `SM75` (still rejecting `sm_70` and pre-CUDA-12 drivers), adds `PtxTarget::TURING` (`.version 7.1`, `.target sm_75`), updates `probe_source` `probe_matrix` to emit `2x mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` when `target.architecture < 80`, and passes `compute_capability` to `graph_cost::probe_graph_support`.
- **`inference/seismic/backends/cuda/src/executor.rs`:** stores `compute_capability` from `profile::describe` on `Device` (`pub(crate) fn compute_capability(&self)`).
- **`inference/seismic/backends/cuda/src/graph_cost.rs`:** adds `KERNEL_TURING` (`.version 7.1`, `.target sm_75`) and `kernel_for(compute_capability)`.
- **`inference/seismic/backends/cuda/src/ptx.rs`:** adds `emit_bf16_to_f32` (16-bit left shift) and `emit_f32_to_bf16_u16` (IEEE 754 RN-even with quiet-NaN preservation) gated on `target.architecture < 80` at every `cvt.*bf16` site; emits `2x mma.sync.aligned.m16n8k8` for `DType::F16` and F32-accumulated `matrix_bf16_soft` for `DType::BF16`; adjusts `operation_temp_bound` strictly for `architecture < 80`.
- **`.changeset/feat-seismic-cuda-sm75-layer1.md`:** single-line patch changeset for `@magnitudedev/cli`.
- **`inference/seismic/backends/cuda/src/nvrtc.rs`:** unchanged (`select_target(75, supported)` already resolves to `Cubin { architecture: 75 }`).

### Scope / Hardware Verification Gap

- **Layer 1 only.** Layer 2 (`seismic-collectives`) and Layer 3 (NVRTC `.cu`/`.cuh` model kernels using `cp.async`, `redux.sync`, `m16n8k16`, `s8` MMA) are **not** included.
- **Unrun checks:** Neither **`ptxas -arch=sm_75`** nor live **Tesla T4** execution of emitted `sm_75` PTX has been run yet. Before merging, verify that lowering the admission floor cannot route a Turing GPU into NVRTC compilation errors on Layer-3 kernels (keeping `compatibility.md` routing Turing to Vulkan until Layers 2 and 3 land).

### Test Plan (CPU Verification)

- Rebased cleanly onto `main` @ `00fe9bead73ec1649b7473d3dd7aeecd298c4a85` (`0` conflicts).
- `cargo test -p seismic-cuda --lib` (`rustc 1.91.1`): **`117 passed; 0 failed; 3 ignored`** (the 3 ignored tests are live GPU driver measurement probes).
- `cargo clippy -p seismic-cuda --all-targets --no-deps`: **0 errors**.
- `cargo clippy -p seismic-cuda --all-targets --no-deps -- -D clippy::large_stack_frames`: **0 errors**.
- `cargo clippy -p seismic-cuda --all-targets --no-deps -- -D warnings`: 36 pre-existing warnings in upstream baseline (12 inside the 4 touched files, blamed to pre-existing ancestor `c4b98800`); **0 new warnings introduced**.
- Unit tests cover `SM75`/`SM70`/pre-CUDA-12 admission, `PtxTarget::TURING` & `KERNEL_TURING` headers, `2x mma.sync.aligned.m16n8k8` with zero `m16n8k16`/`.bf16` on `sm_75` (native retained on `sm_80`), and IEEE 754 RN-even + NaN-preservation edge cases.

### AI Usage Disclosure

Per `CONTRIBUTING.md`, AI assistance was used to draft the technical breakdown, generate and rebase the patch, add the changeset file, and run CPU tests/clippy. A contributor-authored summary (in their own voice) and `ptxas -arch=sm_75` / live T4 validation are required before submitting this PR upstream.
