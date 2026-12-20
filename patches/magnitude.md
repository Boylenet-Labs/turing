# feat(seismic-cuda): add Layer-1 Turing `sm_75` PTX emission support

## Summary

Adds Layer-1 Turing (`sm_75`, e.g. Tesla T4, RTX 20xx) support to `seismic-cuda` PTX emission while leaving all `sm_80+` and `sm_100f` codegen bit-identical, and keeping Volta (`sm_70`) and pre-CUDA-12 drivers rejected.

### Changes

- **`inference/seismic/backends/cuda/src/profile.rs`**:
  - Added `ComputeCapability::SM75` (`7.5`) and lowered the admission floor in `admit_device_with` from `SM80` to `SM75` (still rejecting `sm_70` and pre-CUDA-12 drivers before NVRTC/graph probes).
  - Added `PtxTarget::TURING` (`.version 7.1`, `.target sm_75`, `PtxFeatureSet::Baseline`) and `select_ptx_target` selecting `TURING` when `compute_capability < SM80`.
  - Updated `probe_source` `probe_matrix` to emit `2x mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`{%a0,%a1},{%b0}` then `{%a2,%a3},{%b1}`) when `target.architecture < 80`, keeping `m16n8k16` unchanged on `sm_80+`.
  - Passed `compute_capability` to `graph_cost::probe_graph_support`.
- **`inference/seismic/backends/cuda/src/executor.rs`**:
  - Stored `compute_capability` from `profile::describe` on `Device` (`pub(crate) fn compute_capability(&self)`) so `graph_cost::measure` picks the matching probe PTX without an extra driver query.
- **`inference/seismic/backends/cuda/src/graph_cost.rs`**:
  - Added `KERNEL_TURING` (`.version 7.1`, `.target sm_75`) and `kernel_for(compute_capability)` selecting `KERNEL_TURING` for `cc < SM80` and keeping `KERNEL` (`sm_80`) unchanged for `SM80+`.
- **`inference/seismic/backends/cuda/src/ptx.rs`**:
  - Added `emit_bf16_to_f32` (exact 16-bit left shift) and `emit_f32_to_bf16_u16` (IEEE 754 round-to-nearest-even with explicit quiet-NaN preservation so signaling/all-1s NaNs never collapse to `±Inf` or `-0.0`), gated on `target.architecture < 80` at every `cvt.*bf16` site: `store_repack_value`, `matrix_load_f32`, `matrix_store_f32`, `numeric_operand`, `publish_numeric`, and `PtxDecode::cast`.
  - In `Emitter::matrix()`: for `DType::F16` on `architecture < 80`, emits `2x mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` reusing the identical warp-lane fragment layout (`{a0,a1},{b0}` into `%mid`, then `{a2,a3},{b1}` into `%next`); for `DType::BF16` on `architecture < 80`, dispatches to exact F32-accumulated `matrix_bf16_soft`.
  - Adjusted `operation_temp_bound` strictly for `architecture < 80` (`Fma`/`VectorFma`, dense repack values, and `MatrixMatmul`/`MatrixMatmulAdd`) so `sm_80+` register headers remain byte-for-byte unchanged.
- **`inference/seismic/backends/cuda/src/nvrtc.rs`**: No changes needed (`select_target(75, supported)` already resolves to `Cubin { architecture: 75 }`).

### Scope / Caveats

- This PR covers **Layer 1 (`seismic-cuda` PTX emission)** only.
- **Not yet covered (follow-up PRs):**
  - Layer 2: `seismic-collectives` (`collectives/src/kernels.rs` still targets `sm_80` and uses native `cvt.rn.bf16.f32`).
  - Layer 3: NVRTC `.cu`/`.cuh` model kernels (`cp.async`, `redux.sync`, `m16n8k16`, `s8` MMA) and `coverage.rs`, so end-to-end CUDA LLM execution on Turing is not yet enabled; `compatibility.md` continues to route T4 to Vulkan until Layers 2 and 3 land.
- All unit tests ran without a physical Turing GPU; `ptxas` validation and live Tesla T4 execution of emitted `sm_75` PTX remain to be run as part of hardware verification.

## Test Plan

- `cargo check -p seismic-cuda --tests` — exit 0, zero new warnings in modified files.
- `cargo test -p seismic-cuda --lib` — **117 passed; 0 failed; 3 ignored** (the 3 ignored tests are live GPU driver measurement probes).
- `cargo test -p seismic-cuda` — **117 passed; 0 failed; 3 ignored** (doc-tests: 0).
- New unit tests verify:
  - `SM75` admitted, `SM70` rejected, pre-CUDA-12 driver rejected for both `SM89` and `SM75`.
  - `PtxTarget::TURING.header()` emits `.version 7.1\n.target sm_75\n.address_size 64\n` and `select_ptx_target` selects `TURING` / `BASELINE` / `BLACKWELL_100_FAMILY` accurately.
  - `KERNEL_TURING` / `KERNEL` headers and `kernel_for` selection.
  - `probe_source(PtxTarget::TURING)` emits 2× `mma.sync.aligned.m16n8k8` and zero `m16n8k16`/`.bf16`, while `PtxTarget::BASELINE` retains 1× `m16n8k16`.
  - Emitted `sm_75` PTX for F16 matrix, BF16 matrix, BF16 scalar add, dense repack, and `PtxDecode::cast` contains zero `.bf16` and zero `m16n8k16` instructions, stays within `temp_bound`, while `sm_80` retains native `m16n8k16` and `cvt.*.bf16`.
  - IEEE 754 RN-even and NaN-preservation edge cases (`+0/-0`, `±Inf`, `±sNaN`, all-1s NaN, max/min finite overflow, halfway ties to even/odd, subnormals) for the software BF16 conversion bit sequence.
