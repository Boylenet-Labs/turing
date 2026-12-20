# Quick Start — Boylenet Turing

Reproducible offline verification of all receipts, charts, consistency checks, and Rust codec tests (zero GPU required), plus pointers to optional CUDA/RoCEv2 reproducers.

## Prerequisites

- Python `>= 3.10` with `pytest`, `ruff`, and `matplotlib` (for chart regeneration).
- Rust toolchain (`cargo`, `rust-version = "1.91"` declared in `transport/mag_roce_kv/Cargo.toml`) for `mag-roce-kv` unit tests.
- Optional GPU execution: NVIDIA Turing (`sm_75`) GPU (RTX 2080 Ti or Tesla T4), CUDA `12.8`, PyTorch `2.11.0+cu128`.

## 1. Clone & Install Verification Tools

```bash
git clone https://github.com/mcboyle/boylenet-turing.git
cd boylenet-turing
python3 -m venv .venv
.venv/bin/python -m pip install pytest ruff matplotlib
```

## 2. Run Repository Integrity, Consistency, Receipt & OPSEC Checks

```bash
# OPSEC & symlink hygiene gate
.venv/bin/python .github/scripts/opsec_hygiene_check.py

# Receipt schema, SHA-256 manifest, binary MiB/GiB & OPSEC verification (+ positive controls)
.venv/bin/python scripts/verify_benchmarks.py --self-test
.venv/bin/python scripts/verify_benchmarks.py

# Lint & pytest integrity + README-vs-receipt recalculation suites
.venv/bin/ruff check benchmarks/generate_charts.py tests/test_repo_integrity.py tests/test_readme_receipt_consistency.py scripts/verify_benchmarks.py
.venv/bin/pytest -v tests/test_repo_integrity.py tests/test_readme_receipt_consistency.py
```

## 3. Run Standalone Rust KV-Slab Codec & Transport Tests

```bash
cargo test --manifest-path transport/mag_roce_kv/Cargo.toml
```

## 4. Regenerate Publication Charts from Receipts

```bash
.venv/bin/python benchmarks/generate_charts.py
```

## 5. Optional GPU Reproducers

- **Triton `sm_75` scalar-FMA `tl.dot` reproducer:** `reproducers/triton_sm75_tl_dot/README.md`
- **Sparse QSA Tensor Core extension (`m16n8k8`):** `kernels/qsa_sm75_tc/README.md`
- **25GbE RoCEv2 KV-slab bench:** `transport/mag_roce_kv/README.md`

See [`docs/HARDWARE_COMPATIBILITY.md`](HARDWARE_COMPATIBILITY.md) for verified silicon, software stacks, and preserved `NO-GO` / `SKIPPED_*` disclosures.
