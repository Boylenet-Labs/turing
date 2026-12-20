# Changelog

All notable changes to **Boylenet Turing** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Reproducible quick-start guide (`docs/QUICKSTART.md`), receipt-grounded hardware compatibility matrix (`docs/HARDWARE_COMPATIBILITY.md`), benchmark verification script (`scripts/verify_benchmarks.py`) with SHA-256 manifest (`benchmarks/receipts/SHA256SUMS`), and `.github/workflows/benchmark-verify.yml`.
- Repository-local governance and metadata pack: `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, YAML GitHub issue forms (`.github/ISSUE_TEMPLATE/`), and `.github/PULL_REQUEST_TEMPLATE.md`.
- Initial showcase scaffold (`287a06d`) with `sm_75` CUDA kernels (`qsa_sm75_tc`), `mag-roce-kv` Rust/C transport prototype, technical writeups, charts, and preserved `NO-GO` proofs.
- Live M2 25GbE RoCEv2 receipts, T4 Humming/ExLlamaV3 proofs, Triton `sm_75` PTX reproducer, and cross-repository links (`7b6f7e7`).
- E2E LLM (`RTX 2080 Ti` / `Tesla T4`), ExLlamaV3 `2080 Ti`, `46.5G` RoCEv2, 3-node Arc Vulkan, and T4 FlashInfer/CTranslate2 benchmark receipts (PR #1, `18d94db`).
- P0-D audit, P0-A 3-way attribution, P0-C crossover, P1-A 4-engine serving, and P1-B evidence receipts (PR #2, `da38d62`).
- CI pipeline running OPSEC hygiene check, `ruff`, `pytest` integrity and README-vs-receipt consistency tests, and `cargo test` for `mag-roce-kv`.

### Changed

- Standardized Boylenet project names and added the Boylenet Turing tagline in `README.md` (PR #3, `34358e5`).
- Added CI and Apache-2.0 license badges alongside documentation navigation links in `README.md`.

[Unreleased]: https://github.com/mcboyle/boylenet-turing/compare/main...HEAD
