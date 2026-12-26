# Turing (`sm_75`) Heterogeneous `sigma_perp` KV Allocator, `K1V2-s_cn` (`52 B/kv`), and `512K`/`768K`/`1M` T4 Planner

Code: [`analyzers/hetero_allocator.py`](../analyzers/hetero_allocator.py),
[`transport/mag_roce_kv/src/hetero_bitplane.rs`](../transport/mag_roce_kv/src/hetero_bitplane.rs).
Tests: [`tests/test_sm75_hetero_allocator_and_k1v2.py`](../tests/test_sm75_hetero_allocator_and_k1v2.py),
[`transport/mag_roce_kv/tests/hetero_bitplane_tests.rs`](../transport/mag_roce_kv/tests/hetero_bitplane_tests.rs).

Every quantized format documented here is lossy. Capacity rows are analytical
byte-exact memory budgets; validate model quality on your target workload before
selecting an operating point.

## 1. `K1V2-s_cn` (`52 B/kv`) Asymmetric Codec and Rust Bitplane Parity

At `head_dim = 128`, the four heterogeneous layer formats form an exact
`16 B/kv` (4 `uint32` word) zero-shuffle bitplane ladder:

| Format | K bits | V bits | Key Scale | Value Scale | Words (`uint32`) | Bytes / kv | vs FP16 (`512 B/kv`) |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `K3V2` | `3` (`2+1`) | `2` | Unbiased IP | L2-MMSE | `21` (`12K + 8V + 1H`) | `84` | `6.10x` |
| `K2V2` | `2` | `2` | Unbiased IP / L2 | L2-MMSE / UIP | `17` (`8K + 8V + 1H`) | `68` | `7.53x` |
| `K1V2_CN` | `1` | `2` | Damped `s_cn` | L2-MMSE | `13` (`4K + 8V + 1H`) | **`52`** | `9.85x` |
| `K1V1_CN` | `1` | `1` | Damped `s_cn` | L2-MMSE | `9` (`4K + 4V + 1H`) | `36` | `14.22x` |

`K1V2-s_cn` record layout (`52 B` little-endian at `D = 128`):

| Words (`uint32`) | Contents | Bytes |
| --- | --- | ---: |
| `0..4` | 1-bit sign key codes (`32` elements/word) | `16` |
| `4..12` | 2-bit symmetric odd value codes (`16` elements/word) | `32` |
| `12` | `half2(k_scale_f16, v_scale_f16)` | `4` |

The damped single-L2-norm 1-bit key scale is:

`s_cn = gamma * sqrt(pi / 2) * ||k_mc||_2 / sqrt(D)`

Computed via identical `max_abs`-scaled Euclidean norm arithmetic in both
Python and Rust, `s_cn` performs zero alignment dot-product division (`<k, c>`
is never divided by) and avoids intermediate `x^2` overflow on large-magnitude
inputs. Both Python (`analyzers/hetero_allocator.py`) and Rust
(`transport/mag_roce_kv/src/hetero_bitplane.rs`) are locked to identical
SplitMix64 golden hex vectors across all four formats (`84`, `68`, `52`, and
`36` bytes).

## 2. Zero-Calibration `sigma_perp`-Guided Layer Allocator & Pareto Guidance

Given per-layer analytical orthogonal logit-noise scores
`sigma_perp[l] = gamma * sqrt(pi / 2 - 1) * q_rms[l] * k_mc_rms[l]` (strictly
finite positive, no calibration pass required), `allocate_hetero_layers` ranks
layers deterministically by `(-sigma_perp[l], l)` and assigns higher-precision
formats to the most noise-sensitive layers first.

Honest Pareto operating rule:

- **When `>= 68 B/kv` fits in VRAM (at `D = 128`):** prefer
  **`uniform_k2v2` (`68 B/kv`)**. Based on E52 4K PPL and 512K latency
  measurements, keeping every layer on 2-bit keys avoids 1-bit orthogonal
  key-noise cliffs; validate quality on your target model and context length.
- **When `uniform_k2v2` OOMs (`48–64 B/kv` regime at `D = 128`):** use
  `sigma_perp`-guided heterogeneous schedules
  (`top25_k3v2_mid50_k2v2_bot25_k1v1 = 64 B/kv`,
  `top50_k3v2_bot50_k1v1 = 60 B/kv`, `top25_k3v2_bot75_k1v1 = 48 B/kv`) or
  `uniform_k1v2_cn = 52 B/kv`, protecting top-`sigma_perp` layers with 3-bit or
  2-bit keys while compressing low-`sigma_perp` layers to 1-bit `s_cn` keys.
  In target-budget mode (`target_bytes_per_kv`), the allocator monotonically
  reduces 1-bit key layer count as budget increases from `36` to `68 B/kv`
  (while `top50_k3v2_bot50_k1v1` remains available via explicit preset
  selection).

## 3. `512K` / `768K` / `1M` Mixed-Precision Tesla T4 Residency Planner

For **Llama-3-8B** (`32` layers, `8` KV heads, `D = 128`) on **Tesla T4**
(`15,095.1 MiB` usable / `15,360.0 MiB` reported):

- **W4 decoder weights (without FP16 embeddings):** `3,536.0 MiB`
- **Untied FP16 `embed_tokens + lm_head` boundary:**
  `2 x 128,256 x 4,096 x 2 B = 2,004.0 MiB` (`1.957 GiB`) — **always explicitly
  modeled and disclosed** (`3,536.0 + 2,004.0 = 5,540.0 MiB` total weights with
  FP16 embeddings resident).
- **Default runtime overhead + hot FP16 window (`1,024` tokens):**
  `512.0 MiB + 128.0 MiB = 640.0 MiB`.

| Schedule | Avg B/kv | `512K` Cold KV | `512K` Fits T4 (No-Emb / +2,004 MiB) | `768K` Cold KV | `768K` Fits T4 (No-Emb / +2,004 MiB) | `1M` Cold KV | `1M` Fits T4 (No-Emb / +2,004 MiB) |
| --- | ---: | ---: | :---: | ---: | :---: | ---: | :---: |
| `uniform_k2v2` | `68.0` | `8,704.0 MiB` (`8.500 GiB`) | `True / True` | `13,056.0 MiB` (`12.750 GiB`) | `False / False` | `17,408.0 MiB` (`17.000 GiB`) | `False / False` |
| `top25_k3v2_mid50_k2v2_bot25_k1v1` | `64.0` | `8,192.0 MiB` (`8.000 GiB`) | `True / True` | `12,288.0 MiB` (`12.000 GiB`) | `False / False` | `16,384.0 MiB` (`16.000 GiB`) | `False / False` |
| `top50_k3v2_bot50_k1v1` | `60.0` | `7,680.0 MiB` (`7.500 GiB`) | `True / True` | `11,520.0 MiB` (`11.250 GiB`) | `False / False` | `15,360.0 MiB` (`15.000 GiB`) | `False / False` |
| `uniform_k1v2_cn` | `52.0` | `6,656.0 MiB` (`6.500 GiB`) | `True / True` | **`9,984.0 MiB` (`9.750 GiB`)** | **`True / False`** | `13,312.0 MiB` (`13.000 GiB`) | `False / False` |
| `top25_k3v2_bot75_k1v1` | `48.0` | `6,144.0 MiB` (`6.000 GiB`) | `True / True` | **`9,216.0 MiB` (`9.000 GiB`)** | **`True / False`** | `12,288.0 MiB` (`12.000 GiB`) | `False / False` |
| `uniform_k1v1_cn` | `36.0` | `4,608.0 MiB` (`4.500 GiB`) | `True / True` | `6,912.0 MiB` (`6.750 GiB`) | `True / True` | `9,216.0 MiB` (`9.000 GiB`) | **`True / False`** |

Key boundary disclosures:

- At `512K` with a `1,024`-token hot FP16 window, `uniform_k2v2` (`14,884.0 MiB`)
  fits Tesla T4 even with the `2,004.0 MiB` untied FP16 embeddings resident; with
  a `4,096`-token hot window (`512.0 MiB`), `uniform_k2v2` reaches `15,268.0 MiB`
  (exceeding usable T4 `15,095.1 MiB`), and `top25_k3v2_mid50_k2v2_bot25_k1v1`
  (`64 B/kv`, `14,756.0 MiB`) fits with FP16 embeddings resident.
- At `768K`, `48 B/kv` (`9,216.0 MiB` = `9.000 GiB` cold KV) and `52 B/kv`
  (`9,984.0 MiB` = `9.750 GiB` cold KV) fit Tesla T4 **only when the `2,004.0 MiB`
  untied FP16 `embed_tokens + lm_head` weights are offloaded or quantized**
  (`13,392.0 MiB` and `14,160.0 MiB` without FP16 embeddings vs `15,396.0 MiB`
  and `16,164.0 MiB` with FP16 embeddings resident).
