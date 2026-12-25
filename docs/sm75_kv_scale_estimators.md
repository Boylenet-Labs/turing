# Turing (`sm_75`) KV Codec: `K3V2` and 1-Bit Scale Estimators

Analytical and synthetic-data results only. Nothing here is a GPU throughput,
model-quality, or perplexity measurement, and every quantized format is lossy.

Code: [`analyzers/sm75_unbiased_kv_codec.py`](../analyzers/sm75_unbiased_kv_codec.py),
[`analyzers/sm75_1bit_scale_estimators.py`](../analyzers/sm75_1bit_scale_estimators.py).
Tests: [`tests/test_sm75_k3v2_and_1bit_estimators.py`](../tests/test_sm75_k3v2_and_1bit_estimators.py).

## `K3V2`: 84 B per key-value head-token at `D=128`

`K3V2` is the byte-for-byte size twin of `K2V3`. The third bitplane goes to keys,
because softmax exponentiates key-logit error.

| Words (`uint32`) | Contents | Bytes |
| --- | --- | ---: |
| `0..8` | key code, low 2 bits | 32 |
| `8..12` | key code, high bit | 16 |
| `12..20` | value code, 2 bits | 32 |
| `20` | `half2(key_scale, value_scale)` | 4 |

Keys use the unbiased inner-product scale `||k||^2 / <k, u>`; values default to
the L2-MMSE scale `<v, u> / ||u||^2`, which gives lower reconstruction error at
2 bits.

For a 32-layer, 8-KV-head, `D=128` model at 512K context, both `K2V3` and `K3V2`
need `10.500 GiB` of KV cache (`6.10x` smaller than FP16). With the planner's
default `5,120 MiB` of weights and runtime overhead the total is `15,872 MiB`,
which does **not** fit a Tesla T4 (`15,095.1 MiB` usable, `15,360.0 MiB`
reported). It needs a smaller static budget.

### The trade-off: neither format dominates

Mean over 30 seeded synthetic heads (48 keys with RoPE-style pair rotation and
two outlier channels, `SignFWHT128` rotation, independent Gaussian values):

| Format | Attention-weight KL (nats) | Relative attention-output error |
| --- | ---: | ---: |
| `K2V3` | `0.112` | **`0.295`** |
| `K3V2` | **`0.019`** | `0.383` |

`K3V2` gets the attention weights much closer. `K2V3` still produces the closer
output here, because its 3-bit values are more precise than 2-bit values. Which
wins on a real model depends on how value error and attention error combine, so
evaluate both. The planner keeps reporting whichever of the two comes first in
format order when they tie on size (`k2v3` by default).

## 1-bit key scale estimators

A key is stored as `c = sign(k)` and one scale `s`. Let
`rho_hat = <k, c> / (||k|| ||c||)`, `s_l2 = <k, c> / ||c||^2`, and
`rho_theory = sqrt(2 / pi)`.

| Estimator | Scale | Norm ratio `s \|\|c\|\| / \|\|k\|\|` |
| --- | --- | --- |
| Unbiased inner product | `\|\|k\|\|^2 / <k, c>` | `1 / rho_hat` (up to `sqrt(D)`) |
| `uip_eb50` | `s_l2 / (0.5 rho_hat^2 + 0.5 rho_theory^2)` | at most `sqrt(pi / 2)` |
| `uip_cn` | `\|\|k\|\| / (rho_theory \|\|c\|\|)` | exactly `sqrt(pi / 2)` |
| Damped, `gamma` | `gamma` times `eb50`, `cn`, or `s_l2` | scaled by `gamma` |
| Damped, `alpha` | `s_l2 (1 + alpha (1/rho_theory^2 - 1))` | at most `pi / 2` |

**Bound.** By AM-GM, `0.5 rho_hat^2 + 0.5 rho_theory^2 >= rho_hat rho_theory`.
The `uip_eb50` norm ratio is `rho_hat / (0.5 rho_hat^2 + 0.5 rho_theory^2)`,
so it is at most `1 / rho_theory`. This is a binary64 bound. Storing the scale
as FP16 adds up to about `2^-11` relative rounding for scales `>= 2^-14`;
smaller scales are subnormal in FP16 and can overshoot the bound by much more,
so normalize keys before storing them.

**Cost.** `uip_eb50`, `uip_cn`, and the damped variants are biased: they do not
reproduce `<k_hat, k> = ||k||^2` for each key.

**Variance.** The `uip_eb50` ratio is flat in `rho_hat` at `rho_theory`, so how
much it reduces variance depends on how close keys sit to that alignment. There
is no single factor. Variance of the norm ratio, unbiased inner product divided
by `uip_eb50`, over 4,000 seeded vectors at `D=128`:

| Keys | No rotation | `SignFWHT128` rotation |
| --- | ---: | ---: |
| Gaussian | `3475x` | not measured |
| Sparse outliers (3% of channels at `9x`) | `24x` | `548x` |
| Log-normal magnitudes | `19x` | `366x` |

## Softmax-invariant key mean-centering

`softmax_i(<q, k_i - mu_k>) = softmax_i(<q, k_i>)`, since `<q, mu_k>` shifts all
logits equally. All keys competing in one softmax must share `mu_k`, so a
streaming cache has to freeze it per block.

## Orthogonal logit noise

Split a constant-norm reconstruction into a part along the key and a part
orthogonal to it: `k_hat = gamma k + gamma t ||k|| e_perp`, with
`t = sqrt(1 / rho_theory^2 - 1)`. For logits `<q, k> / sqrt(D)` and an error
direction isotropic with respect to `q`, the orthogonal term has standard
deviation

`sigma_perp = gamma * sqrt(1 / rho_theory^2 - 1) * q_rms * k_mc_rms`

where `q_rms` and `k_mc_rms` are per-component RMS values and keys are
mean-centred. A seeded Monte Carlo test matches it within 3% on isotropic keys.

`architectural_1bit_feasibility` turns this into an advisory: it asks for
`head_dim >= 128`, `num_kv_heads >= 8`, and `sigma_perp <= 1.0`, and otherwise
suggests `K3V2` (excess noise) or `K2V2` (dimension or head floor missed). These
thresholds are heuristics and have not been validated against model quality.
Damping (`gamma`) is not an input: it scales signal and noise alike.

## Rust transport support

[`transport/mag_roce_kv`](../transport/mag_roce_kv/) adds wire encoding id `3`
(`RotatedK3V2`, slab layout and sizing) and a bit-exact 84-byte record packer
checked against the Python golden vector. It does not quantize floating-point
tensors or implement the 1-bit estimators.

## Prior art

- EDEN, ICML 2022: [arXiv:2108.08842](https://arxiv.org/abs/2108.08842)
- RaBitQ, SIGMOD 2024: [arXiv:2405.12497](https://arxiv.org/abs/2405.12497)
- RaBitQCache, ICML 2026: [arXiv:2606.31519](https://arxiv.org/abs/2606.31519)
- TurboQuant: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
