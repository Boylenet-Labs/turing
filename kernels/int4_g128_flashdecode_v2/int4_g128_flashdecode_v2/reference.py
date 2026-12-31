# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch INT4-G128 packing, dequantization, and reference FlashDecode v2.

Implements the exact bit-layout used by the Wave 11 GQA-fused ``int32``-vectorized
Triton Split-K FlashDecode v2 kernel so CPU CI and unit tests can validate packing,
dequantization, tail-length handling, algebraic scale/min factoring, and numerical
stability deterministically without CUDA or Triton.

Packed Layout (v2, ``int32``):
    Input ``[B, H_kv, S, 128]`` is padded along ``S`` (replicating the last token)
    to a multiple of ``group_size`` (default ``128``). Per-group FP16 ``mins`` and
    ``scales = clamp((max - min_fp16) / 15.0, min=1e-6)`` are stored at shape
    ``[B, H_kv, ceil(S / group_size), 128]``. Quantized integers ``0..15`` are
    packed into ``[B, H_kv, S, 16]`` ``int32`` where nibble ``j`` (bits ``4j..4j+3``)
    of word ``c`` stores channel ``d = j * 16 + c`` — matching 8 contiguous 16-wide
    Tensor Core ``tl.dot`` sub-vectors with zero in-loop shuffle or transpose.
"""

from __future__ import annotations

import math
import re
from typing import Any

import torch

HEAD_DIM = 128
DEFAULT_GROUP_SIZE = 128
SUBVECTOR_WIDTH = 16
NUM_SUBVECTORS = HEAD_DIM // SUBVECTOR_WIDTH  # 8

BW_ROOFLINE_GBS: dict[str, float] = {
    "L4": 300.0,
    "A100-SXM4-40GB": 1555.0,
    "A100-PCIE-40GB": 1555.0,
    "A100-SXM4-80GB": 2039.0,
    "A100": 1555.0,
    "H100": 3350.0,
    "RTX PRO 6000": 1792.0,
    "BLACKWELL": 1792.0,
}


def guess_roofline_gbs(gpu_smi: str) -> float | None:
    """Return nominal peak HBM/DRAM bandwidth (GB/s) for a known GPU, or ``None``."""
    upper = gpu_smi.upper()
    for key, bw in BW_ROOFLINE_GBS.items():
        pattern = rf"(?<![A-Z0-9]){re.escape(key.upper())}(?![A-Z0-9])"
        if re.search(pattern, upper):
            return bw
    return None


def _validate_kv_tensor(x: torch.Tensor, group_size: int) -> tuple[int, int, int, int]:
    if x.ndim != 4:
        raise ValueError(f"Expected 4D [B, H_kv, S, D] tensor, got shape {tuple(x.shape)}")
    batch, h_kv, seq_len, head_dim = (int(dim) for dim in x.shape)
    if batch < 1 or h_kv < 1:
        raise ValueError(f"Batch and H_kv must be >= 1, got B={batch}, H_kv={h_kv}")
    if seq_len < 1:
        raise ValueError(f"Sequence length S must be >= 1, got S={seq_len}")
    if head_dim != HEAD_DIM:
        raise ValueError(f"Expected head_dim={HEAD_DIM}, got {head_dim}")
    if group_size < 64 or group_size % 64 != 0:
        raise ValueError(f"group_size must be a positive multiple of 64, got {group_size}")
    return batch, h_kv, seq_len, head_dim


def pack_kv_int4_g128_i32(
    x: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[B, H_kv, S, 128]`` K or V into ``int32`` nibbles for FlashDecode v2.

    Returns ``(packed, scales, mins)`` with:
    - ``packed``: ``[B, H_kv, S, 16]`` ``torch.int32`` (nibble ``j`` -> channel ``16*j + c``)
    - ``scales``: ``[B, H_kv, n_groups, 128]`` ``torch.float16``
    - ``mins``:   ``[B, H_kv, n_groups, 128]`` ``torch.float16``
    """
    batch, h_kv, seq_len, head_dim = _validate_kv_tensor(x, group_size)
    n_groups = (seq_len + group_size - 1) // group_size
    pad_s = n_groups * group_size - seq_len
    xf = x.float()
    xf_pad = (
        torch.cat([xf, xf[:, :, -1:, :].expand(batch, h_kv, pad_s, head_dim)], dim=2)
        if pad_s > 0
        else xf
    )
    xg = xf_pad.view(batch, h_kv, n_groups, group_size, head_dim)
    mn_h = xg.amin(dim=3).half()
    mx = xg.amax(dim=3)
    sc_h = ((mx - mn_h.float()) / 15.0).clamp(min=1e-6).half()
    q = torch.clamp(
        torch.round((xg - mn_h.float().unsqueeze(3)) / sc_h.float().unsqueeze(3)),
        0,
        15,
    ).to(torch.int32)
    q = q.view(batch, h_kv, n_groups * group_size, head_dim)[:, :, :seq_len, :].contiguous()

    q8 = q.view(batch, h_kv, seq_len, NUM_SUBVECTORS, SUBVECTOR_WIDTH)
    packed = torch.zeros((batch, h_kv, seq_len, SUBVECTOR_WIDTH), dtype=torch.int32, device=x.device)
    for j in range(NUM_SUBVECTORS):
        packed |= q8[:, :, :, j, :] << (4 * j)
    return packed.contiguous(), sc_h.contiguous(), mn_h.contiguous()


# Alias preserving the original Wave 11 benchmark script symbol name.
pack_kv_int4_g128_u32 = pack_kv_int4_g128_i32


def unpack_kv_int4_g128_i32_fp32(
    packed: torch.Tensor,
    scales: torch.Tensor,
    mins: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Dequantize v2 ``int32``-packed INT4-G128 KV back to ``[B, H_kv, S, 128]`` FP32."""
    if packed.dtype != torch.int32:
        raise TypeError(f"packed must be torch.int32, got {packed.dtype}")
    if packed.ndim != 4 or packed.shape[-1] != SUBVECTOR_WIDTH:
        raise ValueError(
            f"Expected packed shape [B, H_kv, S, {SUBVECTOR_WIDTH}], got {tuple(packed.shape)}"
        )
    if group_size < 64 or group_size % 64 != 0:
        raise ValueError(f"group_size must be a positive multiple of 64, got {group_size}")
    batch, h_kv, seq_len, width = (int(dim) for dim in packed.shape)
    expected_groups = (seq_len + group_size - 1) // group_size
    expected_sm_shape = (batch, h_kv, expected_groups, HEAD_DIM)
    if tuple(scales.shape) != expected_sm_shape or tuple(mins.shape) != expected_sm_shape:
        raise ValueError(
            f"Expected scales/mins shape {expected_sm_shape}, "
            f"got scales={tuple(scales.shape)}, mins={tuple(mins.shape)}"
        )
    head_dim = width * NUM_SUBVECTORS
    out = torch.empty((batch, h_kv, seq_len, head_dim), dtype=torch.float32, device=packed.device)
    for j in range(NUM_SUBVECTORS):
        # Masking with 0x0F clears sign-extension bits for nibble j=7 (bits 28..31).
        out[:, :, :, j * width : (j + 1) * width] = ((packed >> (4 * j)) & 0x0F).float()
    g_idx = torch.arange(seq_len, device=packed.device) // group_size
    return out * scales.float()[:, :, g_idx, :] + mins.float()[:, :, g_idx, :]


unpack_kv_int4_g128_u32_fp32 = unpack_kv_int4_g128_i32_fp32


def pack_kv_int4_g128_v1(
    x: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[B, H_kv, S, 128]`` K or V into Wave 10 even/odd ``uint8`` layout."""
    batch, h_kv, seq_len, head_dim = _validate_kv_tensor(x, group_size)
    n_groups = (seq_len + group_size - 1) // group_size
    pad_s = n_groups * group_size - seq_len
    xf = x.float()
    xf_pad = (
        torch.cat([xf, xf[:, :, -1:, :].expand(batch, h_kv, pad_s, head_dim)], dim=2)
        if pad_s > 0
        else xf
    )
    xg = xf_pad.view(batch, h_kv, n_groups, group_size, head_dim)
    mn_h = xg.amin(dim=3).half()
    sc_h = ((xg.amax(dim=3) - mn_h.float()) / 15.0).clamp(min=1e-6).half()
    q = torch.clamp(
        torch.round((xg - mn_h.float().unsqueeze(3)) / sc_h.float().unsqueeze(3)),
        0,
        15,
    ).to(torch.uint8)
    q = q.view(batch, h_kv, n_groups * group_size, head_dim)[:, :, :seq_len, :].contiguous()
    return (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous(), sc_h.contiguous(), mn_h.contiguous()


def unpack_kv_int4_g128_v1_fp32(
    packed: torch.Tensor,
    scales: torch.Tensor,
    mins: torch.Tensor,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Dequantize Wave 10 even/odd ``uint8`` INT4-G128 KV back to FP32."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be torch.uint8, got {packed.dtype}")
    if packed.ndim != 4 or packed.shape[-1] != HEAD_DIM // 2:
        raise ValueError(
            f"Expected packed shape [B, H_kv, S, {HEAD_DIM // 2}], got {tuple(packed.shape)}"
        )
    batch, h_kv, seq_len, _ = (int(dim) for dim in packed.shape)
    out = torch.empty((batch, h_kv, seq_len, HEAD_DIM), dtype=torch.float32, device=packed.device)
    out[..., 0::2] = (packed & 0x0F).float()
    out[..., 1::2] = ((packed >> 4) & 0x0F).float()
    g_idx = torch.arange(seq_len, device=packed.device) // group_size
    return out * scales.float()[:, :, g_idx, :] + mins.float()[:, :, g_idx, :]


def fp32_attention_ref(
    q: torch.Tensor,
    k_fp32: torch.Tensor,
    v_fp32: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 GQA-broadcast decode attention reference."""
    if q.ndim != 4 or k_fp32.ndim != 4 or v_fp32.ndim != 4:
        raise ValueError("q, k_fp32, and v_fp32 must all be 4D tensors")
    batch, h_q, _, head_dim = (int(dim) for dim in q.shape)
    if k_fp32.shape != v_fp32.shape:
        raise ValueError(
            f"k_fp32 and v_fp32 shapes must match, got {tuple(k_fp32.shape)} vs {tuple(v_fp32.shape)}"
        )
    if int(k_fp32.shape[0]) != batch or int(k_fp32.shape[-1]) != head_dim:
        raise ValueError("Batch or head_dim mismatch between Q and K/V")
    h_kv = int(k_fp32.shape[1])
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    kr = k_fp32.float().repeat_interleave(gqa, dim=1)
    vr = v_fp32.float().repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q.float(), kr.transpose(-1, -2)) / math.sqrt(float(head_dim))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vr)


def run_v2_ref(
    q: torch.Tensor,
    kp: torch.Tensor,
    ks: torch.Tensor,
    km: torch.Tensor,
    vp: torch.Tensor,
    vs: torch.Tensor,
    vm: torch.Tensor,
    num_splits: int = 1,
    block_n: int = 64,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Deterministic CPU/FP32 mirror of the GQA-fused algebraic-factored Split-K v2 kernel.

    Uses the exact same factored equations as ``_splitk_gqa_fused_i32_s1`` and
    ``_splitk_reduce`` (including empty splits with ``l_i = 0, m_i = -inf``),
    returning ``torch.float16`` of shape ``[B, H_q, 1, 128]``.
    """
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}")
    if block_n < 1 or group_size % block_n != 0:
        raise ValueError(
            f"group_size ({group_size}) must be divisible by block_n ({block_n})"
        )
    if q.ndim != 4 or q.shape[2] != 1 or q.shape[3] != HEAD_DIM:
        raise ValueError(f"Expected q shape [B, H_q, 1, {HEAD_DIM}], got {tuple(q.shape)}")
    batch, h_q, _, head_dim = (int(dim) for dim in q.shape)
    _, h_kv, seq_len, _ = (int(dim) for dim in kp.shape)
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    if gqa > SUBVECTOR_WIDTH:
        raise ValueError(f"GQA ratio ({gqa}) exceeds BLOCK_H={SUBVECTOR_WIDTH}")

    sm_scale = 1.0 / math.sqrt(float(head_dim))
    total_blocks = (seq_len + block_n - 1) // block_n
    blocks_per_split = max(1, (total_blocks + num_splits - 1) // num_splits)

    acc_splits = torch.zeros((batch, h_q, num_splits, head_dim), dtype=torch.float32, device=q.device)
    m_splits = torch.full((batch, h_q, num_splits), -float("inf"), dtype=torch.float32, device=q.device)
    l_splits = torch.zeros((batch, h_q, num_splits), dtype=torch.float32, device=q.device)

    qf = q.float().squeeze(2)  # [B, H_q, 128]
    ksf = ks.float()
    kmf = km.float()
    vsf = vs.float()
    vmf = vm.float()

    for b in range(batch):
        for hkv in range(h_kv):
            q_grp = qf[b, hkv * gqa : (hkv + 1) * gqa, :]  # [GQA, 128]
            q_subs = [q_grp[:, j * SUBVECTOR_WIDTH : (j + 1) * SUBVECTOR_WIDTH] for j in range(NUM_SUBVECTORS)]
            for sp in range(num_splits):
                start_blk = sp * blocks_per_split
                end_blk = start_blk + blocks_per_split
                m_i = torch.full((gqa,), -float("inf"), dtype=torch.float32, device=q.device)
                l_i = torch.zeros((gqa,), dtype=torch.float32, device=q.device)
                a_subs = [
                    torch.zeros((gqa, SUBVECTOR_WIDTH), dtype=torch.float32, device=q.device)
                    for _ in range(NUM_SUBVECTORS)
                ]
                for blk in range(start_blk, end_blk):
                    n0 = blk * block_n
                    if n0 >= seq_len:
                        break
                    n1 = min(n0 + block_n, seq_len)
                    g = n0 // group_size
                    kw = kp[b, hkv, n0:n1, :]
                    vw = vp[b, hkv, n0:n1, :]

                    qk = torch.zeros((gqa, n1 - n0), dtype=torch.float32, device=q.device)
                    bias = torch.zeros((gqa,), dtype=torch.float32, device=q.device)
                    for j in range(NUM_SUBVECTORS):
                        lo = j * SUBVECTOR_WIDTH
                        hi = lo + SUBVECTOR_WIDTH
                        k_nib = ((kw >> (4 * j)) & 0x0F).float()
                        qk = qk + torch.matmul(q_subs[j] * ksf[b, hkv, g, lo:hi].unsqueeze(0), k_nib.transpose(0, 1))
                        bias = bias + torch.sum(q_subs[j] * kmf[b, hkv, g, lo:hi].unsqueeze(0), dim=1)
                    qk = (qk + bias.unsqueeze(1)) * sm_scale

                    m_ij = qk.max(dim=1).values
                    m_new = torch.maximum(m_i, m_ij)
                    alpha = torch.where(l_i > 0.0, torch.exp(m_i - m_new), torch.zeros_like(l_i))
                    p = torch.exp(qk - m_new.unsqueeze(1))
                    p_sum = p.sum(dim=1)
                    l_i = l_i * alpha + p_sum
                    for j in range(NUM_SUBVECTORS):
                        lo = j * SUBVECTOR_WIDTH
                        hi = lo + SUBVECTOR_WIDTH
                        v_nib = ((vw >> (4 * j)) & 0x0F).float()
                        a_subs[j] = (
                            a_subs[j] * alpha.unsqueeze(1)
                            + torch.matmul(p, v_nib) * vsf[b, hkv, g, lo:hi].unsqueeze(0)
                            + p_sum.unsqueeze(1) * vmf[b, hkv, g, lo:hi].unsqueeze(0)
                        )
                    m_i = m_new

                h_lo = hkv * gqa
                h_hi = h_lo + gqa
                acc_splits[b, h_lo:h_hi, sp, :] = torch.cat(a_subs, dim=1)
                m_splits[b, h_lo:h_hi, sp] = m_i
                l_splits[b, h_lo:h_hi, sp] = l_i

    # Split-K log-sum-exp reduction matching _splitk_reduce.
    m_max = torch.full((batch, h_q), -float("inf"), dtype=torch.float32, device=q.device)
    for sp in range(num_splits):
        l_s = l_splits[:, :, sp]
        m_s = m_splits[:, :, sp]
        m_max = torch.where(l_s > 0.0, torch.maximum(m_max, m_s), m_max)

    l_tot = torch.zeros((batch, h_q), dtype=torch.float32, device=q.device)
    acc_tot = torch.zeros((batch, h_q, head_dim), dtype=torch.float32, device=q.device)
    for sp in range(num_splits):
        l_s = l_splits[:, :, sp]
        m_s = m_splits[:, :, sp]
        alpha = torch.where(l_s > 0.0, torch.exp(m_s - m_max), torch.zeros_like(l_s))
        l_tot = l_tot + l_s * alpha
        acc_tot = acc_tot + acc_splits[:, :, sp, :] * alpha.unsqueeze(-1)

    return (acc_tot / l_tot.clamp(min=1e-30).unsqueeze(-1)).unsqueeze(2).half()


def kv_memory_stats(
    batch: int,
    seq_len: int,
    h_q: int = 32,
    h_kv: int = 4,
    head_dim: int = HEAD_DIM,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> dict[str, Any]:
    """Compute exact FP16 vs INT4-G128 KV-cache byte counts and compression ratio."""
    if batch < 1 or seq_len < 1 or h_q < 1 or h_kv < 1:
        raise ValueError("Dimensions must be positive")
    if head_dim != HEAD_DIM or group_size < 64 or group_size % 64 != 0:
        raise ValueError(f"Unsupported head_dim={head_dim} or group_size={group_size}")
    n_groups = (seq_len + group_size - 1) // group_size
    packed_kv_bytes = 2 * batch * h_kv * seq_len * (head_dim // 8) * 4  # K+V int32
    scale_min_bytes = 4 * batch * h_kv * n_groups * head_dim * 2  # KS,KM,VS,VM fp16
    kv_int4_bytes = packed_kv_bytes + scale_min_bytes
    io_bytes = (batch * h_q * head_dim + batch * h_q * head_dim) * 2  # Q + O fp16
    kv_fp16_bytes = 2 * batch * h_kv * seq_len * head_dim * 2
    return {
        "kv_fp16_bytes": kv_fp16_bytes,
        "kv_int4_bytes": kv_int4_bytes,
        "total_fp16_bytes": kv_fp16_bytes + io_bytes,
        "total_int4_bytes": kv_int4_bytes + io_bytes,
        "kv_comp_vs_fp16": round(kv_fp16_bytes / kv_int4_bytes, 3),
    }


__all__ = [
    "BW_ROOFLINE_GBS",
    "DEFAULT_GROUP_SIZE",
    "HEAD_DIM",
    "NUM_SUBVECTORS",
    "SUBVECTOR_WIDTH",
    "fp32_attention_ref",
    "guess_roofline_gbs",
    "kv_memory_stats",
    "pack_kv_int4_g128_i32",
    "pack_kv_int4_g128_u32",
    "pack_kv_int4_g128_v1",
    "run_v2_ref",
    "unpack_kv_int4_g128_i32_fp32",
    "unpack_kv_int4_g128_u32_fp32",
    "unpack_kv_int4_g128_v1_fp32",
]
