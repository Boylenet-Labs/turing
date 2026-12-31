# SPDX-License-Identifier: Apache-2.0
"""GQA-fused ``int32``-vectorized Triton Split-K INT4-G128 FlashDecode v2 kernels.

Gracefully guarded when ``triton`` or ``torch`` is not installed so CPU-only CI
can import, lint, type-check, and run all pure-PyTorch/stdlib tests cleanly.
"""

from __future__ import annotations

import math
from typing import Any

HEAD_DIM = 128
DEFAULT_GROUP_SIZE = 128
SUBVECTOR_WIDTH = 16

_torch: Any
try:
    import torch as _torch_mod

    _torch = _torch_mod
    TORCH_AVAILABLE = True
except ImportError:
    _torch = None
    TORCH_AVAILABLE = False

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _require_triton_and_cuda(q: Any) -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for Triton GPU kernel execution")
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for GPU kernel execution")
    if not q.is_cuda:
        raise RuntimeError("Triton FlashDecode kernels require CUDA input tensors")


def _validate_launch_tensors(
    q: Any,
    kp: Any,
    ks: Any,
    km: Any,
    vp: Any,
    vs: Any,
    vm: Any,
    *,
    expected_last_dim: int,
    expected_dtype: Any,
    block_n: int,
    max_gqa: int | None = None,
    num_splits: int = 1,
) -> tuple[int, int, int, int, int]:
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}")
    if q.ndim != 4 or int(q.shape[2]) != 1 or int(q.shape[3]) != HEAD_DIM:
        raise ValueError(f"Expected q shape [B, H_q, 1, {HEAD_DIM}], got {tuple(q.shape)}")
    if q.dtype != _torch.float16:
        raise TypeError(f"Expected q dtype {_torch.float16}, got {q.dtype}")
    batch, h_q, _, head_dim = (int(dim) for dim in q.shape)
    if kp.shape != vp.shape or kp.ndim != 4 or int(kp.shape[3]) != expected_last_dim:
        raise ValueError(
            f"Expected matching kp/vp shape [B, H_kv, S, {expected_last_dim}], "
            f"got kp={tuple(kp.shape)}, vp={tuple(vp.shape)}"
        )
    if kp.dtype != expected_dtype or vp.dtype != expected_dtype:
        raise TypeError(
            f"Expected kp/vp dtype {expected_dtype}, got kp={kp.dtype}, vp={vp.dtype}"
        )
    h_kv, seq_len = int(kp.shape[1]), int(kp.shape[2])
    if int(kp.shape[0]) != batch or seq_len < 1 or h_kv < 1:
        raise ValueError(f"Invalid KV shape {tuple(kp.shape)} for batch={batch}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    if max_gqa is not None and gqa > max_gqa:
        raise ValueError(f"GQA ratio ({gqa}) exceeds BLOCK_H={max_gqa}")
    if max_gqa is not None:
        if block_n not in (16, 32, 64, 128):
            raise ValueError(
                f"block_n must be a power of 2 in (16, 32, 64, 128) for tl.dot, got {block_n}"
            )
    elif block_n < 1 or DEFAULT_GROUP_SIZE % block_n != 0:
        raise ValueError(f"block_n ({block_n}) must divide {DEFAULT_GROUP_SIZE}")
    n_groups = (seq_len + DEFAULT_GROUP_SIZE - 1) // DEFAULT_GROUP_SIZE
    sm_shape = (batch, h_kv, n_groups, head_dim)
    for name, tensor in (("ks", ks), ("km", km), ("vs", vs), ("vm", vm)):
        if tuple(tensor.shape) != sm_shape:
            raise ValueError(f"Expected {name} shape {sm_shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != _torch.float16:
            raise TypeError(f"Expected {name} dtype {_torch.float16}, got {tensor.dtype}")
    all_inputs = (q, kp, ks, km, vp, vs, vm)
    if not all(t.is_contiguous() for t in all_inputs):
        raise ValueError("All kernel input tensors must be contiguous")
    if not all(t.device == q.device for t in all_inputs):
        raise ValueError("All kernel input tensors must reside on the same CUDA device")
    if (
        kp.numel() >= 2**31
        or (batch * h_q * head_dim) >= 2**31
        or (batch * h_q * num_splits * head_dim) >= 2**31
    ):
        raise ValueError("Tensor element count exceeds int32 Triton offset range")
    return batch, h_q, h_kv, seq_len, gqa


def _validate_scratch_buf(
    buf: tuple[Any, Any, Any, Any],
    batch: int,
    h_q: int,
    num_splits: int,
    device: Any,
) -> None:
    if len(buf) != 4:
        raise ValueError(f"buf must be a 4-tuple (acc, mb, lb, out), got length {len(buf)}")
    acc, mb, lb, out = buf
    expected = (
        ("acc", acc, (batch * h_q, num_splits, HEAD_DIM), _torch.float32),
        ("mb", mb, (batch * h_q, num_splits), _torch.float32),
        ("lb", lb, (batch * h_q, num_splits), _torch.float32),
        ("out", out, (batch, h_q, 1, HEAD_DIM), _torch.float16),
    )
    for name, tensor, shape, dtype in expected:
        if tuple(tensor.shape) != shape:
            raise ValueError(f"buf[{name}] shape mismatch: expected {shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != dtype:
            raise TypeError(f"buf[{name}] dtype mismatch: expected {dtype}, got {tensor.dtype}")
        if tensor.device != device:
            raise ValueError(f"buf[{name}] must reside on device {device}, got {tensor.device}")
        if not tensor.is_contiguous():
            raise ValueError(f"buf[{name}] must be contiguous")


if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _splitk_gqa_fused_i32_s1(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        KS_ptr,
        KM_ptr,
        V_ptr,
        VS_ptr,
        VM_ptr,
        Acc_ptr,
        M_ptr,
        L_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_ksb,
        stride_ksh,
        stride_ksg,
        stride_ab,
        stride_an,
        stride_mb,
        stride_mn,
        S,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SM_SCALE,
        BLOCKS_PER_SPLIT,
    ) -> None:
        pid_bhkv = tl.program_id(0)
        pid_sp = tl.program_id(1)
        b = pid_bhkv // H_KV
        hkv = pid_bhkv % H_KV

        offs_h = tl.arange(0, BLOCK_H)
        h_mask = offs_h < GQA
        offs_c = tl.arange(0, 16)
        q_base = Q_ptr + b * stride_qb + (hkv * GQA + offs_h[:, None]) * stride_qh

        start_blk = pid_sp * BLOCKS_PER_SPLIT
        end_blk = start_blk + BLOCKS_PER_SPLIT
        start_s = start_blk * BLOCK_N

        m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        a0 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a4 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a5 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a6 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)
        a7 = tl.zeros([BLOCK_H, 16], dtype=tl.float32)

        if start_s < S:
            # Load Q sub-vectors ONCE per split (stays warm in registers/L1).
            q0 = tl.load(q_base + (0 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q1 = tl.load(q_base + (16 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q2 = tl.load(q_base + (32 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q3 = tl.load(q_base + (48 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q4 = tl.load(q_base + (64 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q5 = tl.load(q_base + (80 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q6 = tl.load(q_base + (96 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)
            q7 = tl.load(q_base + (112 + offs_c[None, :]), mask=h_mask[:, None], other=0.0).to(tl.float32)

            k_base = K_ptr + b * stride_kb + hkv * stride_kh
            v_base = V_ptr + b * stride_kb + hkv * stride_kh
            ks_base = KS_ptr + b * stride_ksb + hkv * stride_ksh
            km_base = KM_ptr + b * stride_ksb + hkv * stride_ksh
            vs_base = VS_ptr + b * stride_ksb + hkv * stride_ksh
            vm_base = VM_ptr + b * stride_ksb + hkv * stride_ksh

            for blk in range(start_blk, end_blk):
                n0 = blk * BLOCK_N
                if n0 < S:
                    offs_n = n0 + tl.arange(0, BLOCK_N)
                    n_mask = offs_n < S
                    g = n0 // 128

                    # Single coalesced int32 K load [BLOCK_N, 16] shared across ALL G query heads.
                    kw = tl.load(k_base + offs_n[:, None] * stride_ks + offs_c[None, :], mask=n_mask[:, None], other=0)
                    ks_g = ks_base + g * stride_ksg
                    km_g = km_base + g * stride_ksg

                    # Algebraic factored Q*scale @ nibble^T + sum(Q*min) -> zero per-token dequant FMA.
                    s0 = tl.load(ks_g + 0 + offs_c).to(tl.float32)
                    m0 = tl.load(km_g + 0 + offs_c).to(tl.float32)
                    s1 = tl.load(ks_g + 16 + offs_c).to(tl.float32)
                    m1 = tl.load(km_g + 16 + offs_c).to(tl.float32)
                    s2 = tl.load(ks_g + 32 + offs_c).to(tl.float32)
                    m2 = tl.load(km_g + 32 + offs_c).to(tl.float32)
                    s3 = tl.load(ks_g + 48 + offs_c).to(tl.float32)
                    m3 = tl.load(km_g + 48 + offs_c).to(tl.float32)
                    s4 = tl.load(ks_g + 64 + offs_c).to(tl.float32)
                    m4 = tl.load(km_g + 64 + offs_c).to(tl.float32)
                    s5 = tl.load(ks_g + 80 + offs_c).to(tl.float32)
                    m5 = tl.load(km_g + 80 + offs_c).to(tl.float32)
                    s6 = tl.load(ks_g + 96 + offs_c).to(tl.float32)
                    m6 = tl.load(km_g + 96 + offs_c).to(tl.float32)
                    s7 = tl.load(ks_g + 112 + offs_c).to(tl.float32)
                    m7 = tl.load(km_g + 112 + offs_c).to(tl.float32)

                    qk = tl.dot((q0 * s0[None, :]).to(tl.float16), tl.trans((kw & 0x0F).to(tl.float16)))
                    qk += tl.dot((q1 * s1[None, :]).to(tl.float16), tl.trans(((kw >> 4) & 0x0F).to(tl.float16)))
                    qk += tl.dot((q2 * s2[None, :]).to(tl.float16), tl.trans(((kw >> 8) & 0x0F).to(tl.float16)))
                    qk += tl.dot((q3 * s3[None, :]).to(tl.float16), tl.trans(((kw >> 12) & 0x0F).to(tl.float16)))
                    qk += tl.dot((q4 * s4[None, :]).to(tl.float16), tl.trans(((kw >> 16) & 0x0F).to(tl.float16)))
                    qk += tl.dot((q5 * s5[None, :]).to(tl.float16), tl.trans(((kw >> 20) & 0x0F).to(tl.float16)))
                    qk += tl.dot((q6 * s6[None, :]).to(tl.float16), tl.trans(((kw >> 24) & 0x0F).to(tl.float16)))
                    qk += tl.dot((q7 * s7[None, :]).to(tl.float16), tl.trans(((kw >> 28) & 0x0F).to(tl.float16)))

                    bias = (
                        tl.sum(q0 * m0[None, :], axis=1)
                        + tl.sum(q1 * m1[None, :], axis=1)
                        + tl.sum(q2 * m2[None, :], axis=1)
                        + tl.sum(q3 * m3[None, :], axis=1)
                        + tl.sum(q4 * m4[None, :], axis=1)
                        + tl.sum(q5 * m5[None, :], axis=1)
                        + tl.sum(q6 * m6[None, :], axis=1)
                        + tl.sum(q7 * m7[None, :], axis=1)
                    )
                    qk = (qk + bias[:, None]) * SM_SCALE
                    qk = tl.where(n_mask[None, :], qk, -float("inf"))

                    m_ij = tl.max(qk, axis=1)
                    m_new = tl.maximum(m_i, m_ij)
                    alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                    p = tl.exp(qk - m_new[:, None])
                    p_sum = tl.sum(p, axis=1)
                    l_i = l_i * alpha + p_sum
                    p_h = p.to(tl.float16)

                    # Single coalesced int32 V load [BLOCK_N, 16] shared across ALL G query heads.
                    vw = tl.load(v_base + offs_n[:, None] * stride_ks + offs_c[None, :], mask=n_mask[:, None], other=0)
                    vs_g = vs_base + g * stride_ksg
                    vm_g = vm_base + g * stride_ksg

                    vs0 = tl.load(vs_g + 0 + offs_c).to(tl.float32)
                    vm0 = tl.load(vm_g + 0 + offs_c).to(tl.float32)
                    vs1 = tl.load(vs_g + 16 + offs_c).to(tl.float32)
                    vm1 = tl.load(vm_g + 16 + offs_c).to(tl.float32)
                    vs2 = tl.load(vs_g + 32 + offs_c).to(tl.float32)
                    vm2 = tl.load(vm_g + 32 + offs_c).to(tl.float32)
                    vs3 = tl.load(vs_g + 48 + offs_c).to(tl.float32)
                    vm3 = tl.load(vm_g + 48 + offs_c).to(tl.float32)
                    vs4 = tl.load(vs_g + 64 + offs_c).to(tl.float32)
                    vm4 = tl.load(vm_g + 64 + offs_c).to(tl.float32)
                    vs5 = tl.load(vs_g + 80 + offs_c).to(tl.float32)
                    vm5 = tl.load(vm_g + 80 + offs_c).to(tl.float32)
                    vs6 = tl.load(vs_g + 96 + offs_c).to(tl.float32)
                    vm6 = tl.load(vm_g + 96 + offs_c).to(tl.float32)
                    vs7 = tl.load(vs_g + 112 + offs_c).to(tl.float32)
                    vm7 = tl.load(vm_g + 112 + offs_c).to(tl.float32)

                    # Exact integer nibbles 0..15 in Tensor Core tl.dot, scale/min applied ONCE per tile.
                    a0 = a0 * alpha[:, None] + tl.dot(p_h, (vw & 0x0F).to(tl.float16)) * vs0[None, :] + p_sum[:, None] * vm0[None, :]
                    a1 = a1 * alpha[:, None] + tl.dot(p_h, ((vw >> 4) & 0x0F).to(tl.float16)) * vs1[None, :] + p_sum[:, None] * vm1[None, :]
                    a2 = a2 * alpha[:, None] + tl.dot(p_h, ((vw >> 8) & 0x0F).to(tl.float16)) * vs2[None, :] + p_sum[:, None] * vm2[None, :]
                    a3 = a3 * alpha[:, None] + tl.dot(p_h, ((vw >> 12) & 0x0F).to(tl.float16)) * vs3[None, :] + p_sum[:, None] * vm3[None, :]
                    a4 = a4 * alpha[:, None] + tl.dot(p_h, ((vw >> 16) & 0x0F).to(tl.float16)) * vs4[None, :] + p_sum[:, None] * vm4[None, :]
                    a5 = a5 * alpha[:, None] + tl.dot(p_h, ((vw >> 20) & 0x0F).to(tl.float16)) * vs5[None, :] + p_sum[:, None] * vm5[None, :]
                    a6 = a6 * alpha[:, None] + tl.dot(p_h, ((vw >> 24) & 0x0F).to(tl.float16)) * vs6[None, :] + p_sum[:, None] * vm6[None, :]
                    a7 = a7 * alpha[:, None] + tl.dot(p_h, ((vw >> 28) & 0x0F).to(tl.float16)) * vs7[None, :] + p_sum[:, None] * vm7[None, :]
                    m_i = m_new

        bh_q = b * H_Q + hkv * GQA + offs_h
        acc_base = Acc_ptr + bh_q[:, None] * stride_ab + pid_sp * stride_an
        tl.store(acc_base + (0 + offs_c[None, :]), a0, mask=h_mask[:, None])
        tl.store(acc_base + (16 + offs_c[None, :]), a1, mask=h_mask[:, None])
        tl.store(acc_base + (32 + offs_c[None, :]), a2, mask=h_mask[:, None])
        tl.store(acc_base + (48 + offs_c[None, :]), a3, mask=h_mask[:, None])
        tl.store(acc_base + (64 + offs_c[None, :]), a4, mask=h_mask[:, None])
        tl.store(acc_base + (80 + offs_c[None, :]), a5, mask=h_mask[:, None])
        tl.store(acc_base + (96 + offs_c[None, :]), a6, mask=h_mask[:, None])
        tl.store(acc_base + (112 + offs_c[None, :]), a7, mask=h_mask[:, None])
        tl.store(M_ptr + bh_q * stride_mb + pid_sp * stride_mn, m_i, mask=h_mask)
        tl.store(L_ptr + bh_q * stride_mb + pid_sp * stride_mn, l_i, mask=h_mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _splitk_v1_u8_s1(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        KS_ptr,
        KM_ptr,
        V_ptr,
        VS_ptr,
        VM_ptr,
        Acc_ptr,
        M_ptr,
        L_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_ksb,
        stride_ksh,
        stride_ksg,
        stride_ab,
        stride_an,
        stride_mb,
        stride_mn,
        S,
        H_Q: tl.constexpr,
        GQA: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SM_SCALE,
        BLOCKS_PER_SPLIT,
    ) -> None:
        pid_bh = tl.program_id(0)
        pid_sp = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA
        d_half = tl.arange(0, D_HALF)
        qb = Q_ptr + b * stride_qb + hq * stride_qh
        q_e = tl.load(qb + 2 * d_half).to(tl.float32)
        q_o = tl.load(qb + 2 * d_half + 1).to(tl.float32)
        sb = pid_sp * BLOCKS_PER_SPLIT
        eb = sb + BLOCKS_PER_SPLIT
        m_i = -float("inf")
        l_i = 0.0
        acc_e = tl.zeros([D_HALF], dtype=tl.float32)
        acc_o = tl.zeros([D_HALF], dtype=tl.float32)
        if sb * BLOCK_N < S:
            kh = K_ptr + b * stride_kb + hkv * stride_kh
            vh = V_ptr + b * stride_kb + hkv * stride_kh
            ks = KS_ptr + b * stride_ksb + hkv * stride_ksh
            km = KM_ptr + b * stride_ksb + hkv * stride_ksh
            vs = VS_ptr + b * stride_ksb + hkv * stride_ksh
            vm = VM_ptr + b * stride_ksb + hkv * stride_ksh
            for blk in range(sb, eb):
                n0 = blk * BLOCK_N
                if n0 < S:
                    on = n0 + tl.arange(0, BLOCK_N)
                    nm = on < S
                    g = n0 // 128
                    kse = tl.load(ks + g * stride_ksg + 2 * d_half).to(tl.float32)
                    kso = tl.load(ks + g * stride_ksg + 2 * d_half + 1).to(tl.float32)
                    kme = tl.load(km + g * stride_ksg + 2 * d_half).to(tl.float32)
                    kmo = tl.load(km + g * stride_ksg + 2 * d_half + 1).to(tl.float32)
                    kb = tl.load(kh + on[:, None] * stride_ks + d_half[None, :], mask=nm[:, None], other=0)
                    ke = (kb & 0x0F).to(tl.float32) * kse[None, :] + kme[None, :]
                    ko = ((kb >> 4) & 0x0F).to(tl.float32) * kso[None, :] + kmo[None, :]
                    qk = tl.where(nm, tl.sum(ke * q_e[None, :] + ko * q_o[None, :], axis=1) * SM_SCALE, -float("inf"))
                    m_new = tl.maximum(m_i, tl.max(qk, axis=0))
                    alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
                    p = tl.exp(qk - m_new)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    vse = tl.load(vs + g * stride_ksg + 2 * d_half).to(tl.float32)
                    vso = tl.load(vs + g * stride_ksg + 2 * d_half + 1).to(tl.float32)
                    vme = tl.load(vm + g * stride_ksg + 2 * d_half).to(tl.float32)
                    vmo = tl.load(vm + g * stride_ksg + 2 * d_half + 1).to(tl.float32)
                    vb = tl.load(vh + on[:, None] * stride_ks + d_half[None, :], mask=nm[:, None], other=0)
                    ve = (vb & 0x0F).to(tl.float32) * vse[None, :] + vme[None, :]
                    vo = ((vb >> 4) & 0x0F).to(tl.float32) * vso[None, :] + vmo[None, :]
                    acc_e = acc_e * alpha + tl.sum(p[:, None] * ve, axis=0)
                    acc_o = acc_o * alpha + tl.sum(p[:, None] * vo, axis=0)
                    m_i = m_new
        ab = Acc_ptr + pid_bh * stride_ab + pid_sp * stride_an
        tl.store(ab + 2 * d_half, acc_e)
        tl.store(ab + 2 * d_half + 1, acc_o)
        tl.store(M_ptr + pid_bh * stride_mb + pid_sp * stride_mn, m_i)
        tl.store(L_ptr + pid_bh * stride_mb + pid_sp * stride_mn, l_i)

    @triton.jit  # type: ignore[untyped-decorator]
    def _splitk_reduce(  # type: ignore[no-untyped-def]
        Acc_ptr,
        M_ptr,
        L_ptr,
        O_ptr,
        stride_ab,
        stride_an,
        stride_mb,
        stride_mn,
        stride_ob,
        NUM_SPLITS: tl.constexpr,
        D: tl.constexpr,
    ) -> None:
        pid_bh = tl.program_id(0)
        od = tl.arange(0, D)
        m_max = -float("inf")
        for s in range(NUM_SPLITS):
            l_s = tl.load(L_ptr + pid_bh * stride_mb + s * stride_mn)
            m_s = tl.load(M_ptr + pid_bh * stride_mb + s * stride_mn)
            m_max = tl.where(l_s > 0.0, tl.maximum(m_max, m_s), m_max)
        l_tot = 0.0
        acc_tot = tl.zeros([D], dtype=tl.float32)
        for s in range(NUM_SPLITS):
            l_s = tl.load(L_ptr + pid_bh * stride_mb + s * stride_mn)
            m_s = tl.load(M_ptr + pid_bh * stride_mb + s * stride_mn)
            alpha = tl.where(l_s > 0.0, tl.exp(m_s - m_max), 0.0)
            l_tot += l_s * alpha
            acc_tot += tl.load(Acc_ptr + pid_bh * stride_ab + s * stride_an + od) * alpha
        tl.store(O_ptr + pid_bh * stride_ob + od, (acc_tot / tl.maximum(l_tot, 1e-30)).to(tl.float16))


def run_v2(
    q: Any,
    kp: Any,
    ks: Any,
    km: Any,
    vp: Any,
    vs: Any,
    vm: Any,
    num_splits: int,
    buf: tuple[Any, Any, Any, Any] | None = None,
    block_n: int = 64,
) -> Any:
    """Launch the Wave 11 GQA-fused ``int32``-vectorized Split-K FlashDecode v2 kernel."""
    _require_triton_and_cuda(q)
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}")
    batch, h_q, h_kv, seq_len, gqa = _validate_launch_tensors(
        q,
        kp,
        ks,
        km,
        vp,
        vs,
        vm,
        expected_last_dim=SUBVECTOR_WIDTH,
        expected_dtype=_torch.int32,
        block_n=block_n,
        max_gqa=SUBVECTOR_WIDTH,
        num_splits=num_splits,
    )
    blks = (seq_len + block_n - 1) // block_n
    bps = max(1, (blks + num_splits - 1) // num_splits)
    if buf is None:
        acc = _torch.empty((batch * h_q, num_splits, HEAD_DIM), dtype=_torch.float32, device=q.device)
        mb = _torch.empty((batch * h_q, num_splits), dtype=_torch.float32, device=q.device)
        lb = _torch.empty((batch * h_q, num_splits), dtype=_torch.float32, device=q.device)
        out = _torch.empty((batch, h_q, 1, HEAD_DIM), dtype=_torch.float16, device=q.device)
    else:
        _validate_scratch_buf(buf, batch, h_q, num_splits, q.device)
        acc, mb, lb, out = buf
    _splitk_gqa_fused_i32_s1[(batch * h_kv, num_splits)](
        q,
        kp,
        ks,
        km,
        vp,
        vs,
        vm,
        acc,
        mb,
        lb,
        q.stride(0),
        q.stride(1),
        kp.stride(0),
        kp.stride(1),
        kp.stride(2),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        acc.stride(0),
        acc.stride(1),
        mb.stride(0),
        mb.stride(1),
        S=seq_len,
        H_Q=h_q,
        H_KV=h_kv,
        GQA=gqa,
        BLOCK_H=SUBVECTOR_WIDTH,
        BLOCK_N=block_n,
        SM_SCALE=1.0 / math.sqrt(float(HEAD_DIM)),
        BLOCKS_PER_SPLIT=bps,
        num_warps=4,
        num_stages=2,
    )
    _splitk_reduce[(batch * h_q,)](
        acc,
        mb,
        lb,
        out,
        acc.stride(0),
        acc.stride(1),
        mb.stride(0),
        mb.stride(1),
        HEAD_DIM,
        NUM_SPLITS=num_splits,
        D=HEAD_DIM,
        num_warps=2,
    )
    return out


def run_v1(
    q: Any,
    kp: Any,
    ks: Any,
    km: Any,
    vp: Any,
    vs: Any,
    vm: Any,
    num_splits: int,
    buf: tuple[Any, Any, Any, Any] | None = None,
) -> Any:
    """Launch the Wave 10 scalar ``uint8`` Split-K FlashDecode baseline kernel."""
    _require_triton_and_cuda(q)
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}")
    batch, h_q, _h_kv, seq_len, gqa = _validate_launch_tensors(
        q,
        kp,
        ks,
        km,
        vp,
        vs,
        vm,
        expected_last_dim=HEAD_DIM // 2,
        expected_dtype=_torch.uint8,
        block_n=64,
        num_splits=num_splits,
    )
    d_half = int(kp.shape[3])
    blks = (seq_len + 63) // 64
    bps = max(1, (blks + num_splits - 1) // num_splits)
    if buf is None:
        acc = _torch.empty((batch * h_q, num_splits, HEAD_DIM), dtype=_torch.float32, device=q.device)
        mb = _torch.empty((batch * h_q, num_splits), dtype=_torch.float32, device=q.device)
        lb = _torch.empty((batch * h_q, num_splits), dtype=_torch.float32, device=q.device)
        out = _torch.empty((batch, h_q, 1, HEAD_DIM), dtype=_torch.float16, device=q.device)
    else:
        _validate_scratch_buf(buf, batch, h_q, num_splits, q.device)
        acc, mb, lb, out = buf
    _splitk_v1_u8_s1[(batch * h_q, num_splits)](
        q,
        kp,
        ks,
        km,
        vp,
        vs,
        vm,
        acc,
        mb,
        lb,
        q.stride(0),
        q.stride(1),
        kp.stride(0),
        kp.stride(1),
        kp.stride(2),
        ks.stride(0),
        ks.stride(1),
        ks.stride(2),
        acc.stride(0),
        acc.stride(1),
        mb.stride(0),
        mb.stride(1),
        S=seq_len,
        H_Q=h_q,
        GQA=gqa,
        D_HALF=d_half,
        BLOCK_N=64,
        SM_SCALE=1.0 / math.sqrt(float(HEAD_DIM)),
        BLOCKS_PER_SPLIT=bps,
        num_warps=4,
    )
    _splitk_reduce[(batch * h_q,)](
        acc,
        mb,
        lb,
        out,
        acc.stride(0),
        acc.stride(1),
        mb.stride(0),
        mb.stride(1),
        HEAD_DIM,
        NUM_SPLITS=num_splits,
        D=HEAD_DIM,
        num_warps=2,
    )
    return out


__all__ = [
    "TORCH_AVAILABLE",
    "TRITON_AVAILABLE",
    "run_v1",
    "run_v2",
]
