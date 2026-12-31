# SPDX-License-Identifier: Apache-2.0
"""Triton 3.6 tl.dot baseline for sparse-paged head_dim=256 QSA prefill.

On Turing (sm_75), Triton 3.6 lowers ``tl.dot(fp16, fp16)`` to scalar CUDA-core
FP16 FMA instructions with 0 Tensor Core MMA ops. This module implements the exact
same sparse-paged QSA interface as ``qsa_sm75_tc`` using ``BLOCK_M=16, BLOCK_N=16,
num_warps=4, num_stages=2`` (matching FreeToken's sm_75 retuned defaults that fit
inside Turing's 64 KiB SMEM limit) so benchmarks can quantify the Tensor Core gain.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

_HEAD_DIM = 256
_Q_BLOCK_SIZE = 64
_LOG2E = 1.4426950408889634


@triton.jit  # type: ignore[untyped-decorator]
def _qsa_sparse_fp16_triton_kernel(
    q_ptr: Any,
    k_ptr: Any,
    v_ptr: Any,
    bi_ptr: Any,
    bc_ptr: Any,
    o_ptr: Any,
    stride_q_row: Any,
    stride_q_head: Any,
    stride_k_page: Any,
    stride_k_tok: Any,
    stride_k_head: Any,
    stride_v_page: Any,
    stride_v_tok: Any,
    stride_v_head: Any,
    stride_bi_q: Any,
    stride_bi_h: Any,
    stride_bi_s: Any,
    stride_bc_q: Any,
    stride_bc_h: Any,
    stride_o_row: Any,
    stride_o_head: Any,
    Tq: Any,
    Hq: Any,
    Hkv: Any,
    num_pages: Any,
    max_selected: Any,
    scale_log2: Any,
    causal_offs: Any,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
) -> None:
    m_block = tl.program_id(0)
    hq = tl.program_id(1)
    grp = Hq // Hkv
    hk = hq // grp

    m0 = m_block * BLOCK_M
    q_block_id = m0 // Q_BLOCK_SIZE

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    q_mask = offs_m[:, None] < Tq

    q = tl.load(
        q_ptr + offs_m[:, None].to(tl.int64) * stride_q_row + hq * stride_q_head + offs_d[None, :],
        mask=q_mask,
        other=0.0,
    )

    cnt = tl.load(bc_ptr + q_block_id * stride_bc_q + hk * stride_bc_h)
    cnt = tl.minimum(tl.maximum(cnt, 0), max_selected)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    bi_base = bi_ptr + q_block_id * stride_bi_q + hk * stride_bi_h
    max_q_tok = tl.minimum(m0 + BLOCK_M, Tq) - 1 + causal_offs

    for sel in range(cnt):
        pid = tl.load(bi_base + sel * stride_bi_s)
        valid_page = (pid >= 0) & (pid < num_pages)
        safe_pid = tl.where(valid_page, pid, 0).to(tl.int64)
        for off0 in range(0, PAGE_SIZE, BLOCK_N):
            tok_offs = off0 + offs_n
            if CAUSAL:
                key_pos = safe_pid * PAGE_SIZE + tok_offs
                # Skip tile if strictly future for all queries in this CTA
                tile_visible = valid_page & (safe_pid * PAGE_SIZE + off0 <= max_q_tok)
                valid_mask = tile_visible & (key_pos[None, :] <= (offs_m[:, None] + causal_offs))
            else:
                tile_visible = valid_page
                valid_mask = tile_visible & (offs_n[None, :] < BLOCK_N)

            k = tl.load(
                k_ptr
                + safe_pid * stride_k_page
                + tok_offs[:, None].to(tl.int64) * stride_k_tok
                + hk * stride_k_head
                + offs_d[None, :],
                mask=tile_visible & (offs_n[:, None] < BLOCK_N),
                other=0.0,
            )
            v = tl.load(
                v_ptr
                + safe_pid * stride_v_page
                + tok_offs[:, None].to(tl.int64) * stride_v_tok
                + hk * stride_v_head
                + offs_d[None, :],
                mask=tile_visible & (offs_n[:, None] < BLOCK_N),
                other=0.0,
            )

            scores = tl.dot(q, tl.trans(k)) * scale_log2
            scores = tl.where(valid_mask, scores, -float("inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_i = tl.where(m_i == -float("inf"), 0.0, m_i)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(
                (m_i == -float("inf")) | (m_new == -float("inf")),
                0.0,
                tl.math.exp2(safe_m_i - safe_m_new),
            )
            p = tl.where(valid_mask, tl.math.exp2(scores - safe_m_new[:, None]), 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / tl.maximum(l_i, 1.0e-20), 0.0)
    out = (acc * inv_l[:, None]).to(tl.float16)
    tl.store(
        o_ptr + offs_m[:, None].to(tl.int64) * stride_o_row + hq * stride_o_head + offs_d[None, :],
        out,
        mask=q_mask,
    )


@triton.jit  # type: ignore[untyped-decorator]
def _qsa_sparse_k8v5_triton_kernel(
    q_ptr: Any,
    k_i8_ptr: Any,
    ks_ptr: Any,
    v_q5_ptr: Any,
    vs_ptr: Any,
    vz_ptr: Any,
    bi_ptr: Any,
    bc_ptr: Any,
    o_ptr: Any,
    stride_q_row: Any,
    stride_q_head: Any,
    stride_k_page: Any,
    stride_k_tok: Any,
    stride_k_head: Any,
    stride_ks_page: Any,
    stride_ks_tok: Any,
    stride_ks_head: Any,
    stride_v_page: Any,
    stride_v_tok: Any,
    stride_v_head: Any,
    stride_vs_page: Any,
    stride_vs_tok: Any,
    stride_vs_head: Any,
    stride_vz_page: Any,
    stride_vz_tok: Any,
    stride_vz_head: Any,
    stride_bi_q: Any,
    stride_bi_h: Any,
    stride_bi_s: Any,
    stride_bc_q: Any,
    stride_bc_h: Any,
    stride_o_row: Any,
    stride_o_head: Any,
    Tq: Any,
    Hq: Any,
    Hkv: Any,
    num_pages: Any,
    max_selected: Any,
    scale_log2: Any,
    causal_offs: Any,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_V_ZERO: tl.constexpr,
) -> None:
    m_block = tl.program_id(0)
    hq = tl.program_id(1)
    grp = Hq // Hkv
    hk = hq // grp

    m0 = m_block * BLOCK_M
    q_block_id = m0 // Q_BLOCK_SIZE

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    q_mask = offs_m[:, None] < Tq

    q = tl.load(
        q_ptr + offs_m[:, None].to(tl.int64) * stride_q_row + hq * stride_q_head + offs_d[None, :],
        mask=q_mask,
        other=0.0,
    )

    # Precompute int5 byte indices and bit shifts for each output dim j in [0, HEAD_DIM)
    b0 = (5 * offs_d) >> 3
    r = (5 * offs_d) & 7
    b1 = tl.minimum(b0 + 1, (HEAD_DIM * 5) // 8 - 1)
    need_b1 = r > 3

    cnt = tl.load(bc_ptr + q_block_id * stride_bc_q + hk * stride_bc_h)
    cnt = tl.minimum(tl.maximum(cnt, 0), max_selected)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    bi_base = bi_ptr + q_block_id * stride_bi_q + hk * stride_bi_h
    max_q_tok = tl.minimum(m0 + BLOCK_M, Tq) - 1 + causal_offs

    for sel in range(cnt):
        pid = tl.load(bi_base + sel * stride_bi_s)
        valid_page = (pid >= 0) & (pid < num_pages)
        safe_pid = tl.where(valid_page, pid, 0).to(tl.int64)
        for off0 in range(0, PAGE_SIZE, BLOCK_N):
            tok_offs = off0 + offs_n
            if CAUSAL:
                key_pos = safe_pid * PAGE_SIZE + tok_offs
                tile_visible = valid_page & (safe_pid * PAGE_SIZE + off0 <= max_q_tok)
                valid_mask = tile_visible & (key_pos[None, :] <= (offs_m[:, None] + causal_offs))
            else:
                tile_visible = valid_page
                valid_mask = tile_visible & (offs_n[None, :] < BLOCK_N)

            k_i8 = tl.load(
                k_i8_ptr
                + safe_pid * stride_k_page
                + tok_offs[:, None].to(tl.int64) * stride_k_tok
                + hk * stride_k_head
                + offs_d[None, :],
                mask=tile_visible & (offs_n[:, None] < BLOCK_N),
                other=0,
            )
            k = k_i8.to(tl.float16)
            ks = tl.load(
                ks_ptr
                + safe_pid * stride_ks_page
                + tok_offs.to(tl.int64) * stride_ks_tok
                + hk * stride_ks_head,
                mask=tile_visible & (offs_n < BLOCK_N),
                other=0.0,
            )

            v_row_base = (
                v_q5_ptr
                + safe_pid * stride_v_page
                + tok_offs[:, None].to(tl.int64) * stride_v_tok
                + hk * stride_v_head
            )
            lo_byte = tl.load(
                v_row_base + b0[None, :],
                mask=tile_visible & (offs_n[:, None] < BLOCK_N),
                other=0,
            ).to(tl.int32)
            hi_byte = tl.load(
                v_row_base + b1[None, :],
                mask=tile_visible & (offs_n[:, None] < BLOCK_N) & need_b1[None, :],
                other=0,
            ).to(tl.int32)
            fields = ((lo_byte >> r[None, :]) | (hi_byte << (8 - r)[None, :])) & 0x1F
            vs = tl.load(
                vs_ptr
                + safe_pid * stride_vs_page
                + tok_offs.to(tl.int64) * stride_vs_tok
                + hk * stride_vs_head,
                mask=tile_visible & (offs_n < BLOCK_N),
                other=0.0,
            )
            if HAS_V_ZERO:
                vz = tl.load(
                    vz_ptr
                    + safe_pid * stride_vz_page
                    + tok_offs.to(tl.int64) * stride_vz_tok
                    + hk * stride_vz_head,
                    mask=tile_visible & (offs_n < BLOCK_N),
                    other=0.0,
                )
                v = (fields.to(tl.float32) * vs[:, None] + vz[:, None]).to(tl.float16)
            else:
                v = (((fields ^ 16) - 16).to(tl.float32) * vs[:, None]).to(tl.float16)

            scores = tl.dot(q, tl.trans(k)) * (scale_log2 * ks[None, :])
            scores = tl.where(valid_mask, scores, -float("inf"))

            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            safe_m_i = tl.where(m_i == -float("inf"), 0.0, m_i)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.where(
                (m_i == -float("inf")) | (m_new == -float("inf")),
                0.0,
                tl.math.exp2(safe_m_i - safe_m_new),
            )
            p = tl.where(valid_mask, tl.math.exp2(scores - safe_m_new[:, None]), 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / tl.maximum(l_i, 1.0e-20), 0.0)
    out = (acc * inv_l[:, None]).to(tl.float16)
    tl.store(
        o_ptr + offs_m[:, None].to(tl.int64) * stride_o_row + hq * stride_o_head + offs_d[None, :],
        out,
        mask=q_mask,
    )


def qsa_prefill_fp16_triton(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float | None = None,
    causal: bool = True,
    q_offset: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Triton 3.6 tl.dot FP16 sparse-paged QSA prefill baseline."""
    if scale is None:
        scale = _HEAD_DIM**-0.5
    Tq, Hq, D = q.shape
    num_pages, page_size, Hkv, _ = k_pages.shape
    assert D == _HEAD_DIM and page_size % 16 == 0
    out = torch.empty((Tq, Hq, D), dtype=torch.float16, device=q.device)
    if Tq == 0:
        return out
    offs = (num_pages * page_size - Tq) if q_offset is None else int(q_offset)
    block_m, block_n = 16, 16
    grid = (triton.cdiv(Tq, block_m), Hq)
    _qsa_sparse_fp16_triton_kernel[grid](
        q,
        k_pages,
        v_pages,
        block_indices,
        block_counts,
        out,
        q.stride(0),
        q.stride(1),
        k_pages.stride(0),
        k_pages.stride(1),
        k_pages.stride(2),
        v_pages.stride(0),
        v_pages.stride(1),
        v_pages.stride(2),
        block_indices.stride(0),
        block_indices.stride(1),
        block_indices.stride(2),
        block_counts.stride(0),
        block_counts.stride(1),
        out.stride(0),
        out.stride(1),
        Tq,
        Hq,
        Hkv,
        num_pages,
        block_indices.shape[2],
        float(scale * _LOG2E),
        offs,
        PAGE_SIZE=page_size,
        HEAD_DIM=D,
        Q_BLOCK_SIZE=_Q_BLOCK_SIZE,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CAUSAL=causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def qsa_prefill_k8v5_triton(
    q: torch.Tensor,
    k_int8_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_q5_pages: torch.Tensor,
    v_scales: torch.Tensor,
    v_zeros: torch.Tensor | None,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float | None = None,
    causal: bool = True,
    q_offset: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Triton 3.6 tl.dot K8V5 sparse-paged QSA prefill baseline."""
    if scale is None:
        scale = _HEAD_DIM**-0.5
    Tq, Hq, D = q.shape
    num_pages, page_size, Hkv, _ = k_int8_pages.shape
    assert D == _HEAD_DIM and page_size % 16 == 0
    out = torch.empty((Tq, Hq, D), dtype=torch.float16, device=q.device)
    if Tq == 0:
        return out
    has_v_zero = v_zeros is not None
    vz_arg = v_zeros if v_zeros is not None else v_scales
    offs = (num_pages * page_size - Tq) if q_offset is None else int(q_offset)
    block_m, block_n = 16, 16
    grid = (triton.cdiv(Tq, block_m), Hq)
    _qsa_sparse_k8v5_triton_kernel[grid](
        q,
        k_int8_pages,
        k_scales,
        v_q5_pages,
        v_scales,
        vz_arg,
        block_indices,
        block_counts,
        out,
        q.stride(0),
        q.stride(1),
        k_int8_pages.stride(0),
        k_int8_pages.stride(1),
        k_int8_pages.stride(2),
        k_scales.stride(0),
        k_scales.stride(1),
        k_scales.stride(2),
        v_q5_pages.stride(0),
        v_q5_pages.stride(1),
        v_q5_pages.stride(2),
        v_scales.stride(0),
        v_scales.stride(1),
        v_scales.stride(2),
        vz_arg.stride(0),
        vz_arg.stride(1),
        vz_arg.stride(2),
        block_indices.stride(0),
        block_indices.stride(1),
        block_indices.stride(2),
        block_counts.stride(0),
        block_counts.stride(1),
        out.stride(0),
        out.stride(1),
        Tq,
        Hq,
        Hkv,
        num_pages,
        block_indices.shape[2],
        float(scale * _LOG2E),
        offs,
        PAGE_SIZE=page_size,
        HEAD_DIM=D,
        Q_BLOCK_SIZE=_Q_BLOCK_SIZE,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CAUSAL=causal,
        HAS_V_ZERO=has_v_zero,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


__all__ = ["qsa_prefill_fp16_triton", "qsa_prefill_k8v5_triton"]
