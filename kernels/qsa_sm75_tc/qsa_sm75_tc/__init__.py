# SPDX-License-Identifier: Apache-2.0
"""Standalone Turing (sm_75) Tensor Core head_dim=256 Sparse QSA Prefill Kernel.

Provides:
- ``qsa_prefill_fp16_sm75``: FP16 paged KV sparse prefill via inline-PTX m16n8k8 MMA.
- ``qsa_prefill_k8v5_sm75``: K8V5 (int8 K + packed 5-bit V) paged KV sparse prefill.
- ``pack_int5`` / ``unpack_int5`` / ``pack_k8v5`` / ``unpack_k8v5``: wire-layout helpers
  matching FreeToken's exact K8V5 bit-packing (8 x 5-bit fields per 5-byte LE group).

K8V5 Storage Contract:
- ``k_int8_pages``: ``[num_pages, page_size, Hkv, 256]`` int8
- ``k_scales``:     ``[num_pages, page_size, Hkv]`` float32  (``k = k_int8 * k_scale``)
- ``v_q5_pages``:   ``[num_pages, page_size, Hkv, 160]`` uint8 (5 bytes per 8 dims, LE)
- ``v_scales``:     ``[num_pages, page_size, Hkv]`` float32
- ``v_zeros``:      optional ``[num_pages, page_size, Hkv]`` float32
  * If ``v_zeros is None`` (default / FreeToken K8V5): signed two's-complement 5-bit
    ``[-16, 15]`` decoded via ``(f ^ 16) - 16``, ``v = signed_v * v_scale``.
  * If ``v_zeros is not None``: unsigned 5-bit ``[0, 31]``, ``v = f * v_scale + v_zero``.
"""

from __future__ import annotations

import importlib
from typing import Any

import torch

HEAD_DIM = 256
V5_PACKED_BYTES = (HEAD_DIM * 5) // 8  # 160


def _load_ext() -> Any:
    try:
        return importlib.import_module("qsa_sm75_tc._ext")
    except ImportError as exc:
        raise ImportError(
            "qsa_sm75_tc CUDA extension is not built yet. Build it with:\n"
            "  python3 setup.py build_ext --inplace\n"
            "or:\n"
            "  pip install --no-build-isolation -e ."
        ) from exc


def qsa_prefill_fp16_sm75(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float | None = None,
    causal: bool = True,
    q_offset: int | None = None,
    fp16_acc_pv: bool = False,
) -> torch.Tensor:
    """Run FP16 sparse-paged QSA prefill using Turing sm_75 m16n8k8 Tensor Cores.

    Args:
        q: ``[Tq, Hq, 256]`` float16.
        k_pages: ``[num_pages, page_size, Hkv, 256]`` float16 (``page_size % 16 == 0``).
        v_pages: ``[num_pages, page_size, Hkv, 256]`` float16.
        block_indices: ``[ceil(Tq/64), Hkv, max_selected]`` int32 sparse page IDs.
        block_counts: ``[ceil(Tq/64), Hkv]`` int32 valid page counts per (q_block, kv_head).
        scale: Softmax scale (defaults to ``256 ** -0.5``).
        causal: Apply causal masking (query ``i`` sees token ``pid*page_size + off <= i + offs``).
        q_offset: Optional explicit causal frame offset ``offs``. Defaults to
            ``num_pages * page_size - Tq`` (bottom-right aligned).
        fp16_acc_pv: Use fp16-accumulate HMMA for ``P @ V`` tiles (2x throughput on
            GeForce RTX 20xx Turing; widened to fp32 accumulator after each 16-key tile).

    Returns:
        ``[Tq, Hq, 256]`` float16 contiguous output tensor.
    """
    if scale is None:
        scale = HEAD_DIM**-0.5
    out: torch.Tensor = _load_ext().qsa_prefill_fp16_sm75(
        q,
        k_pages,
        v_pages,
        block_indices,
        block_counts,
        float(scale),
        bool(causal),
        q_offset,
        bool(fp16_acc_pv),
    )
    return out


def qsa_prefill_k8v5_sm75(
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
    fp16_acc_pv: bool = False,
) -> torch.Tensor:
    """Run K8V5 (int8 K + packed 5-bit V) sparse-paged QSA prefill on Turing sm_75.

    Args:
        q: ``[Tq, Hq, 256]`` float16.
        k_int8_pages: ``[num_pages, page_size, Hkv, 256]`` int8.
        k_scales: ``[num_pages, page_size, Hkv]`` float32.
        v_q5_pages: ``[num_pages, page_size, Hkv, 160]`` uint8 (packed 5-bit V).
        v_scales: ``[num_pages, page_size, Hkv]`` float32.
        v_zeros: Optional ``[num_pages, page_size, Hkv]`` float32. ``None`` selects
            FreeToken symmetric signed int5; non-``None`` selects unsigned uint5
            with ``v = u * v_scale + v_zero``.
        block_indices: ``[ceil(Tq/64), Hkv, max_selected]`` int32.
        block_counts: ``[ceil(Tq/64), Hkv]`` int32.
        scale: Softmax scale (defaults to ``256 ** -0.5``).
        causal: Apply causal masking.
        q_offset: Optional causal frame offset (defaults to ``num_pages * page_size - Tq``).
        fp16_acc_pv: Use fp16-accumulate HMMA for ``P @ V`` tiles (2x GeForce Turing).

    Returns:
        ``[Tq, Hq, 256]`` float16 contiguous output tensor.
    """
    if scale is None:
        scale = HEAD_DIM**-0.5
    out: torch.Tensor = _load_ext().qsa_prefill_k8v5_sm75(
        q,
        k_int8_pages,
        k_scales,
        v_q5_pages,
        v_scales,
        v_zeros,
        block_indices,
        block_counts,
        float(scale),
        bool(causal),
        q_offset,
        bool(fp16_acc_pv),
    )
    return out


def pack_int5(values: torch.Tensor) -> torch.Tensor:
    """Pack int5 (signed ``[-16, 15]``) or uint5 (``[0, 31]``) into 5-byte LE groups.

    8 values along the last dimension pack into 5 ``uint8`` bytes (40 bits LE),
    field ``i`` occupying bits ``[5i, 5i + 5)``.
    """
    if values.shape[-1] % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {values.shape[-1]}")
    u = (values.to(torch.int64) & 0x1F).reshape(*values.shape[:-1], -1, 8)
    bit_shifts = torch.arange(8, dtype=torch.int64, device=values.device) * 5
    acc = (u << bit_shifts).sum(dim=-1, keepdim=True)
    byte_shifts = torch.arange(5, dtype=torch.int64, device=values.device) * 8
    packed = ((acc >> byte_shifts) & 0xFF).to(torch.uint8)
    return packed.reshape(*values.shape[:-1], -1).contiguous()


def unpack_int5(packed: torch.Tensor, signed: bool = True) -> torch.Tensor:
    """Unpack 5-byte LE groups back to int32 values (signed ``[-16, 15]`` or unsigned ``[0, 31]``)."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {packed.dtype}")
    if packed.shape[-1] % 5 != 0:
        raise ValueError(f"Last dim must be divisible by 5, got {packed.shape[-1]}")
    groups = packed.to(torch.int64).reshape(*packed.shape[:-1], -1, 5)
    byte_shifts = torch.arange(5, dtype=torch.int64, device=packed.device) * 8
    acc = (groups << byte_shifts).sum(dim=-1, keepdim=True)
    bit_shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * 5
    fields = ((acc >> bit_shifts) & 0x1F).to(torch.int32)
    if signed:
        fields = (fields ^ 16) - 16
    return fields.reshape(*packed.shape[:-1], -1).contiguous()


def pack_k8v5(
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    asymmetric: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize and pack FP16/FP32 paged K/V into K8V5 layout.

    Returns ``(k_int8_pages, k_scales, v_q5_pages, v_scales, v_zeros)``.
    With ``asymmetric=False`` (default), produces FreeToken's exact symmetric K8V5 format
    (``v_zeros=None``, signed int5 clamped to ``[-15, 15]``).
    """
    kf = k_pages.float()
    k_amax = kf.abs().amax(dim=-1, keepdim=True)
    k_scales = (k_amax / 127.0).clamp_min(1e-8).squeeze(-1).contiguous()
    k_int8 = torch.round(kf / k_scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()

    vf = v_pages.float()
    if asymmetric:
        v_min = vf.amin(dim=-1, keepdim=True)
        v_max = vf.amax(dim=-1, keepdim=True)
        v_scales = ((v_max - v_min) / 31.0).clamp_min(1e-8).squeeze(-1).contiguous()
        v_zeros: torch.Tensor | None = v_min.squeeze(-1).contiguous()
        v_u = torch.round((vf - v_min) / v_scales.unsqueeze(-1)).clamp(0.0, 31.0).to(torch.uint8)
        v_q5 = pack_int5(v_u)
    else:
        v_amax = vf.abs().amax(dim=-1, keepdim=True)
        v_scales = (v_amax / 15.0).clamp_min(1e-8).squeeze(-1).contiguous()
        v_q = torch.round(vf / v_scales.unsqueeze(-1)).clamp(-15.0, 15.0).to(torch.int8)
        v_q5 = pack_int5(v_q)
        v_zeros = None

    return k_int8, k_scales, v_q5, v_scales, v_zeros


def unpack_k8v5(
    k_int8_pages: torch.Tensor,
    k_scales: torch.Tensor,
    v_q5_pages: torch.Tensor,
    v_scales: torch.Tensor,
    v_zeros: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize K8V5 paged buffers to FP32 ``(k_fp32, v_fp32)`` for reference checks."""
    k_fp32 = k_int8_pages.float() * k_scales.float().unsqueeze(-1)
    if v_zeros is None:
        v_vals = unpack_int5(v_q5_pages, signed=True).float()
        v_fp32 = v_vals * v_scales.float().unsqueeze(-1)
    else:
        v_vals = unpack_int5(v_q5_pages, signed=False).float()
        v_fp32 = v_vals * v_scales.float().unsqueeze(-1) + v_zeros.float().unsqueeze(-1)
    return k_fp32, v_fp32


__all__ = [
    "HEAD_DIM",
    "V5_PACKED_BYTES",
    "pack_int5",
    "pack_k8v5",
    "qsa_prefill_fp16_sm75",
    "qsa_prefill_k8v5_sm75",
    "unpack_int5",
    "unpack_k8v5",
]
