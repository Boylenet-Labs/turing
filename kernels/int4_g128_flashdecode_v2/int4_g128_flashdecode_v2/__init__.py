# SPDX-License-Identifier: Apache-2.0
"""Wave 11 GQA-fused ``int32``-vectorized Triton Split-K INT4-G128 FlashDecode v2.

Exports pure-PyTorch packing/dequantization/reference functions when ``torch`` is
installed and gracefully guards GPU Triton kernel execution when ``triton`` or
CUDA is unavailable so CPU-only CI runs cleanly.
"""

from __future__ import annotations

from int4_g128_flashdecode_v2.triton_kernels import (
    TORCH_AVAILABLE,
    TRITON_AVAILABLE,
    run_v1,
    run_v2,
)

if TORCH_AVAILABLE:
    from int4_g128_flashdecode_v2.reference import (
        BW_ROOFLINE_GBS,
        DEFAULT_GROUP_SIZE,
        HEAD_DIM,
        NUM_SUBVECTORS,
        SUBVECTOR_WIDTH,
        fp32_attention_ref,
        guess_roofline_gbs,
        kv_memory_stats,
        pack_kv_int4_g128_i32,
        pack_kv_int4_g128_u32,
        pack_kv_int4_g128_v1,
        run_v2_ref,
        unpack_kv_int4_g128_i32_fp32,
        unpack_kv_int4_g128_u32_fp32,
        unpack_kv_int4_g128_v1_fp32,
    )

    __all__ = [
        "BW_ROOFLINE_GBS",
        "DEFAULT_GROUP_SIZE",
        "HEAD_DIM",
        "NUM_SUBVECTORS",
        "SUBVECTOR_WIDTH",
        "TORCH_AVAILABLE",
        "TRITON_AVAILABLE",
        "fp32_attention_ref",
        "guess_roofline_gbs",
        "kv_memory_stats",
        "pack_kv_int4_g128_i32",
        "pack_kv_int4_g128_u32",
        "pack_kv_int4_g128_v1",
        "run_v1",
        "run_v2",
        "run_v2_ref",
        "unpack_kv_int4_g128_i32_fp32",
        "unpack_kv_int4_g128_u32_fp32",
        "unpack_kv_int4_g128_v1_fp32",
    ]
else:
    HEAD_DIM = 128
    DEFAULT_GROUP_SIZE = 128
    SUBVECTOR_WIDTH = 16
    NUM_SUBVECTORS = 8
    BW_ROOFLINE_GBS = {
        "L4": 300.0,
        "A100-SXM4-40GB": 1555.0,
        "A100-PCIE-40GB": 1555.0,
        "A100-SXM4-80GB": 2039.0,
        "A100": 1555.0,
        "H100": 3350.0,
        "RTX PRO 6000": 1792.0,
        "BLACKWELL": 1792.0,
    }

    __all__ = [
        "BW_ROOFLINE_GBS",
        "DEFAULT_GROUP_SIZE",
        "HEAD_DIM",
        "NUM_SUBVECTORS",
        "SUBVECTOR_WIDTH",
        "TORCH_AVAILABLE",
        "TRITON_AVAILABLE",
        "run_v1",
        "run_v2",
    ]
