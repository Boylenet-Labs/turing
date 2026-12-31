# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Wave 11 GQA-fused int32 Split-K INT4-G128 FlashDecode v2.

Pure-Python IEEE-754 tests and receipt schema/OPSEC checks always run with zero
optional dependencies. Direct PyTorch codec/reference/CLI tests also run whenever
``torch`` is installed, without requiring CUDA or Triton.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL_ROOT = REPO_ROOT / "kernels" / "int4_g128_flashdecode_v2"
PKG_ROOT = KERNEL_ROOT / "int4_g128_flashdecode_v2"
RECEIPT_PATH = KERNEL_ROOT / "w11_l4_dual_replica_receipt.json"

if str(KERNEL_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_ROOT))

import int4_g128_flashdecode_v2 as fd_v2  # noqa: E402

TORCH_AVAILABLE = fd_v2.TORCH_AVAILABLE


def _f16(val: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", val))[0])


def _py_pack_int4_g128_i32(
    x: list[list[list[list[float]]]],
    group_size: int = 128,
) -> tuple[list[list[list[list[int]]]], list[list[list[list[float]]]], list[list[list[list[float]]]]]:
    """Zero-dependency pure-Python oracle mirroring pack_kv_int4_g128_i32 bit-for-bit."""
    batch = len(x)
    h_kv = len(x[0])
    seq_len = len(x[0][0])
    head_dim = len(x[0][0][0])
    assert head_dim == 128
    n_groups = (seq_len + group_size - 1) // group_size
    packed: list[list[list[list[int]]]] = []
    scales: list[list[list[list[float]]]] = []
    mins: list[list[list[list[float]]]] = []
    for b in range(batch):
        pb, sb, mb = [], [], []
        for h in range(h_kv):
            seq = x[b][h]
            padded = [seq[min(s, seq_len - 1)] for s in range(n_groups * group_size)]
            sh, mh = [], []
            q_rows: list[list[int]] = []
            for g in range(n_groups):
                grp = padded[g * group_size : (g + 1) * group_size]
                s_vec, m_vec = [], []
                for d in range(head_dim):
                    col = [row[d] for row in grp]
                    mn_h = _f16(min(col))
                    mx_f = max(col)
                    sc_h = _f16(max((mx_f - mn_h) / 15.0, 1e-6))
                    m_vec.append(mn_h)
                    s_vec.append(sc_h)
                sh.append(s_vec)
                mh.append(m_vec)
                for row in grp:
                    q_row = [max(0, min(15, round((row[d] - m_vec[d]) / s_vec[d]))) for d in range(head_dim)]
                    q_rows.append(q_row)
            p_seq: list[list[int]] = []
            for s in range(seq_len):
                words: list[int] = []
                qr = q_rows[s]
                for c in range(16):
                    word = 0
                    for j in range(8):
                        word |= (qr[j * 16 + c] & 0x0F) << (4 * j)
                    if word >= 0x80000000:
                        word -= 0x100000000
                    words.append(word)
                p_seq.append(words)
            pb.append(p_seq)
            sb.append(sh)
            mb.append(mh)
        packed.append(pb)
        scales.append(sb)
        mins.append(mb)
    return packed, scales, mins


def _py_unpack_int4_g128_i32(
    packed: list[list[list[list[int]]]],
    scales: list[list[list[list[float]]]],
    mins: list[list[list[list[float]]]],
    group_size: int = 128,
) -> list[list[list[list[float]]]]:
    out: list[list[list[list[float]]]] = []
    for b, pb in enumerate(packed):
        ob = []
        for h, p_seq in enumerate(pb):
            oh = []
            for s, words in enumerate(p_seq):
                g = s // group_size
                row = [0.0] * 128
                for j in range(8):
                    for c in range(16):
                        nib = (words[c] >> (4 * j)) & 0x0F
                        d = j * 16 + c
                        row[d] = nib * scales[b][h][g][d] + mins[b][h][g][d]
                oh.append(row)
            ob.append(oh)
        out.append(ob)
    return out


def _py_cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-30)


def _py_rand_kv(rng: random.Random, batch: int, h_kv: int, seq_len: int) -> list[list[list[list[float]]]]:
    out = []
    for _ in range(batch):
        bh = []
        for _ in range(h_kv):
            seq = []
            for _ in range(seq_len):
                row = [rng.gauss(0.0, 1.0) for _ in range(128)]
                row[0] *= 4.0
                row[7] *= 3.0
                seq.append(row)
            bh.append(seq)
        out.append(bh)
    return out


def _py_factored_splitk_and_naive_check(
    q: list[list[list[float]]],
    k_raw: list[list[list[list[float]]]],
    v_raw: list[list[list[list[float]]]],
    num_splits: int,
    block_n: int = 64,
    group_size: int = 128,
) -> tuple[float, float, bool]:
    kp, ks, km = _py_pack_int4_g128_i32(k_raw, group_size=group_size)
    vp, vs, vm = _py_pack_int4_g128_i32(v_raw, group_size=group_size)
    k_deq = _py_unpack_int4_g128_i32(kp, ks, km, group_size=group_size)
    v_deq = _py_unpack_int4_g128_i32(vp, vs, vm, group_size=group_size)

    batch = len(q)
    h_q = len(q[0])
    h_kv = len(kp[0])
    seq_len = len(kp[0][0])
    gqa = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(128.0)
    total_blocks = (seq_len + block_n - 1) // block_n
    bps = max(1, (total_blocks + num_splits - 1) // num_splits)

    flat_out: list[float] = []
    flat_ref: list[float] = []
    has_bad = False

    for b in range(batch):
        for hq in range(h_q):
            hkv = hq // gqa
            qv = q[b][hq]
            # Naive FP32 reference over dequantized K/V
            logits = [
                sum(qv[d] * k_deq[b][hkv][s][d] for d in range(128)) * sm_scale
                for s in range(seq_len)
            ]
            mx = max(logits)
            exps = [math.exp(lg - mx) for lg in logits]
            denom = sum(exps)
            ref = [
                sum(exps[s] * v_deq[b][hkv][s][d] for s in range(seq_len)) / denom
                for d in range(128)
            ]

            # Factored Split-K v2 path (with empty splits when start_s >= seq_len)
            sp_acc: list[list[float]] = []
            sp_m: list[float] = []
            sp_l: list[float] = []
            for sp in range(num_splits):
                m_i = -math.inf
                l_i = 0.0
                acc = [0.0] * 128
                for blk in range(sp * bps, (sp + 1) * bps):
                    n0 = blk * block_n
                    if n0 >= seq_len:
                        break
                    n1 = min(n0 + block_n, seq_len)
                    g = n0 // group_size
                    ksc = ks[b][hkv][g]
                    kmn = km[b][hkv][g]
                    vsc = vs[b][hkv][g]
                    vmn = vm[b][hkv][g]
                    bias = sum(qv[d] * kmn[d] for d in range(128))
                    qk_tile: list[float] = []
                    for s in range(n0, n1):
                        words = kp[b][hkv][s]
                        dot = 0.0
                        for j in range(8):
                            for c in range(16):
                                d = j * 16 + c
                                dot += (qv[d] * ksc[d]) * ((words[c] >> (4 * j)) & 0x0F)
                        qk_tile.append((dot + bias) * sm_scale)
                    m_new = max(m_i, max(qk_tile))
                    alpha = math.exp(m_i - m_new) if l_i > 0.0 else 0.0
                    p_tile = [math.exp(x - m_new) for x in qk_tile]
                    p_sum = sum(p_tile)
                    l_i = l_i * alpha + p_sum
                    for j in range(8):
                        for c in range(16):
                            d = j * 16 + c
                            pv_nib = sum(
                                p_tile[idx] * ((vp[b][hkv][n0 + idx][c] >> (4 * j)) & 0x0F)
                                for idx in range(n1 - n0)
                            )
                            acc[d] = acc[d] * alpha + pv_nib * vsc[d] + p_sum * vmn[d]
                    m_i = m_new
                sp_acc.append(acc)
                sp_m.append(m_i)
                sp_l.append(l_i)

            m_max = max(m for m, lv in zip(sp_m, sp_l) if lv > 0.0)
            l_tot = 0.0
            acc_tot = [0.0] * 128
            for acc, mv, lv in zip(sp_acc, sp_m, sp_l):
                alpha = math.exp(mv - m_max) if lv > 0.0 else 0.0
                l_tot += lv * alpha
                for d in range(128):
                    acc_tot[d] += acc[d] * alpha
            out_f16 = [_f16(acc_tot[d] / max(l_tot, 1e-30)) for d in range(128)]
            if any(not math.isfinite(val) for val in out_f16):
                has_bad = True
            flat_out.extend(out_f16)
            flat_ref.extend(ref)

    max_abs = max(abs(a - b) for a, b in zip(flat_out, flat_ref))
    cos_deq = _py_cosine(flat_out, flat_ref)
    return max_abs, cos_deq, has_bad


def test_package_files_ast_and_graceful_guards() -> None:
    py_files = [*sorted(PKG_ROOT.glob("*.py")), KERNEL_ROOT / "bench_and_verify.py"]
    assert len(py_files) == 4
    for path in py_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path.relative_to(REPO_ROOT)))

    triton_src = (PKG_ROOT / "triton_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(triton_src)
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for expected in ("_splitk_gqa_fused_i32_s1", "_splitk_v1_u8_s1", "_splitk_reduce", "run_v2", "run_v1"):
        assert expected in fn_names, f"Missing symbol {expected} in triton_kernels.py"

    assert hasattr(fd_v2, "TRITON_AVAILABLE")
    assert hasattr(fd_v2, "TORCH_AVAILABLE")
    if not fd_v2.TRITON_AVAILABLE or not fd_v2.TORCH_AVAILABLE:
        with pytest.raises(RuntimeError):
            fd_v2.run_v2(None, None, None, None, None, None, None, 1)


def _is_triton_jit_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Call):
        dec = dec.func
    return isinstance(dec, ast.Attribute) and dec.attr == "jit" and isinstance(dec.value, ast.Name) and dec.value.id == "triton"


def test_triton_jit_kernels_have_no_non_constexpr_annotations() -> None:
    """Prevent Triton 3.7+ NameError from global typing annotations like ``: Any``."""
    triton_src = (PKG_ROOT / "triton_kernels.py").read_text(encoding="utf-8")
    tree = ast.parse(triton_src)
    jit_fns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and any(_is_triton_jit_decorator(d) for d in node.decorator_list)
    ]
    assert {fn.name for fn in jit_fns} == {
        "_splitk_gqa_fused_i32_s1",
        "_splitk_v1_u8_s1",
        "_splitk_reduce",
    }
    for fn in jit_fns:
        all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
        for arg in all_args:
            if arg.annotation is None:
                continue
            ann = ast.unparse(arg.annotation)
            assert ann == "tl.constexpr", f"{fn.name}({arg.arg}: {ann}) must omit non-constexpr annotation"


@pytest.mark.parametrize("bad_cu", ["0", "-1", "-0.01", "nan", "inf", "-inf"])
def test_bench_and_verify_rejects_non_positive_cu_per_hour(bad_cu: str) -> None:
    import bench_and_verify

    with pytest.raises(SystemExit) as exc_info:
        bench_and_verify.main(["--cpu-check", "--cu-per-hour", bad_cu])
    assert exc_info.value.code == 2


def test_pure_python_bit_exact_nibble_packing_and_msb_sign_safety() -> None:
    # Force nibble j=7 (bits 28..31) to equal 15 (0xF -> negative signed int32) and j=0..6 distinct.
    row_lo = [float((d // 16 + d % 16) % 15) for d in range(128)]
    row_hi = [15.0 for _ in range(128)]
    data = [[[row_lo if s % 2 == 0 else row_hi for s in range(128)]]]
    packed, scales, mins = _py_pack_int4_g128_i32(data, group_size=128)
    assert len(packed[0][0][0]) == 16
    assert all(word == -1 for word in packed[0][0][1]), "Expected all 8 nibbles == 15 (int32 -1)"
    for c in range(16):
        for j in range(8):
            assert ((packed[0][0][1][c] >> (4 * j)) & 0x0F) == 15
    unpacked = _py_unpack_int4_g128_i32(packed, scales, mins, group_size=128)
    for d in range(128):
        # FP16 scale rounding bound: up to 15 * 0.5 * ULP(1.0) ~= 0.0037 when (15 - row_lo[d]) / 15 is non-dyadic.
        assert unpacked[0][0][0][d] == pytest.approx(row_lo[d], abs=5e-3)
        assert unpacked[0][0][1][d] == pytest.approx(row_hi[d], abs=5e-3)

    # Constant tensor: scales clamp to fp16(1e-6) without NaN/Inf or division by zero.
    const_data = [[[[3.25] * 128 for _ in range(5)]]]
    cp, cs, cm = _py_pack_int4_g128_i32(const_data, group_size=128)
    assert all(math.isfinite(v) and v > 0.0 for v in cs[0][0][0])
    cu = _py_unpack_int4_g128_i32(cp, cs, cm, group_size=128)
    assert all(v == pytest.approx(3.25, abs=1e-3) for row in cu[0][0] for v in row)


@pytest.mark.parametrize(
    "batch,h_q,h_kv,seq_len,num_splits,q_mult",
    [
        (1, 2, 2, 1, 1, 1.0),       # GQA 1:1, S=1
        (1, 8, 2, 127, 2, 1.0),     # GQA 4:1, S=127
        (1, 8, 1, 128, 2, 1.0),     # GQA 8:1, S=128 exact group
        (1, 8, 1, 129, 4, 1.0),     # GQA 8:1, S=129 tail + empty split
        (2, 8, 1, 257, 8, 1.0),     # GQA 8:1, S=257 multi-group tail + empty splits
        (1, 8, 1, 129, 4, 5.0),     # Extreme 5x logits numerical stability
    ],
)
def test_pure_python_factored_splitk_gqa_tails_and_extreme_logits(
    batch: int,
    h_q: int,
    h_kv: int,
    seq_len: int,
    num_splits: int,
    q_mult: float,
) -> None:
    rng = random.Random(20261231 + batch * 17 + h_q * 7 + seq_len * 3 + int(q_mult))
    q = [[[_f16(rng.gauss(0.0, 1.0) * q_mult) for _ in range(128)] for _ in range(h_q)] for _ in range(batch)]
    k_raw = _py_rand_kv(rng, batch, h_kv, seq_len)
    v_raw = _py_rand_kv(rng, batch, h_kv, seq_len)
    max_abs, cos_deq, has_bad = _py_factored_splitk_and_naive_check(q, k_raw, v_raw, num_splits=num_splits)
    assert not has_bad
    assert cos_deq >= 0.99999, f"cos_deq too low: {cos_deq}"
    assert max_abs <= 1e-2, f"max_abs too high: {max_abs}"


@pytest.mark.parametrize("seq_len,expected_ratio", [(4097, 3.758), (8192, 3.765), (16384, 3.765)])
def test_kv_compression_ratio_exact(seq_len: int, expected_ratio: float) -> None:
    batch, h_kv, head_dim, group_size = 4, 4, 128, 128
    n_groups = (seq_len + group_size - 1) // group_size
    kv_fp16_bytes = 2 * batch * h_kv * seq_len * head_dim * 2
    kv_int4_bytes = (
        2 * batch * h_kv * seq_len * 16 * 4
        + 4 * batch * h_kv * n_groups * head_dim * 2
    )
    ratio = round(kv_fp16_bytes / kv_int4_bytes, 3)
    assert ratio >= 3.75
    assert ratio == expected_ratio


def test_wave11_dual_replica_receipt_schema_repro_and_opsec() -> None:
    raw = RECEIPT_PATH.read_text(encoding="utf-8")

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Disallowed non-RFC-8259 constant: {tok}")

    data = json.loads(raw, parse_constant=_reject_const)
    assert data["schema"] == "boylenet.turing.w11_gqa_fused_int4_flashdecode_v2.v1"
    assert data["data_classification"] == "PUBLIC_SYNTHETIC_ONLY"
    assert data["hardware_summary"]["device_name"] == "NVIDIA L4"
    assert data["hardware_summary"]["compute_capability"] == "8.9"
    assert data["hardware_summary"]["torch_version"].startswith("2.14.1")
    assert data["hardware_summary"]["triton_version"] == "3.8.0"

    assert len(data["replicas"]) == 2
    r1, r2 = data["replicas"][0]["benchmark_json"], data["replicas"][1]["benchmark_json"]
    assert r1["test_summary"] == {"total": 12, "passed": 12, "all_passed": True}
    assert r2["test_summary"] == {"total": 12, "passed": 12, "all_passed": True}
    assert r1["tests_12_cases"] == r2["tests_12_cases"]
    assert all(t["pass"] and not t["has_nan_or_inf"] and t["cosine_vs_fp32_deq"] >= 0.99999 for t in r1["tests_12_cases"])

    # Verify headline B=4, S=16384 peak metrics and cross-replica arithmetic
    p1 = next(b for b in r1["benchmarks"] if b["B"] == 4 and b["S"] == 16384)
    p2 = next(b for b in r2["benchmarks"] if b["B"] == 4 and b["S"] == 16384)
    assert p1["v2_speedup_vs_sdpa_cold"] == 2.193
    assert p2["v2_speedup_vs_sdpa_cold"] == 2.199
    assert p1["v2_cold_fp16_eq_gbs"] == 437.86
    assert p2["v2_cold_fp16_eq_gbs"] == 439.25
    assert p1["kv_comp_vs_fp16"] == 3.765
    assert p2["kv_comp_vs_fp16"] == 3.765

    matched_diffs: list[float] = []
    for b1, b2 in zip(r1["benchmarks"], r2["benchmarks"]):
        assert (b1["B"], b1["S"]) == (b2["B"], b2["S"])
        assert b1["kv_comp_vs_fp16"] >= 3.75
        assert abs((b1["fp16_sdpa_cold_ms"] / b1["v2_cold_ms"]) - b1["v2_speedup_vs_sdpa_cold"]) < 0.01
        assert abs((b2["fp16_sdpa_cold_ms"] / b2["v2_cold_ms"]) - b2["v2_speedup_vs_sdpa_cold"]) < 0.01
        if b1["v2_best_sp"] == b2["v2_best_sp"]:
            diff_pct = abs(b1["v2_cold_ms"] - b2["v2_cold_ms"]) / ((b1["v2_cold_ms"] + b2["v2_cold_ms"]) / 2.0) * 100.0
            matched_diffs.append(round(diff_pct, 2))
    assert len(matched_diffs) == 6
    assert data["cross_replica_reproducibility"]["matched_split_cold_l2_rel_diff_pct_range"] == [
        min(matched_diffs),
        max(matched_diffs),
    ]
    assert round(data["cost_estimate"]["estimated_exec_cu"], 2) == 0.14

    # OPSEC check using the repository's canonical scanner (no sensitive literals stored here).
    opsec_path = REPO_ROOT / ".github" / "scripts" / "opsec_hygiene_check.py"
    spec = importlib.util.spec_from_file_location("opsec_hygiene_check", opsec_path)
    assert spec is not None and spec.loader is not None
    opsec_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(opsec_mod)
    for lineno, line in enumerate(raw.splitlines(), 1):
        hits = opsec_mod._scan_line_patterns(line)
        assert hits == [], f"OPSEC hit at receipt line {lineno}: {hits}"
    assert "@" not in raw, "Unexpected email/address token in public receipt"


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_pytorch_pack_unpack_bit_exact_and_oracle_parity() -> None:
    import torch

    torch.manual_seed(20261231)
    x = torch.randn((2, 4, 129, 128), dtype=torch.float32)
    x[:, :, :, 0] *= 4.0
    kp, ks, km = fd_v2.pack_kv_int4_g128_i32(x, group_size=128)
    assert kp.dtype == torch.int32 and kp.shape == (2, 4, 129, 16)
    assert ks.dtype == torch.float16 and ks.shape == (2, 4, 2, 128)
    assert km.dtype == torch.float16 and km.shape == (2, 4, 2, 128)

    # Verify exact alias parity
    kp_alias, ks_alias, km_alias = fd_v2.pack_kv_int4_g128_u32(x, group_size=128)
    assert torch.equal(kp, kp_alias) and torch.equal(ks, ks_alias) and torch.equal(km, km_alias)

    # Verify exact bit-for-bit match against pure-Python oracle on a compact slice
    xs = x[:1, :1, :5, :]
    kp_t, ks_t, km_t = fd_v2.pack_kv_int4_g128_i32(xs, group_size=128)
    kp_p, ks_p, km_p = _py_pack_int4_g128_i32(xs.tolist(), group_size=128)
    assert kp_t.tolist() == kp_p
    assert ks_t.float().tolist() == ks_p
    assert km_t.float().tolist() == km_p

    # Verify MSB nibble 7 == 15 (negative int32) round-trips bit-exact (scale=1.0 exact in FP16)
    hi = torch.full((1, 1, 2, 128), 15.0, dtype=torch.float32)
    hi[:, :, 0, :] = 0.0
    hp, hs, hm = fd_v2.pack_kv_int4_g128_i32(hi, group_size=128)
    assert bool((hp[:, :, 1, :] < 0).all().item())
    for j in range(8):
        assert bool((((hp[:, :, 1, :] >> (4 * j)) & 0x0F) == 15).all().item())
    hu = fd_v2.unpack_kv_int4_g128_i32_fp32(hp, hs, hm, group_size=128)
    assert torch.allclose(hu, hi, atol=0.0, rtol=0.0)

    # Wave 10 v1 uint8 packer round-trip
    vp1, vs1, vm1 = fd_v2.pack_kv_int4_g128_v1(x, group_size=128)
    vu1 = fd_v2.unpack_kv_int4_g128_v1_fp32(vp1, vs1, vm1, group_size=128)
    vu2 = fd_v2.unpack_kv_int4_g128_i32_fp32(kp, ks, km, group_size=128)
    assert torch.allclose(vu1, vu2, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
@pytest.mark.parametrize(
    "batch,h_q,h_kv,seq_len,num_splits,q_mult",
    [
        (1, 4, 4, 1, 1, 1.0),       # GQA 1:1, S=1
        (1, 16, 4, 127, 2, 1.0),    # GQA 4:1, S=127
        (1, 32, 4, 128, 2, 1.0),    # GQA 8:1, S=128
        (1, 32, 4, 129, 4, 1.0),    # GQA 8:1, S=129 tail
        (2, 16, 4, 129, 8, 1.0),    # B=2 empty splits
        (1, 32, 4, 257, 8, 1.0),    # Multi-group tail
        (1, 32, 4, 257, 8, 5.0),    # Extreme 5x logits
    ],
)
def test_pytorch_run_v2_ref_matches_fp32_attention(
    batch: int,
    h_q: int,
    h_kv: int,
    seq_len: int,
    num_splits: int,
    q_mult: float,
) -> None:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(20261231)
    q = (torch.randn((batch, h_q, 1, 128), dtype=torch.float32) * q_mult).half()
    k = torch.randn((batch, h_kv, seq_len, 128), dtype=torch.float32)
    v = torch.randn((batch, h_kv, seq_len, 128), dtype=torch.float32)
    k[:, :, :, 0] *= 4.0
    v[:, :, :, 7] *= 3.0
    kp, ks, km = fd_v2.pack_kv_int4_g128_i32(k, 128)
    vp, vs, vm = fd_v2.pack_kv_int4_g128_i32(v, 128)
    out = fd_v2.run_v2_ref(q, kp, ks, km, vp, vs, vm, num_splits=num_splits, block_n=64)
    assert out.dtype == torch.float16
    assert out.shape == (batch, h_q, 1, 128)
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    ref_deq = fd_v2.fp32_attention_ref(
        q,
        fd_v2.unpack_kv_int4_g128_i32_fp32(kp, ks, km, 128),
        fd_v2.unpack_kv_int4_g128_i32_fp32(vp, vs, vm, 128),
    )
    max_abs = float((out.float() - ref_deq).abs().max().item())
    cos_deq = float(F.cosine_similarity(out.float().reshape(1, -1), ref_deq.reshape(1, -1)).item())
    assert cos_deq >= 0.99999
    assert max_abs <= 1e-2


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_pytorch_guess_roofline_gbs_boundaries_and_unknown() -> None:
    assert fd_v2.guess_roofline_gbs("NVIDIA L4, 23034 MiB") == 300.0
    assert fd_v2.guess_roofline_gbs("NVIDIA L4-24GB") == 300.0
    assert fd_v2.guess_roofline_gbs("NVIDIA L40") is None
    assert fd_v2.guess_roofline_gbs("NVIDIA L40S, 46068 MiB") is None
    assert fd_v2.guess_roofline_gbs("NVIDIA A100-SXM4-80GB") == 2039.0
    assert fd_v2.guess_roofline_gbs("NVIDIA A100-SXM4-40GB") == 1555.0
    assert fd_v2.guess_roofline_gbs("NVIDIA H100 80GB HBM3") == 3350.0
    assert fd_v2.guess_roofline_gbs("NVIDIA RTX PRO 6000 Blackwell") == 1792.0
    assert fd_v2.guess_roofline_gbs("NVIDIA RTX 4090") is None
    assert fd_v2.guess_roofline_gbs("Unknown GPU") is None


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_pytorch_kv_memory_stats_and_guards() -> None:
    import torch

    for seq_len in (4097, 8192, 16384):
        stats = fd_v2.kv_memory_stats(4, seq_len, h_q=32, h_kv=4, head_dim=128)
        assert stats["kv_comp_vs_fp16"] >= 3.75

    sample = torch.randn((1, 4, 4097, 128), dtype=torch.float16)
    kp, ks, km = fd_v2.pack_kv_int4_g128_i32(sample, 128)
    actual_int4_kv = 2 * (kp.numel() * kp.element_size() + (ks.numel() + km.numel()) * ks.element_size())
    actual_fp16_kv = 2 * sample.numel() * sample.element_size()
    stats = fd_v2.kv_memory_stats(1, 4097, h_q=32, h_kv=4, head_dim=128)
    assert stats["kv_int4_bytes"] == actual_int4_kv
    assert stats["kv_fp16_bytes"] == actual_fp16_kv

    with pytest.raises(ValueError, match="head_dim=128"):
        fd_v2.pack_kv_int4_g128_i32(torch.randn((1, 1, 4, 64)))
    with pytest.raises(ValueError, match="S must be >= 1"):
        fd_v2.pack_kv_int4_g128_i32(torch.randn((1, 1, 0, 128)))
    with pytest.raises(ValueError, match="divisible"):
        fd_v2.fp32_attention_ref(
            torch.randn((1, 5, 1, 128)),
            torch.randn((1, 4, 4, 128)),
            torch.randn((1, 4, 4, 128)),
        )
    if not fd_v2.TRITON_AVAILABLE or not torch.cuda.is_available():
        q_cpu = torch.randn((1, 4, 1, 128), dtype=torch.float16)
        with pytest.raises(RuntimeError):
            fd_v2.run_v2(q_cpu, kp, ks, km, kp, ks, km, 1)

    # Validate launch tensor and scratch-buffer guards directly (device-agnostic).
    from int4_g128_flashdecode_v2.triton_kernels import _validate_launch_tensors, _validate_scratch_buf

    q_ok = torch.randn((1, 4, 1, 128), dtype=torch.float16)
    with pytest.raises(ValueError, match="power of 2"):
        _validate_launch_tensors(
            q_ok, kp, ks, km, kp, ks, km,
            expected_last_dim=16, expected_dtype=torch.int32, block_n=8, max_gqa=16,
        )
    with pytest.raises(ValueError, match="power of 2"):
        _validate_launch_tensors(
            q_ok, kp, ks, km, kp, ks, km,
            expected_last_dim=16, expected_dtype=torch.int32, block_n=48, max_gqa=16,
        )
    with pytest.raises(TypeError, match="Expected q dtype"):
        _validate_launch_tensors(
            q_ok.float(), kp, ks, km, kp, ks, km,
            expected_last_dim=16, expected_dtype=torch.int32, block_n=64, max_gqa=16,
        )
    for bad_name in ("ks", "km", "vs", "vm"):
        tensors = {"ks": ks, "km": km, "vs": ks, "vm": km}
        tensors[bad_name] = tensors[bad_name].float()
        with pytest.raises(TypeError, match=f"Expected {bad_name} dtype"):
            _validate_launch_tensors(
                q_ok, kp, tensors["ks"], tensors["km"], kp, tensors["vs"], tensors["vm"],
                expected_last_dim=16, expected_dtype=torch.int32, block_n=64, max_gqa=16,
            )
    with pytest.raises(ValueError, match="num_splits must be >= 1"):
        _validate_launch_tensors(
            q_ok, kp, ks, km, kp, ks, km,
            expected_last_dim=16, expected_dtype=torch.int32, block_n=64, max_gqa=16,
            num_splits=0,
        )
    with pytest.raises(ValueError, match="int32 Triton offset range"):
        _validate_launch_tensors(
            q_ok, kp, ks, km, kp, ks, km,
            expected_last_dim=16, expected_dtype=torch.int32, block_n=64, max_gqa=16,
            num_splits=1 << 22,
        )
    bad_buf = (
        torch.empty((4, 1, 128), dtype=torch.float32),
        torch.empty((4, 1), dtype=torch.float32),
        torch.empty((4, 1), dtype=torch.float32),
        torch.empty((1, 4, 1, 128), dtype=torch.float16),
    )
    with pytest.raises(ValueError, match="buf\\[acc\\] shape mismatch"):
        _validate_scratch_buf(bad_buf, batch=1, h_q=4, num_splits=2, device=q_ok.device)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_bench_and_verify_cpu_check_cli(tmp_path: Path) -> None:
    import bench_and_verify

    out_path = tmp_path / "cpu_check.json"
    rc = bench_and_verify.main(["--cpu-check", "--out-json", str(out_path)])
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "cpu_ref_check"
    assert payload["test_summary"] == {"total": 12, "passed": 12, "all_passed": True}
    assert all(row["pass"] and not row["has_nan_or_inf"] and row["cosine_vs_fp32_deq"] >= 0.99999 for row in payload["tests_12_cases"])
