#!/usr/bin/env python3
"""Generate publication-grade 300 DPI dark-slate charts from scrubbed receipts.

Reads JSON receipts from ``benchmarks/receipts/`` and writes 9 PNGs into
``charts/`` (auto-populates Panel 2 of ``fa_turing_3way_attribution.png`` when
``benchmarks/receipts/p0a_t4_3way.json`` is present).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPTS_DIR = REPO_ROOT / "benchmarks" / "receipts"
CHARTS_DIR = REPO_ROOT / "charts"

# Dark slate publication palette
BG_FIG = "#0b1120"
BG_AX = "#111827"
GRID = "#1f2937"
BORDER = "#334155"
FG_MAIN = "#f1f5f9"
FG_MUTED = "#94a3b8"

CYAN = "#22d3ee"
EMERALD = "#34d399"
AMBER = "#fbbf24"
ROSE = "#fb7185"
VIOLET = "#a78bfa"
BLUE = "#60a5fa"
SLATE = "#64748b"


def _apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": FG_MAIN,
            "axes.titlecolor": FG_MAIN,
            "xtick.color": FG_MUTED,
            "ytick.color": FG_MUTED,
            "text.color": FG_MAIN,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.facecolor": "#0f172a",
            "legend.edgecolor": BORDER,
            "legend.labelcolor": FG_MAIN,
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "savefig.facecolor": BG_FIG,
            "savefig.edgecolor": BG_FIG,
        }
    )


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Disallowed JSON constant: {token!r}")


def _load_json(name: str) -> dict[str, Any]:
    path = RECEIPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required receipt missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected non-empty JSON object in {name}")
    return data


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: plt.Figure, filename: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    out = CHARTS_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO_ROOT)}")


def chart_fa75_vs_sdpa() -> None:
    t4 = _load_json("fa75_t4.json")
    rtx = _load_json("fa75_2080ti.json")
    if not t4 or not rtx:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    fig.suptitle(
        "ExLlamaV3 fa75 vs PyTorch 2.11 SDPA on Turing (sm_75, D=256, Hq=16, Hkv=4)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    for ax, data, title in (
        (axes[0], t4, "Tesla T4 (40 SMs, 64 KiB SMEM)"),
        (axes[1], rtx, "GeForce RTX 2080 Ti (68 SMs, 64 KiB SMEM)"),
    ):
        rows = data["results"]
        labels = [f"{r['Tq']}x{r['Tkv']}\n{'causal' if r['causal'] else 'full'}" for r in rows]
        fa_tf = [r["fa75_tflops"] for r in rows]
        sdpa_tf = [r["sdpa_tflops"] for r in rows]
        spd = [r["speedup"] for r in rows]
        x = np.arange(len(labels))
        w = 0.37

        b1 = ax.bar(x - w / 2, fa_tf, w, label="ExLlamaV3 fa75", color=CYAN)
        ax.bar(x + w / 2, sdpa_tf, w, label="PyTorch 2.11 SDPA", color=SLATE)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylabel("Effective Throughput (TFLOPS)")
        ax.set_ylim(0, max(fa_tf) * 1.24)
        _style_ax(ax, "y")

        for bar, s in zip(b1, spd, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(fa_tf) * 0.025,
                f"{s:.1f}x",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=EMERALD,
            )
        ax.legend(loc="upper left", fontsize=8.5)

    fig.text(
        0.5,
        -0.025,
        "Source: benchmarks/receipts/fa75_t4.json & fa75_2080ti.json | PyTorch 2.11.0+cu128, CUDA 12.8",
        ha="center",
        fontsize=8,
        color=FG_MUTED,
    )
    _save(fig, "fa75_vs_sdpa_turing.png")


def chart_m1_qsa_tc() -> None:
    t4 = _load_json("m1_qsa_t4.json")
    rtx = _load_json("m1_qsa_2080ti.json")
    if not t4 or not rtx:
        return

    short_names = {
        "tq512_sel16_gqa8_causal": "512 / s16\nGQA-8 C",
        "tq1024_sel16_dense_causal": "1024 / s16\nDense C",
        "tq1024_sel32_gqa8_causal": "1024 / s32\nGQA-8 C",
        "tq2048_sel32_gqa8_causal": "2048 / s32\nGQA-8 C",
        "tq1024_sel32_gqa8_noncausal": "1024 / s32\nGQA-8 NC",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)
    fig.suptitle(
        "qsa_sm75_tc (M1, Inline PTX m16n8k8) vs Triton 3.6 Scalar-FMA Wall (head_dim=256)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    for ax, data, title in (
        (axes[0], t4, "Tesla T4 (40 SMs) — 52/52 checks PASS"),
        (axes[1], rtx, "GeForce RTX 2080 Ti (68 SMs) — 52/52 checks PASS"),
    ):
        benches = data["bench"]
        labels = [short_names.get(b["name"], b["name"]) for b in benches]
        fp16_tc = [b["timings"]["fp16_f32acc"]["effective_tflops"] for b in benches]
        k8v5_tc = [b["timings"]["k8v5_f32acc"]["effective_tflops"] for b in benches]
        tri_fp16 = [b["timings"]["triton_fp16"]["effective_tflops"] for b in benches]
        tri_k8v5 = [b["timings"]["triton_k8v5"]["effective_tflops"] for b in benches]
        spd_fp16 = [b["speedups"]["fp16_f32acc_vs_triton_fp16"] for b in benches]

        x = np.arange(len(labels))
        w = 0.2
        b1 = ax.bar(x - 1.5 * w, fp16_tc, w, label="qsa_sm75_tc FP16", color=CYAN)
        ax.bar(x - 0.5 * w, k8v5_tc, w, label="qsa_sm75_tc K8V5", color=EMERALD)
        ax.bar(x + 0.5 * w, tri_fp16, w, label="Triton 3.6 FP16", color=ROSE)
        ax.bar(x + 1.5 * w, tri_k8v5, w, label="Triton 3.6 K8V5", color=AMBER)

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylabel("Effective Throughput (TFLOPS)")
        ax.set_ylim(0, max(fp16_tc) * 1.24)
        _style_ax(ax, "y")

        for bar, s in zip(b1, spd_fp16, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(fp16_tc) * 0.025,
                f"{s:.1f}x",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=CYAN,
            )
        ax.legend(loc="upper right", fontsize=7.8, ncol=2)

    fig.text(
        0.5,
        -0.025,
        "Source: benchmarks/receipts/m1_qsa_t4.json & m1_qsa_2080ti.json | Labels above FP16 bars show speedup vs Triton 3.6 FP16",
        ha="center",
        fontsize=8,
        color=FG_MUTED,
    )
    _save(fig, "m1_qsa_tc_vs_triton36.png")


def _peak_tops(benchmarks: list[dict[str, Any]]) -> float:
    vals = [float(b["compute_tops"]) for b in benchmarks if "compute_tops" in b]
    if not vals:
        raise ValueError("No compute_tops entries found in benchmarks list")
    return max(vals)


def _bw_for_m(benchmarks: list[dict[str, Any]], m_val: int) -> float:
    for b in benchmarks:
        if b.get("shape_m") == m_val and "memory_gbps" in b:
            return float(b["memory_gbps"])
    return 0.0


def chart_humming_ladder() -> None:
    t4_on = _load_json("humming_t4_patch.json")
    t4_off = _load_json("humming_t4_nopatch.json")
    t4_f4 = _load_json("humming_fork4_t4_full.json")
    rtx_on = _load_json("humming_2080ti_patch.json")
    rtx_off = _load_json("humming_2080ti_nopatch.json")
    rtx_f4 = _load_json("humming_fork4_2080ti.json")
    if not (t4_on and t4_off and t4_f4 and rtx_on and rtx_off and rtx_f4):
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), constrained_layout=True)
    fig.suptitle(
        "Humming sm_75 Precision Ladder & Cubin-Patch Decode Bandwidth Impact (N=K=4096)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    # Left: Peak TOPS ladder across precisions (RTX 2080 Ti + T4 live W4A4 from humming_fork4_t4_full.json)
    ax0 = axes[0]
    t4_w4a4_peak = _peak_tops(t4_f4["rungs"]["W4A4_m8n8k32"]["benchmarks"])
    rungs = [
        ("cuBLAS\nFP16", _peak_tops(rtx_on["cublas_fp16_4096"]), _peak_tops(t4_on["cublas_fp16_4096"])),
        (
            "W8A16\nm16n8k8",
            _peak_tops(rtx_on["rungs"]["W8A16_m16n8k8"]["benchmarks"]),
            _peak_tops(t4_f4["rungs"]["W8A16_m16n8k8"]["benchmarks"]),
        ),
        (
            "W4A16\nf32acc",
            _peak_tops(rtx_on["rungs"]["W4A16_f32acc_m16n8k8"]["benchmarks"]),
            _peak_tops(t4_f4["rungs"]["W4A16_f32acc_m16n8k8"]["benchmarks"]),
        ),
        (
            "W4A16\nf16acc",
            _peak_tops(rtx_on["rungs"]["W4A16_f16acc_m16n8k8"]["benchmarks"]),
            _peak_tops(t4_f4["rungs"]["W4A16_f16acc_m16n8k8"]["benchmarks"]),
        ),
        (
            "W8A8\nm8n8k16",
            _peak_tops(rtx_on["rungs"]["W8A8_m8n8k16"]["benchmarks"]),
            _peak_tops(t4_f4["rungs"]["W8A8_m8n8k16"]["benchmarks"]),
        ),
        (
            "W4A8\nm8n8k16",
            _peak_tops(rtx_on["rungs"]["W4A8_m8n8k16"]["benchmarks"]),
            _peak_tops(t4_f4["rungs"]["W4A8_m8n8k16"]["benchmarks"]),
        ),
        (
            "W4A4 gs128\n(m8n8k32)",
            _peak_tops(rtx_f4["rungs"]["W4A4_gs128_m8n8k32"]["benchmarks"]),
            0.0,
        ),
        (
            "W4A4 gs0 /\nT4 unified*",
            _peak_tops(rtx_f4["rungs"]["W4A4_gs0_m8n8k32"]["benchmarks"]),
            t4_w4a4_peak,
        ),
    ]
    labels = [r[0] for r in rungs]
    rtx_vals = [r[1] for r in rungs]
    t4_vals = [r[2] for r in rungs]
    x = np.arange(len(labels))
    w = 0.39
    b_rtx = ax0.bar(x - w / 2, rtx_vals, w, label="RTX 2080 Ti (68 SMs)", color=CYAN)
    b_t4 = ax0.bar(x + w / 2, t4_vals, w, label="Tesla T4 (40 SMs, fork4_t4_full)", color=VIOLET)
    ax0.set_title("Peak Measured Compute (TOPS / FP16 TFLOPS)", fontsize=10.8, fontweight="bold", pad=10)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.5)
    ax0.set_ylabel("Peak Throughput (TOPS / TFLOPS)")
    ax0.set_ylim(0, max(rtx_vals) * 1.19)
    _style_ax(ax0, "y")
    for bar, v in zip(b_rtx, rtx_vals, strict=True):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.5,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=CYAN,
        )
    for bar, v in zip(b_t4, t4_vals, strict=True):
        if v > 0:
            ax0.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2.5,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color=VIOLET,
            )
    ax0.legend(loc="upper left", fontsize=8.0)

    # Right: Patch disabled ("1") vs enabled ("0") decode BW regression
    ax1 = axes[1]
    bw_cases = [
        (
            "T4 W8A16\nM=1",
            _bw_for_m(t4_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1),
            _bw_for_m(t4_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1),
        ),
        (
            "T4 W8A16\nM=32",
            _bw_for_m(t4_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32),
            _bw_for_m(t4_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32),
        ),
        (
            "T4 W8A8\nM=1",
            _bw_for_m(t4_on["rungs"]["W8A8_m8n8k16"]["benchmarks"], 1),
            _bw_for_m(t4_off["rungs"]["W8A8_m8n8k16"]["benchmarks"], 1),
        ),
        (
            "2080 Ti\nW8A16 M=1",
            _bw_for_m(rtx_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1),
            _bw_for_m(rtx_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1),
        ),
        (
            "2080 Ti\nW8A16 M=32",
            _bw_for_m(rtx_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32),
            _bw_for_m(rtx_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32),
        ),
        (
            "2080 Ti\nMoE M=1",
            _bw_for_m(rtx_on["rungs"]["MoE_W4A16_64E_top8"]["benchmarks"], 1),
            _bw_for_m(rtx_off["rungs"]["MoE_W4A16_64E_top8"]["benchmarks"], 1),
        ),
    ]
    c_labels = [c[0] for c in bw_cases]
    on_vals = [c[1] for c in bw_cases]
    off_vals = [c[2] for c in bw_cases]
    x2 = np.arange(len(c_labels))
    ax1.bar(x2 - w / 2, on_vals, w, label='Cubin Patch ON (disabled="0")', color=EMERALD)
    b_off = ax1.bar(x2 + w / 2, off_vals, w, label='Cubin Patch OFF (disabled="1")', color=ROSE)
    ax1.set_title("Decode Bandwidth: Patch ON vs OFF (GB/s)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xticks(x2)
    ax1.set_xticklabels(c_labels, fontsize=7.8)
    ax1.set_ylabel("Effective Memory Bandwidth (GB/s)")
    ax1.set_ylim(0, max(on_vals) * 1.2)
    _style_ax(ax1, "y")
    for bar, v_on, v_off in zip(b_off, on_vals, off_vals, strict=True):
        pct = (v_off / v_on - 1.0) * 100.0 if v_on else 0.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8.0,
            f"{pct:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=ROSE,
        )
    ax1.legend(loc="upper left", fontsize=8.0)

    fig.text(
        0.5,
        -0.025,
        "Source: humming_{t4,2080ti}_{patch,nopatch}.json, humming_fork4_2080ti.json & humming_fork4_t4_full.json | *T4 receipt uses unified W4A4_m8n8k32 (peak 54.21 @ M=512; 48.16 @ M=2048)",
        ha="center",
        fontsize=7.7,
        color=FG_MUTED,
    )
    _save(fig, "humming_sm75_precision_ladder.png")


def chart_sage_amdahl() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), constrained_layout=True)
    fig.suptitle(
        "Why SageAttention INT8 on Turing (sm_75) Is an Honest NO-GO (First-Principles Audit)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    ax0 = axes[0]
    cats = ["FP16 FlashAttention\n(ideal T4, D=128)", "Sage INT8 QK + FP16 PV\n(ideal T4, D=128)"]
    qk = np.array([3.94, 1.97])
    pv = np.array([3.94, 3.94])
    exp2 = np.array([0.98, 0.98])
    x = np.arange(len(cats))
    ax0.bar(x, qk, 0.52, label="QK^T (FP16 65 TF vs INT8 130 TOPS)", color=CYAN)
    ax0.bar(x, pv, 0.52, bottom=qk, label="PV (FP16 65 TF — unquantized)", color=VIOLET)
    ax0.bar(x, exp2, 0.52, bottom=qk + pv, label="exp2 SFU (1.02 T-exp2/s — unquantized)", color=AMBER)
    ax0.set_title("Per-N² Compute Time Breakdown (ps)", fontsize=11, fontweight="bold", pad=10)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cats, fontsize=9)
    ax0.set_ylabel("Idealized Time (ps · N²)")
    ax0.set_ylim(0, 11.2)
    _style_ax(ax0, "y")
    for idx, total in enumerate(qk + pv + exp2):
        note = f"{total:.2f} ps·N²" if idx == 0 else f"{total:.2f} ps·N²\n(1.29x ceiling)"
        ax0.text(idx, total + 0.22, note, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=EMERALD if idx else FG_MAIN)
    ax0.legend(loc="upper right", fontsize=7.9)

    ax1 = axes[1]
    labels = [
        "Kernel\nD=64",
        "Kernel\nD=128",
        "LLM Prefill\n16K (GQA-8)",
        "LLM Prefill\n32K (GQA-8)",
        "LLM Prefill\n64K (GQA-8)",
        "DiT Step\n16K (MHA)",
        "DiT Step\n64K (MHA)",
    ]
    ceilings = [1.25, 1.29, 1.05, 1.09, 1.14, 1.10, 1.20]
    colors = [CYAN, CYAN, AMBER, AMBER, AMBER, VIOLET, VIOLET]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, ceilings, height=0.58, color=colors)
    ax1.axvline(2.0, color=ROSE, linestyle="--", linewidth=1.6, label='Marketing "2.0x" myth')
    ax1.axvline(1.0, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.8, 2.18)
    ax1.set_xlabel("Idealized Upper-Bound Speedup (×)")
    ax1.set_title("Amdahl Upper Bounds vs 2x Headline Claim", fontsize=11, fontweight="bold", pad=10)
    _style_ax(ax1, "x")
    for bar, v in zip(bars, ceilings, strict=True):
        ax1.text(v + 0.025, bar.get_y() + bar.get_height() / 2, f"{v:.2f}x", va="center", fontsize=8.3, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.3)

    fig.text(
        0.5,
        -0.025,
        "Source: static first-principles audit of thu-ml/SageAttention@eed55af (v2.2.0) | Excludes quant overhead, sync HBM loads & 1 CTA/SM occupancy loss",
        ha="center",
        fontsize=8,
        color=FG_MUTED,
    )
    _save(fig, "sage_attention_amdahl_roofline.png")


def chart_tok_per_watt_crown() -> None:
    diag = _load_json("p1b_arl_cpu_diag_followup.json")
    sb = _load_json("p1b_arl_sustained_batching.json")
    fa_t4 = _load_json("fa_turing_fork_t4.json")
    fa_rtx = _load_json("fa_turing_fork_2080ti.json")
    qsa_t4 = _load_json("m1_qsa_t4.json")
    qsa_rtx = _load_json("m1_qsa_2080ti.json")

    # Read cold_idle & matched whole-run sustained windows directly from receipts (RAPL pkg/psys)
    idle_pkg_w = float(diag["cold_idle"]["pkg_w"])
    idle_psys_w = float(diag["cold_idle"]["psys_w"])
    cpu_sust = diag["cpu_gemma4_sustained"]
    cpu_tg_sust = float(cpu_sust["result"]["tg_tok_s"])
    cpu_pkg_w = float(cpu_sust["avg_pkg_w_all"])
    cpu_psys_w = float(cpu_sust["avg_psys_w_all"])
    vk_sust = sb["sustained_640tok"]
    vk_tg_sust = float(vk_sust["tg_tok_s"])
    vk_pkg_w = float(vk_sust["power"]["avg_pkg_w"])
    vk_psys_w = float(vk_sust["power"]["avg_psys_w"])

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)
    fig.suptitle(
        "Heterogeneous Silicon Economics: Arrow Lake RAPL Energy (Matched Windows) & Turing TDP",
        fontsize=12.6,
        fontweight="bold",
        y=1.06,
    )

    # Left: Arrow Lake CPU-only vs Vulkan 1.4 gross vs net-of-idle J/tok (matched whole-run windows)
    ax0 = axes[0]
    cats = ["RAPL pkg\nGross J/tok", "RAPL pkg\nNet-of-Idle*", "RAPL psys\nGross J/tok", "RAPL psys\nNet-of-Idle*"]
    cpu_j = [
        cpu_pkg_w / cpu_tg_sust,
        (cpu_pkg_w - idle_pkg_w) / cpu_tg_sust,
        cpu_psys_w / cpu_tg_sust,
        (cpu_psys_w - idle_psys_w) / cpu_tg_sust,
    ]
    vk_j = [
        vk_pkg_w / vk_tg_sust,
        (vk_pkg_w - idle_pkg_w) / vk_tg_sust,
        vk_psys_w / vk_tg_sust,
        (vk_psys_w - idle_psys_w) / vk_tg_sust,
    ]
    x0 = np.arange(len(cats))
    w0 = 0.36
    b_cpu = ax0.bar(x0 - w0 / 2, cpu_j, w0, label=f"CPU-only ({cpu_tg_sust:.2f} tok/s, avg_all)", color=AMBER)
    b_vk = ax0.bar(x0 + w0 / 2, vk_j, w0, label=f"Arc Vulkan 1.4 ({vk_tg_sust:.2f} tok/s, avg_all)", color=EMERALD)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(cats, fontsize=8.3)
    ax0.set_ylabel("Energy per Sustained Token (J/tok, lower is better)")
    ax0.set_ylim(0, max(vk_j) * 1.25)
    ax0.set_title("Arrow Lake Gemma-4-26B: Matched Whole-Run Energy", fontsize=10.3, fontweight="bold", pad=10)
    _style_ax(ax0, "y")
    for bar, v in zip(b_cpu, cpu_j, strict=True):
        ax0.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=AMBER)
    for bar, v in zip(b_vk, vk_j, strict=True):
        ax0.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=EMERALD)
    ax0.annotate(
        "CPU wins gross\n& matched net!",
        xy=(1 - w0 / 2, cpu_j[1] + 0.6),
        xytext=(0.98, 6.2),
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        color=AMBER,
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.1},
    )
    ax0.legend(loc="upper left", fontsize=7.7)

    # Right: Turing kernel efficiency (measured TFLOPS / rated TDP-Watt — kept strictly separate from RAPL!)
    ax1 = axes[1]
    fa_t4_d64 = max(r["tflops"] for r in fa_t4["results"] if r["D"] == 64)
    fa_t4_d128 = max(r["tflops"] for r in fa_t4["results"] if r["D"] == 128)
    fa_rtx_d64 = max(r["tflops"] for r in fa_rtx["results"] if r["D"] == 64)
    fa_rtx_d128 = max(r["tflops"] for r in fa_rtx["results"] if r["D"] == 128)
    qsa_t4_peak = max(b["timings"]["fp16_f32acc"]["effective_tflops"] for b in qsa_t4["bench"])
    qsa_rtx_peak = max(b["timings"]["fp16_f32acc"]["effective_tflops"] for b in qsa_rtx["bench"])

    k_labels = ["FA-Turing\nD=64 Peak", "FA-Turing\nD=128 Peak", "qsa_sm75_tc\nFP16 Peak"]
    t4_eff = [fa_t4_d64 / 70.0, fa_t4_d128 / 70.0, qsa_t4_peak / 70.0]
    rtx_eff = [fa_rtx_d64 / 250.0, fa_rtx_d128 / 250.0, qsa_rtx_peak / 250.0]
    x = np.arange(len(k_labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, t4_eff, w, label="Tesla T4 (70 W rated TDP)", color=CYAN)
    b2 = ax1.bar(x + w / 2, rtx_eff, w, label="RTX 2080 Ti (250 W rated TDP)", color=VIOLET)
    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels, fontsize=8.8)
    ax1.set_ylabel("Kernel Efficiency (TFLOPS / Rated TDP-Watt)")
    ax1.set_ylim(0, max(t4_eff) * 1.24)
    ax1.set_title("Turing Kernel TFLOPS per Rated TDP-Watt (Separate Basis)", fontsize=10.3, fontweight="bold", pad=10)
    _style_ax(ax1, "y")
    for bar, v in zip(b1, t4_eff, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CYAN)
    for bar, v in zip(b2, rtx_eff, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=VIOLET)
    ax1.legend(loc="upper left", fontsize=8.0)

    fig.text(
        0.5,
        -0.025,
        f"Source: p1b_arl_{{cpu_diag_followup,sustained_batching}}.json (*RAPL cold_idle={idle_pkg_w:.2f} W pkg / {idle_psys_w:.2f} W psys; NOT wall meter) & fa_turing_fork_*.json / m1_qsa_*.json (TDP basis)",
        ha="center",
        fontsize=7.5,
        color=FG_MUTED,
    )
    _save(fig, "tok_per_watt_crown.png")


def chart_rocev2_kv() -> None:
    eq = _load_json("p1b_tcp_vs_rdma_equiv.json")
    sw = _load_json("p1b_rdma_sync_window.json")
    if not (eq and sw):
        return

    mat = eq["equivalent_matrix_slots8"]
    encs = ["fp16", "k8v4", "k4v4"]
    tcp_client_ms = [mat[e]["tcp"]["client_summary"]["median_wall_ms"] for e in encs]
    tcp_srv_ms = [mat[e]["tcp"]["server_summary"]["median_wall_ms"] for e in encs]
    rdma_cli_ms = [mat[e]["rdma"]["client_summary"]["median_wall_ms"] for e in encs]
    clean_sw = sw["ib_write_bw_sustained"]["clean_pair1_pair2"]["summary"]
    bd_sw = sw["bd_roce_kv_xfer_crc32c_sustained"]["clean_pair1_pair2"]["summary"]
    diag_eq = eq["diagnostics"]
    peak_gbps = float(clean_sw["cw_agg_rx_hw_gbps_max"])
    med_gbps = float(clean_sw["cw_agg_rx_hw_gbps_median"])
    pair1_gbps = float(clean_sw["cw_pair1_tx_hw_gbps_median"])
    mag_tcp_k8v4 = float(mat["k8v4"]["tcp"]["client_summary"]["median_throughput_gbps"])
    mag_rdma_k8v4 = float(mat["k8v4"]["rdma"]["client_summary"]["median_throughput_gbps"])
    iperf1 = float(diag_eq["iperf3_tcp_1stream"]["recv_gbps"])
    iperf4 = float(diag_eq["iperf3_tcp_4stream"]["recv_gbps"])
    bd_hw_med = float(bd_sw["cw_agg_rx_hw_gbps_median"])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), constrained_layout=True)
    fig.suptitle(
        "25GbE RoCEv2 KV-Slab Transfer: Server-Wire vs Client Double-SHA Artifact & Sync-Window Peak",
        fontsize=12.6,
        fontweight="bold",
        y=1.06,
    )

    # Left: Apples-to-apples server-wire vs client double-SHA-256 latency (log scale)
    ax0 = axes[0]
    labels = ["fp16\n(1024 MiB)", "k8v4\n(448 MiB, 2.29x)", "k4v4\n(268 MiB, 3.82x)"]
    x = np.arange(len(labels))
    w = 0.26
    ax0.bar(x - w, tcp_client_ms, w, label="TCP client (incl. 2×SHA-256!)", color=ROSE)
    b_srv = ax0.bar(x, tcp_srv_ms, w, label="TCP server wire recv (apples-to-apples)", color=AMBER)
    b_rd = ax0.bar(x + w, rdma_cli_ms, w, label="RoCEv2 RDMA slots=8 client", color=CYAN)
    ax0.set_yscale("log")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.4)
    ax0.set_ylabel("Median Transfer Time (ms, log scale)")
    ax0.set_ylim(100, 40000)
    ax0.set_title("mag-roce-kv-bench: Same-Encoding Wire Comparison", fontsize=10.5, fontweight="bold", pad=10)
    _style_ax(ax0, "y")
    for i in range(len(encs)):
        ratio = tcp_srv_ms[i] / rdma_cli_ms[i]
        ax0.text(
            b_rd[i].get_x() + b_rd[i].get_width() / 2,
            rdma_cli_ms[i] * 1.18,
            f"wire\n{ratio:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=EMERALD,
        )
        ax0.text(
            b_srv[i].get_x() + b_srv[i].get_width() / 2,
            tcp_srv_ms[i] * 1.15,
            f"{tcp_srv_ms[i]:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=AMBER,
        )
    ax0.legend(loc="upper right", fontsize=7.5)

    # Right: Fabric bandwidth comparison incl. synchronized common-window dual-pair 49.705 Gbps
    ax1 = axes[1]
    bw_labels = [
        "mag-TCP\n(2×SHA-256)",
        "mag-RDMA\nk8v4 (slots=8)",
        "iperf3 TCP\n1-stream",
        "bd_roce_kv\nCW HW med",
        "iperf3 TCP\n4-stream",
        "ib_write_bw\n1-pair (25G)",
        "Dual-pair CW\nmed (50G)",
        "Dual-pair CW\npeak (50G)",
    ]
    bw_vals = [mag_tcp_k8v4, mag_rdma_k8v4, iperf1, bd_hw_med, iperf4, pair1_gbps, med_gbps, peak_gbps]
    bw_cols = [ROSE, CYAN, AMBER, BLUE, AMBER, VIOLET, EMERALD, EMERALD]
    y_pos = np.arange(len(bw_labels))
    bars1 = ax1.barh(y_pos, bw_vals, height=0.60, color=bw_cols)
    ax1.axvline(25.0, color=SLATE, linestyle=":", linewidth=1.1, label="25G / 50G wire")
    ax1.axvline(50.0, color=SLATE, linestyle="--", linewidth=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(bw_labels, fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 58.0)
    ax1.set_xlabel("Throughput (Gbps)")
    ax1.set_title(f"25GbE/50GbE Fabric Ceiling ({peak_gbps:.3f} Gbps = 99.41% wire)", fontsize=10.3, fontweight="bold", pad=10)
    _style_ax(ax1, "x")
    for bar, v in zip(bars1, bw_vals, strict=True):
        ax1.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.2f} Gbps", va="center", fontsize=7.5, fontweight="bold")

    fig.text(
        0.5,
        -0.025,
        "Source: p1b_tcp_vs_rdma_equiv.json & p1b_rdma_sync_window.json (CW≈9.25s, clean skew ≤0.06 ms) | Client 39.4x/41.2x (tcp fp16 vs rdma k4v4) is Broadwell no_sha_ni 2×SHA-256 artifact",
        ha="center",
        fontsize=7.6,
        color=FG_MUTED,
    )
    _save(fig, "rocev2_kv_transfer_latency.png")


def chart_exl3_hgemm_m_crossover() -> None:
    rtx = _load_json("p0c_2080ti_crossover.json")
    t4 = _load_json("p0c_t4_crossover.json")
    if not rtx or not t4:
        return

    def _slice(data: dict[str, Any], n_val: int, k_val: int) -> list[dict[str, Any]]:
        rows = [r for r in data["results"] if r["n"] == n_val and r["k"] == k_val]
        rows.sort(key=lambda r: r["m"])
        return rows

    rtx_rows = _slice(rtx, 4096, 11008)
    t4_rows = _slice(t4, 11008, 4096)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)
    fig.suptitle(
        "ExLlamaV3 hgemm_f16acc M=1..4096 Crossover & Config<128,true> Rejection (sm_75)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    ax0 = axes[0]
    m_vals = np.array([r["m"] for r in rtx_rows])
    x_idx = np.arange(len(m_vals))
    c32 = [r["impls"]["cublas_fp32acc"]["tflops_median"] for r in rtx_rows]
    c16 = [r["impls"]["cublas_fp16acc"]["tflops_median"] for r in rtx_rows]
    k64 = [r["impls"]["exl3_cfg64"]["tflops_median"] for r in rtx_rows]
    k128 = [r["impls"]["exl3_cfg128"]["tflops_median"] for r in rtx_rows]

    win_indices = [i for i, m in enumerate(m_vals) if 96 <= m <= 128]
    if win_indices:
        ax0.axvspan(win_indices[0] - 0.4, win_indices[-1] + 0.4, color=EMERALD, alpha=0.14, label="Opt-in window (M=96–128, cuBLAS dip)")

    ax0.plot(x_idx, c32, marker="o", ms=4, lw=1.7, color=SLATE, linestyle="--", label="cuBLAS FP32-acc")
    ax0.plot(x_idx, c16, marker="s", ms=3.8, lw=1.8, color=AMBER, label="cuBLAS FP16-acc")
    ax0.plot(x_idx, k64, marker="^", ms=5.0, lw=2.2, color=CYAN, label="Config<64,true> (48 KiB SMEM-lim, 7/72 wins)")
    ax0.plot(x_idx, k128, marker="v", ms=4.5, lw=1.9, color=ROSE, linestyle="-.", label="Config<128,true> (64 KiB, 0/72 wins)")

    tick_keep = [i for i, m in enumerate(m_vals) if m in (1, 16, 64, 96, 128, 160, 256, 512, 1024, 2048, 4096)]
    ax0.set_xticks(tick_keep)
    ax0.set_xticklabels([str(int(m_vals[i])) for i in tick_keep], fontsize=8.0, rotation=30)
    ax0.set_xlabel("M (Batch × Sequence Tokens)")
    ax0.set_ylabel("Median Throughput (TFLOPS)")
    ax0.set_ylim(0, max(c16) * 1.18)
    ax0.set_title("RTX 2080 Ti (68 SMs) — N=4096, K=11008 (grid_n=64)", fontsize=10.5, fontweight="bold", pad=10)
    _style_ax(ax0, "both")

    idx_128 = list(m_vals).index(128)
    ax0.annotate(
        f"1.27x vs cuBLAS dip\n({k64[idx_128]:.1f} vs {c16[idx_128]:.1f} TF)",
        xy=(idx_128, k64[idx_128]),
        xytext=(idx_128 - 2.6, max(c16) * 0.84),
        fontsize=7.5,
        fontweight="bold",
        color=EMERALD,
        arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.1},
    )
    ax0.annotate(
        "0.63–0.66x\nvs cuBLAS",
        xy=(len(m_vals) - 2, k64[-2]),
        xytext=(len(m_vals) - 5.2, 18.0),
        fontsize=7.5,
        color=CYAN,
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 1.0},
    )
    ax0.legend(loc="upper left", fontsize=7.2)

    ax1 = axes[1]
    t_vals = np.array([r["m"] for r in t4_rows])
    tx = np.arange(len(t_vals))
    tc32 = [r["impls"]["cublas_fp32acc"]["tflops_median"] for r in t4_rows]
    tc16 = [r["impls"]["cublas_fp16acc"]["tflops_median"] for r in t4_rows]
    tk64 = [r["impls"]["exl3_cfg64"]["tflops_median"] for r in t4_rows]
    tk128 = [r["impls"]["exl3_cfg128"]["tflops_median"] for r in t4_rows]

    ax1.plot(tx, tc32, marker="o", ms=4, lw=1.7, color=SLATE, linestyle="--", label="cuBLAS FP32-acc")
    ax1.plot(tx, tc16, marker="s", ms=3.8, lw=1.8, color=AMBER, label="cuBLAS FP16-acc")
    ax1.plot(tx, tk64, marker="^", ms=5.0, lw=2.2, color=CYAN, label="Config<64,true> (48 KiB)")
    ax1.plot(tx, tk128, marker="v", ms=4.5, lw=1.9, color=ROSE, linestyle="-.", label="Config<128,true> (64 KiB)")

    ttick = [i for i, m in enumerate(t_vals) if m in (1, 16, 64, 96, 128, 160, 256, 512, 1024, 2048, 4096)]
    ax1.set_xticks(ttick)
    ax1.set_xticklabels([str(int(t_vals[i])) for i in ttick], fontsize=7.8, rotation=30)
    ax1.set_xlabel("M (Batch × Sequence Tokens)")
    ax1.set_ylabel("Median Throughput (TFLOPS)")
    ax1.set_ylim(0, max(tc16) * 1.2)
    ax1.set_title("Tesla T4 (40 SMs, 71/72 JSON losses) — N=11008, K=4096", fontsize=10.2, fontweight="bold", pad=10)
    _style_ax(ax1, "both")

    ax1.annotate(
        f"cuBLAS 12.8 cliff\n({tc16[-1]:.2f} TF @ M=4096)",
        xy=(len(t_vals) - 1, tc16[-1]),
        xytext=(len(t_vals) - 6.6, 2.2),
        fontsize=7.5,
        fontweight="bold",
        color=AMBER,
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.1},
    )
    ax1.legend(loc="upper left", fontsize=7.3)

    fig.text(
        0.5,
        -0.025,
        "Source: p0c_{2080ti,t4}_crossover.json (mcboyle/exllamav3@9dfc771, 72 shapes × 5 impls, 50 reps) | Opt-in EXL3_HGEMM_F16ACC=1 (96<=M<=128 single-wave)",
        ha="center",
        fontsize=7.8,
        color=FG_MUTED,
    )
    _save(fig, "exl3_hgemm_m_crossover.png")


def chart_rocev2_kv_vs_recompute() -> None:
    kv = _load_json("p1b_kv_transfer_vs_recompute.json")
    ppl = _load_json("p1b_kv_codec_ppl_2080ti.json")
    bonus = _load_json("p1b_bonus_2080ti.json")
    if not kv or not ppl or not bonus:
        return

    rows = kv["curve_table_S512_to_S32768"]
    seq = np.array([r["seq_len"] for r in rows], dtype=float)
    rtx_fa = np.array([r["prefill_qwen3_1_7b_ms"]["rtx_2080ti_fa_turing"]["ms"] for r in rows])
    t4_fa = np.array([r["prefill_qwen3_1_7b_ms"]["tesla_t4_fa_turing_unthrottled_fit"]["ms"] for r in rows])
    roce_fp16 = np.array([r["transfer_qwen3_1_7b_wire_ms"]["roce_ib_line_rate_clean"]["fp16"]["total_ms"] for r in rows])
    roce_k8v4 = np.array([r["transfer_qwen3_1_7b_wire_ms"]["roce_ib_line_rate_clean"]["k8v4"]["total_ms"] for r in rows])
    roce_k4v4 = np.array([r["transfer_qwen3_1_7b_wire_ms"]["roce_ib_line_rate_clean"]["k4v4"]["total_ms"] for r in rows])
    mag_tcp_k8v4 = np.array([r["transfer_qwen3_1_7b_wire_ms"]["tcp_mag_kv_slots8"]["k8v4"]["total_ms"] for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)
    fig.suptitle(
        "25GbE RoCEv2 KV Transfer vs Prefill Recomputation & KV-Codec ΔPPL Rescue (Qwen3-1.7B, n=511)",
        fontsize=12.6,
        fontweight="bold",
        y=1.06,
    )

    ax0 = axes[0]
    ax0.loglog(seq, mag_tcp_k8v4, marker="x", ms=5.5, lw=1.8, color=ROSE, linestyle=":", label="mag-TCP k8v4 (0.58 Gbps, 2×SHA-256)")
    ax0.loglog(seq, t4_fa, marker="o", ms=4.5, lw=2.0, color=VIOLET, linestyle="--", label="T4 FA-Turing prefill (fit; 8K meas. 85°C)")
    ax0.loglog(seq, rtx_fa, marker="s", ms=4.5, lw=2.3, color=AMBER, label="RTX 2080 Ti FA-Turing prefill (meas.)")
    ax0.loglog(seq, roce_fp16, marker="^", ms=4.5, lw=1.9, color=SLATE, label="RoCEv2 24.86 Gbps fp16 (S*=14 extrap.)")
    ax0.loglog(seq, roce_k8v4, marker="D", ms=4.5, lw=2.1, color=CYAN, label="RoCEv2 24.86 Gbps k8v4 (S*=9 extrap.)")
    ax0.loglog(seq, roce_k4v4, marker="v", ms=4.5, lw=1.9, color=EMERALD, label="RoCEv2 24.86 Gbps k4v4 (S*=8 extrap.)")

    ax0.set_xticks(seq)
    ax0.set_xticklabels([f"{int(s)//1024}K" if s >= 1024 else str(int(s)) for s in seq], fontsize=8.3)
    ax0.get_xaxis().set_major_formatter(
        matplotlib.ticker.FixedFormatter([f"{int(s)//1024}K" if s >= 1024 else str(int(s)) for s in seq])
    )
    ax0.set_xlabel("Context Sequence Length S (tokens, log₂; S*<512 extrapolated)")
    ax0.set_ylabel("Latency (ms, log scale)")
    ax0.set_title("KV Transfer vs Prefill Recompute (S=512..32K)", fontsize=10.5, fontweight="bold", pad=10)
    _style_ax(ax0, "both")
    ax0.annotate(
        f"k8v4 9.34x faster\n@ 32K ({roce_k8v4[-1]:.0f} vs {rtx_fa[-1]:.0f} ms)",
        xy=(seq[-1], roce_k8v4[-1]),
        xytext=(seq[-4], 24),
        fontsize=7.6,
        fontweight="bold",
        color=CYAN,
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 1.1},
    )
    ax0.legend(loc="upper left", fontsize=7.1)

    ax1 = axes[1]
    ctx_rows = {r["codec"]: r for r in ppl["results"]["ctx2048_eval512"]}
    fp16_ppl = ctx_rows["fp16"]["ppl"]
    rescue_list = bonus["k4_rescue_ablations_ctx2048"]
    rescue_map = rescue_list if isinstance(rescue_list, dict) else {r.get("name") or r.get("codec"): r for r in rescue_list}
    l01 = rescue_map.get("k4v4_L01_fp16") or next(v for k, v in rescue_map.items() if "L01" in str(k) or "l01" in str(k))
    l01_dppl = (l01["ppl"] / fp16_ppl - 1.0) * 100.0 if "delta_ppl_pct" not in l01 else float(l01["delta_ppl_pct"])

    codecs = [
        ("k8v4\n(448 MiB\n2.29x)", (ctx_rows["k8v4"]["ppl"] / fp16_ppl - 1.0) * 100.0, EMERALD, "128/128"),
        ("v4_g32\nonly", (ctx_rows["v4_g32_only"]["ppl"] / fp16_ppl - 1.0) * 100.0, BLUE, "128/128"),
        ("k4v4\nL0–1 FP16\n(+10.7% 4b*)", l01_dppl, CYAN, f"{float(l01['top1_agreement_pct']):.1f}% t1"),
        ("k4v4\nv_g32\n(292 MiB)", (ctx_rows["k4v4_v_g32"]["ppl"] / fp16_ppl - 1.0) * 100.0, AMBER, "35/128"),
        ("k4v4\n(268 MiB\n3.82x)", (ctx_rows["k4v4"]["ppl"] / fp16_ppl - 1.0) * 100.0, ROSE, "43/128"),
    ]
    labels = [c[0] for c in codecs]
    vals = [c[1] for c in codecs]
    cols = [c[2] for c in codecs]
    notes = [c[3] for c in codecs]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=cols)
    ax1.axhline(0.0, color=FG_MUTED, lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("ΔPPL vs FP16 Baseline (%)")
    ax1.set_ylim(-2.2, max(vals) * 1.24)
    ax1.set_title(f"Qwen3-1.7B KV-Codec Quality (FP16 PPL={fp16_ppl:.2f}, n=511)", fontsize=10.2, fontweight="bold", pad=10)
    _style_ax(ax1, "y")
    for bar, v, note in zip(bars, vals, notes, strict=True):
        y_pos = v + 0.35 if v >= 0 else v - 0.35
        va = "bottom" if v >= 0 else "top"
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{v:+.2f}%\n({note})", ha="center", va=va, fontsize=7.4, fontweight="bold")
    ax1.annotate(
        "11x ΔPPL rescue\n(L0 raw K kurt.=191)",
        xy=(2, l01_dppl + 2.1),
        xytext=(0.8, 10.6),
        fontsize=7.5,
        fontweight="bold",
        color=CYAN,
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 1.1},
    )

    fig.text(
        0.5,
        -0.025,
        "Source: p1b_kv_transfer_vs_recompute.json, p1b_kv_codec_ppl_2080ti.json & p1b_bonus_2080ti.json | n=511; S*<512 = raw ib_write_bw extrap. (mag-roce-kv k8v4 S*=154); *2/28 L K FP16, scales excl.",
        ha="center",
        fontsize=7.6,
        color=FG_MUTED,
    )
    _save(fig, "rocev2_kv_vs_recompute_crossover.png")


def chart_fa_turing_3way_attribution() -> None:
    rtx = _load_json("p0a_2080ti_3way.json")
    t4 = _load_json("p0a_t4_3way.json")
    if not rtx:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)
    fig.suptitle(
        "P0-A 3-Way Attribution: Upstream ssiu/flash-attention-turing (B) vs Patched Fork (C) vs SDPA",
        fontsize=12.6,
        fontweight="bold",
        y=1.06,
    )

    def _plot_panel(ax: plt.Axes, data: dict[str, Any], title: str) -> None:
        want = [
            ("gqa16x8_b1_B1_Hq16_Hkv8_S512_D64_causal", "D64\nS512 C"),
            ("gqa16x8_b1_B1_Hq16_Hkv8_S512_D64_noncausal", "D64\nS512 NC"),
            ("gqa16x8_b1_B1_Hq16_Hkv8_S512_D96_causal", "D96\nS512 C"),
            ("gqa16x8_b1_B1_Hq16_Hkv8_S4096_D64_causal", "D64\nS4K C"),
            ("gqa16x8_b1_B1_Hq16_Hkv8_S4096_D96_noncausal", "D96\nS4K NC"),
            ("gqa16x8_b1_B1_Hq16_Hkv8_S4096_D128_causal", "D128\nS4K C"),
            ("gqa16x8_b1_B1_Hq16_Hkv8_S4096_D128_noncausal", "D128\nS4K NC"),
        ]
        by_key = {r["key"]: r for r in data["kernel_3way"]["rows"]}
        labels, b_tf, c_tf, ae_tf, cb_spd = [], [], [], [], []
        for k, lbl in want:
            r = by_key.get(k)
            if not r:
                continue
            labels.append(lbl)
            ae_tf.append(r["backends"]["A_sdpa_eff"]["tflops"]["median"])
            b_tf.append(r["backends"]["B_upstream"]["tflops"]["median"])
            c_tf.append(r["backends"]["C_patched"]["tflops"]["median"])
            cb_spd.append(r["speedup_C_vs_B_x"])

        x = np.arange(len(labels))
        w = 0.26
        ax.bar(x - w, ae_tf, w, label="A_eff: PyTorch SDPA (expanded)", color=SLATE)
        ax.bar(x, b_tf, w, label="B: Upstream ssiu (9ef98fc)", color=AMBER)
        b_c = ax.bar(x + w, c_tf, w, label="C: Our fork (4558dc3)", color=CYAN)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.9)
        ax.set_ylabel("Median Throughput (TFLOPS)")
        ymax = max(c_tf + b_tf)
        ax.set_ylim(0, ymax * 1.28)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        _style_ax(ax, "y")
        for bar, spd in zip(b_c, cb_spd, strict=True):
            pct = (spd - 1.0) * 100.0
            col = EMERALD if pct >= 5.0 else FG_MUTED
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.025,
                f"C/B\n{spd:.2f}x",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=col,
            )
        ax.legend(loc="upper left", fontsize=7.6)

    _plot_panel(axes[0], rtx, "RTX 2080 Ti (68 SMs) — LIVE (C/B up to 1.78x @ D64)")
    _plot_panel(axes[1], t4, "Tesla T4 (40 SMs) — LIVE (residual_hot=0)")
    footer = "Source: p0a_2080ti_3way.json & p0a_t4_3way.json (residual_hot=0, 0 ≥80°C) | Labels show our fork (C) speedup strictly over upstream ssiu (B)"

    fig.text(0.5, -0.025, footer, ha="center", fontsize=7.8, color=FG_MUTED)
    _save(fig, "fa_turing_3way_attribution.png")


def main() -> None:
    _apply_theme()
    chart_fa75_vs_sdpa()
    chart_m1_qsa_tc()
    chart_humming_ladder()
    chart_sage_amdahl()
    chart_tok_per_watt_crown()
    chart_rocev2_kv()
    chart_exl3_hgemm_m_crossover()
    chart_rocev2_kv_vs_recompute()
    chart_fa_turing_3way_attribution()


if __name__ == "__main__":
    main()
