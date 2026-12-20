#!/usr/bin/env python3
"""Generate publication-grade 300 DPI dark-slate charts from scrubbed receipts.

Reads JSON receipts from ``benchmarks/receipts/`` and writes 6 PNGs into
``charts/``. Re-run this script after refreshing ``m2_roce_kv_*.json`` or
``humming_fork4_t4.json`` receipts to update figures automatically.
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
            "font.size": 9.5,
            "savefig.facecolor": BG_FIG,
            "savefig.edgecolor": BG_FIG,
        }
    )


def _load_json(name: str) -> dict[str, Any] | None:
    path = RECEIPTS_DIR / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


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
        labels = [
            f"{r['Tq']}x{r['Tkv']}\n{'causal' if r['causal'] else 'full'}"
            for r in rows
        ]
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
    vals = [b["compute_tops"] for b in benchmarks if "compute_tops" in b]
    return max(vals) if vals else 0.0


def _bw_for_m(benchmarks: list[dict[str, Any]], m_val: int) -> float:
    for b in benchmarks:
        if b.get("shape_m") == m_val and "memory_gbps" in b:
            return float(b["memory_gbps"])
    return 0.0


def chart_humming_ladder() -> None:
    t4_on = _load_json("humming_t4_patch.json")
    t4_off = _load_json("humming_t4_nopatch.json")
    rtx_on = _load_json("humming_2080ti_patch.json")
    rtx_off = _load_json("humming_2080ti_nopatch.json")
    rtx_f4 = _load_json("humming_fork4_2080ti.json")
    if not (t4_on and t4_off and rtx_on and rtx_off and rtx_f4):
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), constrained_layout=True)
    fig.suptitle(
        "Humming sm_75 Precision Ladder & Cubin-Patch Decode Bandwidth Impact (N=K=4096)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    # Left: Peak TOPS ladder across precisions (RTX 2080 Ti + T4)
    ax0 = axes[0]
    rungs = [
        ("cuBLAS\nFP16", _peak_tops(rtx_on["cublas_fp16_4096"]), _peak_tops(t4_on["cublas_fp16_4096"])),
        ("W8A16\nm16n8k8", _peak_tops(rtx_on["rungs"]["W8A16_m16n8k8"]["benchmarks"]), _peak_tops(t4_on["rungs"]["W8A16_m16n8k8"]["benchmarks"])),
        ("W4A16\nf32acc", _peak_tops(rtx_on["rungs"]["W4A16_f32acc_m16n8k8"]["benchmarks"]), _peak_tops(t4_on["rungs"]["W4A16_f32acc_m16n8k8"]["benchmarks"])),
        ("W4A16\nf16acc", _peak_tops(rtx_on["rungs"]["W4A16_f16acc_m16n8k8"]["benchmarks"]), _peak_tops(t4_on["rungs"]["W4A16_f16acc_m16n8k8"]["benchmarks"])),
        ("W8A8\nm8n8k16", _peak_tops(rtx_on["rungs"]["W8A8_m8n8k16"]["benchmarks"]), _peak_tops(t4_on["rungs"]["W8A8_m8n8k16"]["benchmarks"])),
        ("W4A8\nm8n8k16", _peak_tops(rtx_on["rungs"]["W4A8_m8n8k16"]["benchmarks"]), _peak_tops(t4_on["rungs"]["W4A8_m8n8k16"]["benchmarks"])),
        ("W4A4 gs128\n(fork fix)", _peak_tops(rtx_f4["rungs"]["W4A4_gs128_m8n8k32"]["benchmarks"]), 0.0),
        ("W4A4 gs0\n(fork fix)", _peak_tops(rtx_f4["rungs"]["W4A4_gs0_m8n8k32"]["benchmarks"]), 0.0),
    ]
    labels = [r[0] for r in rungs]
    rtx_vals = [r[1] for r in rungs]
    t4_vals = [r[2] for r in rungs]
    x = np.arange(len(labels))
    w = 0.39
    b_rtx = ax0.bar(x - w / 2, rtx_vals, w, label="RTX 2080 Ti (68 SMs)", color=CYAN)
    ax0.bar(x + w / 2, t4_vals, w, label="Tesla T4 (40 SMs)", color=VIOLET)
    ax0.set_title("Peak Measured Compute (TOPS)", fontsize=11, fontweight="bold", pad=10)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.6)
    ax0.set_ylabel("Peak Compute (TOPS)")
    ax0.set_ylim(0, max(rtx_vals) * 1.18)
    _style_ax(ax0, "y")
    for bar, v in zip(b_rtx, rtx_vals, strict=True):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.5,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=CYAN,
        )
    ax0.legend(loc="upper left", fontsize=8.3)

    # Right: Patch disabled ("1") vs enabled ("0") decode BW regression
    ax1 = axes[1]
    bw_cases = [
        ("T4 W8A16\nM=1", _bw_for_m(t4_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1), _bw_for_m(t4_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1)),
        ("T4 W8A16\nM=32", _bw_for_m(t4_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32), _bw_for_m(t4_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32)),
        ("T4 W8A8\nM=1", _bw_for_m(t4_on["rungs"]["W8A8_m8n8k16"]["benchmarks"], 1), _bw_for_m(t4_off["rungs"]["W8A8_m8n8k16"]["benchmarks"], 1)),
        ("2080 Ti\nW8A16 M=1", _bw_for_m(rtx_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1), _bw_for_m(rtx_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 1)),
        ("2080 Ti\nW8A16 M=32", _bw_for_m(rtx_on["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32), _bw_for_m(rtx_off["rungs"]["W8A16_m16n8k8"]["benchmarks"], 32)),
        ("2080 Ti\nMoE M=1", _bw_for_m(rtx_on["rungs"]["MoE_W4A16_64E_top8"]["benchmarks"], 1), _bw_for_m(rtx_off["rungs"]["MoE_W4A16_64E_top8"]["benchmarks"], 1)),
    ]
    c_labels = [c[0] for c in bw_cases]
    on_vals = [c[1] for c in bw_cases]
    off_vals = [c[2] for c in bw_cases]
    x2 = np.arange(len(c_labels))
    ax1.bar(x2 - w / 2, on_vals, w, label='Cubin Patch ON (disabled="0")', color=EMERALD)
    b_off = ax1.bar(x2 + w / 2, off_vals, w, label='Cubin Patch OFF (disabled="1")', color=ROSE)
    ax1.set_title("Decode Bandwidth: Patch ON vs OFF (GB/s)", fontsize=11, fontweight="bold", pad=10)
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
        "Source: humming_{t4,2080ti}_{patch,nopatch}.json & humming_fork4_2080ti.json | W4A4 T4 re-run pending; MXFP4 NONFINITE on sm_75",
        ha="center",
        fontsize=8,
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

    # Left: Stacked attention step time per N^2 (ps) on Tesla T4 (D=128)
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

    # Right: E2E ceiling bars across workloads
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
    edge = _load_json("m3_arc_vulkan_swarm.json")
    fa_t4 = _load_json("fa_turing_fork_t4.json")
    fa_rtx = _load_json("fa_turing_fork_2080ti.json")
    qsa_t4 = _load_json("m1_qsa_t4.json")
    qsa_rtx = _load_json("m1_qsa_2080ti.json")
    if not (edge and fa_t4 and fa_rtx and qsa_t4 and qsa_rtx):
        return

    s = edge["single_node_edge-node-1"][0]
    idle_w = edge["idle_power"]["hosts_w"]["edge-node-1"]
    avg_w = s["avg_watts"]
    peak_w = s["peak_watts"]
    tg_tok_s = s["tg_tok_s"]
    tg_per_w = s["tg_per_watt"]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), constrained_layout=True)
    fig.suptitle(
        "Heterogeneous Silicon Economics: Edge Wall Power & Turing Kernel TFLOPS/W",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    # Left: Measured Arrow Lake Edge Node 1 power envelope + reference TDPs
    ax0 = axes[0]
    p_labels = [
        "Edge Node 1\nIdle (meas.)",
        "Edge Node 1\nAvg Load (meas.)",
        "Edge Node 1\nPeak (meas.)",
        "Tesla T4\nRated TDP",
        "RTX 2080 Ti\nRated TDP",
    ]
    p_vals = [idle_w, avg_w, peak_w, 70.0, 250.0]
    p_cols = [EMERALD, EMERALD, AMBER, CYAN, VIOLET]
    bars0 = ax0.bar(np.arange(len(p_labels)), p_vals, 0.56, color=p_cols)
    ax0.set_xticks(np.arange(len(p_labels)))
    ax0.set_xticklabels(p_labels, fontsize=8.0)
    ax0.set_ylabel("Power Draw / TDP (Watts)")
    ax0.set_ylim(0, 285)
    ax0.set_title(
        f"Edge Node 1: {tg_tok_s:.2f} tok/s @ {avg_w:.2f} W = {tg_per_w:.3f} tok/s/W",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    _style_ax(ax0, "y")
    for bar, v in zip(bars0, p_vals, strict=True):
        lbl = f"{v:.2f} W" if v < 50 else f"{v:.0f} W"
        ax0.text(bar.get_x() + bar.get_width() / 2, v + 5, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Right: Turing kernel efficiency (measured TFLOPS / rated TDP-Watt)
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
    b1 = ax1.bar(x - w / 2, t4_eff, w, label="Tesla T4 (70 W TDP)", color=CYAN)
    b2 = ax1.bar(x + w / 2, rtx_eff, w, label="RTX 2080 Ti (250 W TDP)", color=VIOLET)
    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels, fontsize=8.8)
    ax1.set_ylabel("Kernel Efficiency (TFLOPS / Rated TDP-Watt)")
    ax1.set_ylim(0, max(t4_eff) * 1.24)
    ax1.set_title("Turing Kernel TFLOPS per Rated TDP-Watt", fontsize=10.5, fontweight="bold", pad=10)
    _style_ax(ax1, "y")
    for bar, v in zip(b1, t4_eff, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CYAN)
    for bar, v in zip(b2, rtx_eff, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=VIOLET)
    ax1.legend(loc="upper left", fontsize=8.4)

    fig.text(
        0.5,
        -0.025,
        "Source: m3_arc_vulkan_swarm.json (Gemma-4-26B-A4B-Q3_K_L, single-node wall power), fa_turing_fork_*.json & m1_qsa_*.json (measured TFLOPS / rated TDP)",
        ha="center",
        fontsize=8,
        color=FG_MUTED,
    )
    _save(fig, "tok_per_watt_crown.png")


def chart_rocev2_kv() -> None:
    m2_files = sorted(RECEIPTS_DIR.glob("m2_roce_kv_*.json"))
    reports = []
    for path in m2_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "summary" in data and "encoding" in data:
            reports.append(data)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    fig.suptitle(
        "25GbE RoCEv2 Host-Staged KV-Slab Transport (M2: MAGKV01 Wire Format)",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )

    # Left: Verified synthetic payload sizes for qwen4-32b seq_len=4096
    ax0 = axes[0]
    encs = ["fp16\n(DenseFp16)", "k8v4\n(AffineK8V4)", "k4v4\n(RotatedK4V4)"]
    sizes_mib = [1024.0, 448.0, 268.0]
    cols = [SLATE, CYAN, EMERALD]
    bars = ax0.bar(np.arange(len(encs)), sizes_mib, 0.54, color=cols)
    ax0.set_xticks(np.arange(len(encs)))
    ax0.set_xticklabels(encs, fontsize=9)
    ax0.set_ylabel("Wire Snapshot Payload (MiB)")
    ax0.set_ylim(0, 1220)
    ax0.set_title("qwen4-32b (seq_len=4096) Payload Size", fontsize=11, fontweight="bold", pad=10)
    _style_ax(ax0, "y")
    for bar, sz in zip(bars, sizes_mib, strict=True):
        ratio = 1024.0 / sz
        lbl = f"{sz:.0f} MiB" if ratio == 1.0 else f"{sz:.0f} MiB\n({ratio:.2f}x smaller)"
        ax0.text(bar.get_x() + bar.get_width() / 2, sz + 22, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    # Right: Measured RDMA/TCP latency if m2_roce_kv_*.json present, else honest pending banner
    ax1 = axes[1]
    if reports:
        order = {"fp16": 0, "k8v4": 1, "k4v4": 2}
        reports.sort(key=lambda r: (order.get(r["encoding"], 99), str(r.get("transport", ""))))
        labels = [f"{r['encoding']}\n({r.get('transport', 'unknown')})" for r in reports]
        ms_vals = [float(r["summary"]["median_wall_ms"]) for r in reports]
        gbps_vals = [float(r["summary"]["median_throughput_gbps"]) for r in reports]
        t_cols = [CYAN if "rdma" in str(r.get("transport", "")).lower() else AMBER for r in reports]
        bars1 = ax1.bar(np.arange(len(labels)), ms_vals, 0.54, color=t_cols)
        ax1.set_xticks(np.arange(len(labels)))
        ax1.set_xticklabels(labels, fontsize=8.4)
        ax1.set_ylabel("Median Transfer Wall Time (ms)")
        ax1.set_ylim(0, max(ms_vals) * 1.28)
        ax1.set_title("Measured Dual-Host Transfer Latency", fontsize=11, fontweight="bold", pad=10)
        _style_ax(ax1, "y")
        for bar, ms, gbps in zip(bars1, ms_vals, gbps_vals, strict=True):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                ms + max(ms_vals) * 0.03,
                f"{ms:.1f} ms\n({gbps:.2f} Gbps)",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    else:
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title("Live 25GbE RDMA vs TCP Latency (PENDING_M2_UPDATE)", fontsize=10.5, fontweight="bold", pad=10)
        ax1.text(
            0.5,
            0.54,
            "PENDING LIVE RECEIPT\n\n"
            "Initial RDMA attempt failed loudly as designed:\n"
            "MR 16,777,216 B > RLIMIT_MEMLOCK 8,388,608 B\n"
            "(zero silent TCP fallback confirmed).\n\n"
            "Drop m2_roce_kv_*.json into benchmarks/receipts/\n"
            "and re-run generate_charts.py to populate.",
            ha="center",
            va="center",
            fontsize=9.2,
            color=AMBER,
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#0f172a", "edgecolor": AMBER, "linewidth": 1.2},
            transform=ax1.transAxes,
        )

    fig.text(
        0.5,
        -0.025,
        "Source: transport/mag_roce_kv/ (MAGKV01 wire codec, SHA-256 verified) | Auto-updates when m2_roce_kv_*.json receipts land",
        ha="center",
        fontsize=8,
        color=FG_MUTED,
    )
    _save(fig, "rocev2_kv_transfer_latency.png")


def main() -> None:
    _apply_theme()
    chart_fa75_vs_sdpa()
    chart_m1_qsa_tc()
    chart_humming_ladder()
    chart_sage_amdahl()
    chart_tok_per_watt_crown()
    chart_rocev2_kv()


if __name__ == "__main__":
    main()
