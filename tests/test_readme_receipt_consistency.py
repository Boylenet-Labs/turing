"""Automated README-vs-receipt consistency & evidence-hygiene pytest suite.

Every headline metric asserted here is parsed directly from ``README.md`` and
checked against the corresponding raw JSON receipt in ``benchmarks/receipts/``
so README drift (e.g. changing ``582.5 -> 682.5`` or ``49.705 -> 48.705``)
immediately fails CI.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(os.environ.get("BOYLENET_TURING_REPO", str(Path(__file__).resolve().parents[1])))
RECEIPTS_DIR = REPO_ROOT / "benchmarks" / "receipts"

PROHIBITED_HYPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bworld[- ]record\b", re.IGNORECASE),
    re.compile(r"\bunbeatable\b", re.IGNORECASE),
    re.compile(r"\bstate[- ]of[- ]the[- ]art\b", re.IGNORECASE),
    re.compile(r"\bsota\b", re.IGNORECASE),
    re.compile(r"\brevolutionary\b", re.IGNORECASE),
    re.compile(r"\bgroundbreaking\b", re.IGNORECASE),
    re.compile(r"\bunprecedented\b", re.IGNORECASE),
    re.compile(r"\bflawless\b", re.IGNORECASE),
    re.compile(r"\bmiraculous\b", re.IGNORECASE),
    re.compile(r"\bblazingly\b", re.IGNORECASE),
    re.compile(r"\bunmatched\b", re.IGNORECASE),
    re.compile(r"\bbest[- ]in[- ]class\b", re.IGNORECASE),
)


def _assert_finite(value: Any, label: str) -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float {value!r} at {label}"
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_finite(v, f"{label}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _assert_finite(item, f"{label}[{i}]")


def _load_strict_json(path: Path) -> dict[str, Any]:
    def _reject_const(token: str) -> None:
        raise ValueError(f"Disallowed JSON constant {token!r} in {path.name}")

    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert isinstance(data, dict) and data, f"Expected non-empty JSON object in {path.name}"
    _assert_finite(data, path.name)
    return data


def _public_markdown_files() -> list[Path]:
    files: list[Path] = []
    for name in ("README.md", "ARCHITECTURE.md"):
        p = REPO_ROOT / name
        if p.is_file():
            files.append(p)
    for sub in ("writeups", "patches"):
        d = REPO_ROOT / sub
        if d.is_dir():
            files.extend(sorted(d.glob("*.md")))
    assert len(files) >= 5, f"Positive control failed: only found {len(files)} markdown files in {REPO_ROOT}"
    return files


def _extract_float(pattern: str, text: str, label: str) -> float:
    m = re.search(pattern, text)
    assert m is not None, f"Could not parse {label!r} from README.md using pattern {pattern!r}"
    return float(m.group(1).replace(",", ""))


def _extract_pair(pattern: str, text: str, label: str) -> tuple[float, float]:
    m = re.search(pattern, text)
    assert m is not None, f"Could not parse {label!r} from README.md using pattern {pattern!r}"
    return float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))


def test_zero_prohibited_hype_terms_in_public_docs() -> None:
    violations: list[str] = []
    scanned = 0
    for md in _public_markdown_files():
        text = md.read_text(encoding="utf-8")
        scanned += len(text)
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PROHIBITED_HYPE_PATTERNS:
                m = pat.search(line)
                if m:
                    violations.append(f"{md.relative_to(REPO_ROOT)}:{lineno}: matched {m.group(0)!r}")
    assert scanned > 10_000, f"Positive control failed: scanned only {scanned} chars"
    assert violations == [], "Prohibited hype terms found:\n" + "\n".join(violations)


def test_mib_to_gib_binary_conversions_in_docs() -> None:
    """Verify binary GiB == MiB / 1024 (±0.01 GiB) wherever paired or cross-checked."""
    errors: list[str] = []
    checked_pairs = 0

    pair_re = re.compile(
        r"(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*MiB\s*(?:=|\(|/|≈)\s*(?:[-+~`*\s]*)(\d+(?:\.\d+)?)\s*GiB",
        re.IGNORECASE,
    )
    rev_pair_re = re.compile(
        r"(?<!\d)(\d+(?:\.\d+)?)\s*GiB[)`*\s]*(?:=|\(|≈)\s*(?:[-+~`*\s]*)(\d[\d,]*(?:\.\d+)?)\s*MiB",
        re.IGNORECASE,
    )

    for md in _public_markdown_files():
        rel = md.relative_to(REPO_ROOT)
        for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            for m in pair_re.finditer(line):
                mib = float(m.group(1).replace(",", ""))
                gib = float(m.group(2))
                expected = mib / 1024.0
                checked_pairs += 1
                if abs(gib - expected) > 0.01:
                    errors.append(
                        f"{rel}:{lineno}: {mib:.1f} MiB claimed as {gib:.2f} GiB "
                        f"(expected {expected:.3f} GiB binary, diff={gib - expected:+.3f})"
                    )
            for m in rev_pair_re.finditer(line):
                gib = float(m.group(1))
                mib = float(m.group(2).replace(",", ""))
                expected = mib / 1024.0
                checked_pairs += 1
                if abs(gib - expected) > 0.01:
                    errors.append(
                        f"{rel}:{lineno}: {gib:.2f} GiB paired with {mib:.1f} MiB "
                        f"(expected {expected:.3f} GiB binary, diff={gib - expected:+.3f})"
                    )

    rtx_e2e = _load_strict_json(RECEIPTS_DIR / "e2e_turing_llm_2080ti.json")
    s4096 = next(r for r in rtx_e2e["qwen3_1_7b_e2e"]["prefill"] if r["seq_len"] == 4096)
    s8192 = next(r for r in rtx_e2e["qwen3_1_7b_e2e"]["prefill"] if r["seq_len"] == 8192)
    known_checks = [
        ("S=4096 VRAM saved", float(s4096["vram_saved_mib"]), re.compile(r"-\s*([\d.]+)\s*GiB")),
        ("S=8192 FA-Turing VRAM", float(s8192["fa_turing_vram_mib"]), re.compile(r"S=8192[^|\n]*?(\d+\.\d+)\s*GiB")),
    ]
    for label, mib, rx in known_checks:
        expected_gib = mib / 1024.0
        for md in _public_markdown_files():
            rel = md.relative_to(REPO_ROOT)
            for lineno, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
                if label == "S=4096 VRAM saved" and "S=4096" not in line and "2,400" not in line and "2400" not in line:
                    continue
                for m in rx.finditer(line):
                    claimed = float(m.group(1))
                    checked_pairs += 1
                    if abs(claimed - expected_gib) > 0.01:
                        errors.append(
                            f"{rel}:{lineno}: [{label}] claimed {claimed:.2f} GiB for "
                            f"{mib:.1f} MiB (expected {expected_gib:.2f} GiB, diff={claimed - expected_gib:+.3f})"
                        )

    assert checked_pairs >= 2, f"Positive control failed: checked only {checked_pairs} MiB/GiB occurrences"
    assert errors == [], "Binary MiB->GiB conversion errors:\n" + "\n".join(errors)


def test_readme_referenced_receipts_exist_and_are_finite_json() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    refs = sorted(set(re.findall(r"benchmarks/receipts/([A-Za-z0-9_.-]+\.(?:json|txt))", readme)))
    assert len(refs) >= 15, f"Positive control failed: found only {len(refs)} receipt refs in README.md"

    missing: list[str] = []
    for name in refs:
        path = RECEIPTS_DIR / name
        if not path.is_file():
            missing.append(name)
            continue
        if path.suffix == ".json":
            _load_strict_json(path)
        else:
            assert path.stat().st_size > 100, f"Text receipt too small: {name}"
    assert missing == [], f"README references missing receipts: {missing}"


def test_skipped_labels_preserved_verbatim() -> None:
    rtx = _load_strict_json(RECEIPTS_DIR / "e2e_turing_llm_2080ti.json")
    t4 = _load_strict_json(RECEIPTS_DIR / "e2e_turing_llm_t4.json")

    rtx_8192 = next(r for r in rtx["qwen3_1_7b_e2e"]["prefill"] if r["seq_len"] == 8192)
    t4_8192 = next(r for r in t4["qwen3_1_7b_e2e"]["prefill"] if r["seq_len"] == 8192)

    assert rtx_8192["sdpa_status"] == "SKIPPED_VRAM_SPILL", "SKIPPED_VRAM_SPILL must be preserved verbatim"
    assert rtx_8192["sdpa_ms"] is None and rtx_8192["speedup_x"] is None

    assert t4_8192["sdpa_status"] == "SKIPPED_THERMAL", "SKIPPED_THERMAL must be preserved verbatim"
    assert t4_8192["sdpa_ms"] is None and t4_8192["speedup_x"] is None


def test_headline_ratios_recalculate_from_raw_receipts() -> None:
    """Parse README.md headlines and verify every claim against raw JSON receipts."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    errors: list[str] = []

    def _chk(label: str, claimed: float, expected: float, tol: float = 0.05) -> None:
        if abs(claimed - expected) > tol:
            errors.append(f"{label}: README={claimed} vs receipt={expected:.4f} (tol={tol})")

    # 1. E2E Qwen3-1.7B & 28L Sparse QSA internal receipt math
    for gpu_tag in ("2080ti", "t4"):
        d = _load_strict_json(RECEIPTS_DIR / f"e2e_turing_llm_{gpu_tag}.json")
        for row in d["qwen3_1_7b_e2e"]["prefill"]:
            if row["sdpa_ms"] is not None:
                calc = row["sdpa_ms"] / row["fa_turing_ms"]
                _chk(f"e2e_{gpu_tag} S={row['seq_len']}", row["speedup_x"], calc, tol=0.01)
        for row in d["sparse_qsa_28layer_e2e"]["rows"]:
            calc_e2e = row["triton_total_28L_ms"] / row["qsa_tc_total_28L_ms"]
            _chk(f"qsa28_{gpu_tag} S={row['seq_len']}", row["e2e_whole_model_speedup_x"], calc_e2e, tol=0.02)

    # 2. P0-A T4 thermal-pure 3-way & guard count & 2080 Ti per-D C/B medians & T4 decode bonus
    p0a_t4 = _load_strict_json(RECEIPTS_DIR / "p0a_t4_3way.json")
    assert p0a_t4["thermal_purity_audit"]["residual_ge80c_or_throttled_after_rerun_count"] == 0
    t4_s4096 = next(r for r in p0a_t4["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 4096)
    t4_s8192 = next(r for r in p0a_t4["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 8192)
    _chk("README T4 S=4096 C/A", _extract_float(r"C/A=([\d.]+)x", readme, "T4 S=4096 C/A"), t4_s4096["speedup_C_vs_A_x"], tol=0.01)
    _chk("README T4 S=8192 C/A", _extract_float(r"A=[\d,.]+ ms -> C=[\d,.]+ ms` \(\*\*`C/A=([\d.]+)x`\*\*", readme, "T4 S=8192 C/A"), t4_s8192["speedup_C_vs_A_x"], tol=0.01)

    cg = _load_strict_json(RECEIPTS_DIR / "p0a_cudagraph_and_guards.json")
    guard_keys = [k for k in cg["hosts"]["rtx_2080_ti"]["B_upstream"]["guards_and_edge_cases"] if k != "accuracy_gqa_16_8_s512"]
    b_pass = sum(1 for k in guard_keys if cg["hosts"]["rtx_2080_ti"]["B_upstream"]["guards_and_edge_cases"][k]["guard_pass"])
    c_pass = sum(1 for k in guard_keys if cg["hosts"]["rtx_2080_ti"]["C_patched"]["guards_and_edge_cases"][k]["guard_pass"])
    m_guard = re.search(r"(\d+)/(\d+)\s*->\s*(\d+)/(\d+)`\s*guards", readme)
    assert m_guard is not None, "Could not parse guard count from README.md"
    assert (int(m_guard.group(1)), int(m_guard.group(2)), int(m_guard.group(3)), int(m_guard.group(4))) == (
        b_pass,
        len(guard_keys),
        c_pass,
        len(guard_keys),
    ), f"README guard count {m_guard.groups()} != receipt {b_pass}/{len(guard_keys)} -> {c_pass}/{len(guard_keys)}"

    p0a_rtx = _load_strict_json(RECEIPTS_DIR / "p0a_2080ti_3way.json")
    for dim in (64, 96, 128):
        med = statistics.median(r["speedup_C_vs_B_x"] for r in p0a_rtx["kernel_3way"]["rows"] if r["D"] == dim)
        claimed = _extract_float(rf"RTX 2080 Ti `C/B`:[^\n]*?`D={dim}`[^\n]*?med `([\d.]+)x`", readme, f"2080 Ti D={dim} med")
        _chk(f"README 2080 Ti D={dim} C/B med", claimed, med, tol=0.0005)

    gains = [
        (r["backends"]["A_sdpa_eff"]["decode_tok_s"]["median"] / r["backends"]["A_sdpa"]["decode_tok_s"]["median"] - 1.0) * 100.0
        for r in p0a_t4["e2e_qwen3_1_7b_3way"]["decode"]
    ]
    g_lo, g_hi = _extract_pair(r"lifts T4 decode \*\*`\+([\d.]+)%–([\d.]+)%`\*\*", readme, "T4 decode gain range")
    _chk("README T4 decode gain min", g_lo, min(gains), tol=0.1)
    _chk("README T4 decode gain max", g_hi, max(gains), tol=0.1)

    # 3. P1-A dual-GPU 4-engine serving headlines parsed directly from README.md
    ft_2080_r, ft_t4_r = _extract_pair(
        r"fix/sm75-extend-tile-smem`[^\n]*?serves cleanly at \*\*`([\d.]+)` out tok/s\*\* \(2080 Ti, `[\d.]+ GiB`\) / \*\*`([\d.]+)`\*\*",
        readme,
        "FreeToken c=8 out tok/s",
    )
    vl_2080_r, vl_t4_r = _extract_pair(
        r"fp16_auto` \*\*`([\d.]+)`\*\* \(2080 Ti, `[\d.]+ GiB`\) / \*\*`([\d.]+)`\*\*",
        readme,
        "vLLM c=8 out tok/s",
    )
    ex_2080_r, ex_t4_r = _extract_pair(
        r"fork2 f16acc=1`\s*`([\d.]+)`/`([\d.]+)` out tok/s",
        readme,
        "ExLlamaV3 f16acc=1 c=8 out tok/s",
    )
    fa_t4_vram_r = _extract_float(
        r"94\.9 -> 163\.0` out tok/s, \*\*`([\d.]+) GiB`",
        readme,
        "FA-Turing T4 CUDAGraph c=8 VRAM GiB",
    )
    for tag, ft_r, vl_r, ex_r in (("2080ti", ft_2080_r, vl_2080_r, ex_2080_r), ("t4", ft_t4_r, vl_t4_r, ex_t4_r)):
        ft = _load_strict_json(RECEIPTS_DIR / f"p1a_freetoken_serve_{tag}.json")
        _chk(f"README FreeToken {tag} c=8", ft_r, ft["variants"]["fix_sm75_extend_tile_smem"]["concurrency_runs"]["8"]["summary"]["output_throughput"], tol=0.1)
        vl = _load_strict_json(RECEIPTS_DIR / f"p1a_vllm_serve_{tag}.json")
        _chk(f"README vLLM {tag} c=8", vl_r, vl["variants"]["fp16_auto"]["concurrency_runs"]["8"]["output_throughput_tok_s"], tol=0.1)
        ex = _load_strict_json(RECEIPTS_DIR / f"p1a_exllamav3_serve_{tag}.json")
        _chk(f"README ExLlamaV3 {tag} c=8", ex_r, ex["variants"]["fork2_9dfc7714_f16acc1"]["generator_serving"]["8"]["output_throughput_tok_s"], tol=0.1)
        fa = _load_strict_json(RECEIPTS_DIR / f"p1a_fa_turing_serve_{tag}.json")
        b_tracks = [cv["tracks_input_mutation"] for cv in fa["true_fa_prefill_cudagraph_fa28"]["B_upstream"]["cases"].values()]
        c_tracks = [cv["tracks_input_mutation"] for cv in fa["true_fa_prefill_cudagraph_fa28"]["C_patched"]["cases"].values()]
        assert b_tracks == [False] * 4 and c_tracks == [True] * 4
        if tag == "t4":
            _chk("README FA-Turing T4 CG c=8 VRAM", fa_t4_vram_r, fa["backends"]["C_patched"]["cudagraph_serving"]["8"]["telemetry"]["peak_vram_gib"], tol=0.01)

    # 4. P1-B RDMA sync-window peak/median, server-wire ratios, ws3e same-round sum & crossover S*
    sw = _load_strict_json(RECEIPTS_DIR / "p1b_rdma_sync_window.json")["ib_write_bw_sustained"]["clean_pair1_pair2"]["summary"]
    _chk("README RoCEv2 sync peak", _extract_float(r"\*\*`([\d.]+) Gbps` peak", readme, "RoCEv2 peak"), sw["cw_agg_rx_hw_gbps_max"], tol=0.005)
    _chk("README RoCEv2 sync median", _extract_float(r"`([\d.]+) Gbps` median", readme, "RoCEv2 median"), sw["cw_agg_rx_hw_gbps_median"], tol=0.005)

    eq = _load_strict_json(RECEIPTS_DIR / "p1b_tcp_vs_rdma_equiv.json")["equivalent_matrix_slots8"]
    for enc in ("fp16", "k8v4", "k4v4"):
        ratio = eq[enc]["tcp"]["server_summary"]["median_wall_ms"] / eq[enc]["rdma"]["client_summary"]["median_wall_ms"]
        claimed = _extract_float(rf"`{enc}` \*\*`([\d.]+)x`\*\*", readme, f"RDMA/TCP wire {enc}")
        _chk(f"README RDMA/TCP wire {enc}", claimed, ratio, tol=0.01)

    ws3e = _load_strict_json(RECEIPTS_DIR / "ws3e_dual_pair_roce_uncontended.json")
    r3 = next(r for r in ws3e["dual_pair_roce"]["rounds"] if r["round"] == 3)
    p1_tx, p2_tx, agg_tx = r3["pair1"]["sender_wire_gbps"], r3["pair2"]["sender_wire_gbps"], r3["aggregate_sender_wire_gbps"]
    assert abs((p1_tx + p2_tx) - agg_tx) < 0.002
    m_ws3e = re.search(r"(\d+\.\d+)\s*\+\s*(\d+\.\d+)\s*=\s*(\d+\.\d+)\s*Gbps", readme)
    assert m_ws3e is not None, "Could not parse ws3e dual-pair sum equation from README.md"
    a, b, s = float(m_ws3e.group(1)), float(m_ws3e.group(2)), float(m_ws3e.group(3))
    _chk("README ws3e p1_tx", a, p1_tx, tol=0.002)
    _chk("README ws3e p2_tx", b, p2_tx, tol=0.002)
    _chk("README ws3e sum", a + b, s, tol=0.002)

    kv = _load_strict_json(RECEIPTS_DIR / "p1b_kv_transfer_vs_recompute.json")["crossovers_same_scale_qwen3_1_7b"]["rtx_2080ti_fa_turing"]["roce_mag_kv_slots8"]
    m_sstar = re.search(r"roce_mag_kv_slots8`\)\*\* = \*\*`([\d,.]+) / ([\d,.]+) / ([\d,.]+)` tok\*\*", readme)
    assert m_sstar is not None, "Could not parse mag-roce-kv S* triple from README.md"
    for idx, enc in enumerate(("fp16", "k8v4", "k4v4"), 1):
        _chk(f"README mag-roce-kv S* {enc}", float(m_sstar.group(idx).replace(",", "")), kv[enc]["wire_plus_oob"]["s_star_tokens"], tol=0.2)

    # 5. Arrow Lake 3-node scaling & matched whole-run net-of-idle energy
    m3 = _load_strict_json(RECEIPTS_DIR / "m3_arc_vulkan_swarm_clean.json")
    s1_tg, sw_m3 = m3["single_node_baseline"]["tg_tok_s"], m3["swarm_3node_concurrent"]
    _chk("README ARL 3-node sum", _extract_float(r"\*\*`([\d.]+) tok/s` summed\*\*", readme, "ARL 3-node sum"), sw_m3["sum_node_tg_tok_s"], tol=0.05)
    assert abs((sw_m3["sum_node_tg_tok_s"] / s1_tg) - sw_m3["scaling_vs_1node_x"]) < 0.01
    assert abs((sw_m3["total_completion_tokens"] / sw_m3["wall_s"]) - sw_m3["aggregate_wall_tg_tok_s"]) < 0.02

    diag = _load_strict_json(RECEIPTS_DIR / "p1b_arl_cpu_diag_followup.json")
    sb = _load_strict_json(RECEIPTS_DIR / "p1b_arl_sustained_batching.json")
    idle_pkg, idle_psys = diag["cold_idle"]["pkg_w"], diag["cold_idle"]["psys_w"]
    cpu_s = diag["cpu_gemma4_sustained"]
    cpu_net_pkg = (cpu_s["avg_pkg_w_all"] - idle_pkg) / cpu_s["result"]["tg_tok_s"]
    cpu_net_psys = (cpu_s["avg_psys_w_all"] - idle_psys) / cpu_s["result"]["tg_tok_s"]
    vk_s = sb["sustained_640tok"]
    vk_net_pkg = (vk_s["power"]["avg_pkg_w"] - idle_pkg) / vk_s["tg_tok_s"]
    vk_net_psys = (vk_s["power"]["avg_psys_w"] - idle_psys) / vk_s["tg_tok_s"]
    r_idle_pkg, r_idle_psys = _extract_pair(r"cold_idle = ([\d.]+) W pkg / ([\d.]+) W psys", readme, "ARL cold_idle")
    _chk("README ARL cold_idle pkg", r_idle_pkg, idle_pkg, tol=0.01)
    _chk("README ARL cold_idle psys", r_idle_psys, idle_psys, tol=0.01)
    r_cn_pkg, r_cn_psys = _extract_pair(r"\*\*`([\d.]+) / ([\d.]+)` net J/tok \(`pkg/psys`\)\*\*", readme, "CPU net J/tok")
    _chk("README CPU net pkg", r_cn_pkg, cpu_net_pkg, tol=0.02)
    _chk("README CPU net psys", r_cn_psys, cpu_net_psys, tol=0.02)
    r_vn_pkg, r_vn_psys = _extract_pair(r"Vulkan[^\n]*?\*\*`([\d.]+) / ([\d.]+)` net J/tok\*\*", readme, "Vulkan net J/tok")
    _chk("README Vulkan net pkg", r_vn_pkg, vk_net_pkg, tol=0.02)
    _chk("README Vulkan net psys", r_vn_psys, vk_net_psys, tol=0.02)

    # 6. Humming T4 W4A4 peak & P0-C win counts / T4 cliff TF
    hf4_t4 = _load_strict_json(RECEIPTS_DIR / "humming_fork4_t4_full.json")
    t4_w4a4_bms = hf4_t4["rungs"]["W4A4_m8n8k32"]["benchmarks"]
    _chk("README Humming T4 W4A4 peak", _extract_float(r"W4A4: ([\d.]+) TOPS` peak", readme, "Humming T4 peak"), max(b["compute_tops"] for b in t4_w4a4_bms), tol=0.01)
    _chk("README Humming T4 W4A4 M=2048", _extract_float(r"M=512`\) / `([\d.]+) TOPS`", readme, "Humming T4 M=2048"), next(b["compute_tops"] for b in t4_w4a4_bms if b["shape_m"] == 2048), tol=0.01)

    p0c_rtx = _load_strict_json(RECEIPTS_DIR / "p0c_2080ti_crossover.json")["results"]
    rtx_w64 = sum(1 for r in p0c_rtx if r["impls"]["exl3_cfg64"]["tflops_median"] > max(r["impls"]["cublas_fp32acc"]["tflops_median"], r["impls"]["cublas_fp16acc"]["tflops_median"], r["impls"]["ext_hgemm"]["tflops_median"]))
    rtx_w128 = sum(1 for r in p0c_rtx if r["impls"]["exl3_cfg128"]["tflops_median"] > max(r["impls"]["cublas_fp32acc"]["tflops_median"], r["impls"]["cublas_fp16acc"]["tflops_median"], r["impls"]["ext_hgemm"]["tflops_median"]))
    _chk("README P0-C RTX cfg64 wins", _extract_float(r"\*\*`(\d+)/72` wins on RTX 2080 Ti\*\*", readme, "P0-C RTX wins"), rtx_w64, tol=0)
    _chk("README P0-C RTX cfg128 wins", _extract_float(r"Config<128,true>` rejected \*\*`(\d+)/72` wins\*\*", readme, "P0-C cfg128 wins"), rtx_w128, tol=0)

    p0c_t4 = _load_strict_json(RECEIPTS_DIR / "p0c_t4_crossover.json")["results"]
    t4_wins = sum(1 for r in p0c_t4 if r["impls"]["exl3_cfg64"]["tflops_median"] > max(r["impls"]["cublas_fp32acc"]["tflops_median"], r["impls"]["cublas_fp16acc"]["tflops_median"], r["impls"]["ext_hgemm"]["tflops_median"]))
    _chk("README P0-C T4 losses", _extract_float(r"\*\*`(\d+)/72` losing in checked-in JSON\*\*", readme, "P0-C T4 losses"), len(p0c_t4) - t4_wins, tol=0)
    cliff = next(r for r in p0c_t4 if (r["m"], r["n"], r["k"]) == (4096, 11008, 4096))
    _chk("README P0-C T4 cliff TF", _extract_float(r"drops to \*\*`([\d.]+) TF`\*\*", readme, "P0-C T4 cliff"), cliff["impls"]["cublas_fp32acc"]["tflops_median"], tol=0.01)

    assert errors == [], "Receipt recalculation / README arithmetic errors:\n" + "\n".join(errors)


def test_pr2_pending_markers_removed_check() -> None:
    """Assert zero PENDING_ markers or stale PR #1 pending tokens remain anywhere."""
    hits: list[str] = []
    stale_tokens = ("live run pending", "*Pending T4 re-run*", "W4A4 T4 re-run pending")
    pending_re = re.compile(r"\bPENDING_[A-Z0-9_]+\b")
    targets = _public_markdown_files()
    gen_charts = REPO_ROOT / "benchmarks" / "generate_charts.py"
    if gen_charts.is_file():
        targets.append(gen_charts)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for tok in stale_tokens:
                if tok in line:
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: stale marker {tok!r}")
            m = pending_re.search(line)
            if m:
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: remaining marker {m.group(0)!r}")
    assert hits == [], "Stale/remaining pending markers found:\n" + "\n".join(hits)
