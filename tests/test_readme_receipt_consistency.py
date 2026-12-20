"""Automated README-vs-receipt consistency & evidence-hygiene pytest suite."""

from __future__ import annotations

import json
import math
import os
import re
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
    errors: list[str] = []

    # 1. E2E Qwen3-1.7B & 28L Sparse QSA ratios
    for gpu_tag in ("2080ti", "t4"):
        d = _load_strict_json(RECEIPTS_DIR / f"e2e_turing_llm_{gpu_tag}.json")
        for row in d["qwen3_1_7b_e2e"]["prefill"]:
            if row["sdpa_ms"] is not None:
                calc = row["sdpa_ms"] / row["fa_turing_ms"]
                if abs(calc - row["speedup_x"]) > 0.01:
                    errors.append(f"e2e_{gpu_tag} S={row['seq_len']}: speedup {row['speedup_x']} != {calc:.3f}")
        for row in d["sparse_qsa_28layer_e2e"]["rows"]:
            calc_e2e = row["triton_total_28L_ms"] / row["qsa_tc_total_28L_ms"]
            if abs(calc_e2e - row["e2e_whole_model_speedup_x"]) > 0.02:
                errors.append(f"qsa28_{gpu_tag} S={row['seq_len']}: e2e {row['e2e_whole_model_speedup_x']} != {calc_e2e:.3f}")

    # 2. M2 RoCEv2 archived client latency ratios match raw receipt medians
    tcp_ms = _load_strict_json(RECEIPTS_DIR / "m2_roce_kv_tcp_fp16.json")["summary"]["median_wall_ms"]
    for enc, expected_approx in (("fp16", 10.30), ("k8v4", 23.62), ("k4v4", 39.45)):
        rd_ms = _load_strict_json(RECEIPTS_DIR / f"m2_roce_kv_{enc}.json")["summary"]["median_wall_ms"]
        ratio = tcp_ms / rd_ms
        if abs(ratio - expected_approx) > 0.05:
            errors.append(f"m2_{enc}: ratio {ratio:.3f} != expected {expected_approx}")

    # 3. ws3e dual-pair sum internal consistency (same round, same direction!)
    ws3e = _load_strict_json(RECEIPTS_DIR / "ws3e_dual_pair_roce_uncontended.json")
    r3 = next(r for r in ws3e["dual_pair_roce"]["rounds"] if r["round"] == 3)
    p1_tx = r3["pair1"]["sender_wire_gbps"]
    p2_tx = r3["pair2"]["sender_wire_gbps"]
    agg_tx = r3["aggregate_sender_wire_gbps"]
    assert abs((p1_tx + p2_tx) - agg_tx) < 0.002, f"ws3e r3 mismatch: {p1_tx} + {p2_tx} != {agg_tx}"

    # 4. P1-B sync-window dual-pair peak/median check
    sw = _load_strict_json(RECEIPTS_DIR / "p1b_rdma_sync_window.json")["ib_write_bw_sustained"]["clean_72_220__228_125"]["summary"]
    assert abs(sw["cw_agg_rx_hw_gbps_max"] - 49.705) < 0.01
    assert abs(sw["cw_agg_rx_hw_gbps_median"] - 49.667) < 0.01

    # 5. P1-B apples-to-apples server wire RDMA/TCP ratios
    eq = _load_strict_json(RECEIPTS_DIR / "p1b_tcp_vs_rdma_equiv.json")["equivalent_matrix_slots8"]
    for enc, expected in (("fp16", 1.50), ("k8v4", 1.20), ("k4v4", 1.08)):
        ratio = eq[enc]["tcp"]["server_summary"]["median_wall_ms"] / eq[enc]["rdma"]["client_summary"]["median_wall_ms"]
        if abs(ratio - expected) > 0.02:
            errors.append(f"p1b_equiv_{enc}: wire ratio {ratio:.3f} != {expected}")

    # 6. M3 Arrow Lake scaling ratio & wall-vs-sum consistency
    m3 = _load_strict_json(RECEIPTS_DIR / "m3_arc_vulkan_swarm_clean.json")
    s1_tg = m3["single_node_baseline"]["tg_tok_s"]
    sw_m3 = m3["swarm_3node_concurrent"]
    assert abs((sw_m3["sum_node_tg_tok_s"] / s1_tg) - sw_m3["scaling_vs_1node_x"]) < 0.01
    assert abs((sw_m3["total_completion_tokens"] / sw_m3["wall_s"]) - sw_m3["aggregate_wall_tg_tok_s"]) < 0.02

    # 7. Humming fork4 T4 W4A4 peak check
    hf4_t4 = _load_strict_json(RECEIPTS_DIR / "humming_fork4_t4_full.json")
    t4_w4a4_bms = hf4_t4["rungs"]["W4A4_m8n8k32"]["benchmarks"]
    assert max(b["compute_tops"] for b in t4_w4a4_bms) == 54.21
    assert next(b["compute_tops"] for b in t4_w4a4_bms if b["shape_m"] == 2048) == 48.16

    # 8. P0-C win counts match raw JSON
    p0c_rtx = _load_strict_json(RECEIPTS_DIR / "p0c_2080ti_crossover.json")["results"]
    rtx_w64 = sum(
        1
        for r in p0c_rtx
        if r["impls"]["exl3_cfg64"]["tflops_median"]
        > max(
            r["impls"]["cublas_fp32acc"]["tflops_median"],
            r["impls"]["cublas_fp16acc"]["tflops_median"],
            r["impls"]["ext_hgemm"]["tflops_median"],
        )
    )
    rtx_w128 = sum(
        1
        for r in p0c_rtx
        if r["impls"]["exl3_cfg128"]["tflops_median"]
        > max(
            r["impls"]["cublas_fp32acc"]["tflops_median"],
            r["impls"]["cublas_fp16acc"]["tflops_median"],
            r["impls"]["ext_hgemm"]["tflops_median"],
        )
    )
    assert rtx_w64 == 7 and rtx_w128 == 0

    # 9. P0-A T4 thermal-pure 3-way receipt verification
    p0a_t4 = _load_strict_json(RECEIPTS_DIR / "p0a_t4_3way.json")
    assert p0a_t4["thermal_purity_audit"]["residual_ge80c_or_throttled_after_rerun_count"] == 0
    t4_s8192 = next(r for r in p0a_t4["e2e_qwen3_1_7b_3way"]["prefill"] if r["seq_len"] == 8192)
    assert abs(t4_s8192["speedup_C_vs_A_x"] - 6.4321) < 0.01

    # 10. P1-A dual-GPU 4-engine serving receipts present and match README headlines
    for tag, ft_c8, vllm_c8, exl_f16_c8 in (
        ("2080ti", 582.5, 503.5, 529.1),
        ("t4", 181.3, 156.8, 230.8),
    ):
        ft = _load_strict_json(RECEIPTS_DIR / f"p1a_freetoken_serve_{tag}.json")
        assert abs(ft["variants"]["fix_sm75_extend_tile_smem"]["concurrency_runs"]["8"]["summary"]["output_throughput"] - ft_c8) < 0.2
        vl = _load_strict_json(RECEIPTS_DIR / f"p1a_vllm_serve_{tag}.json")
        assert abs(vl["variants"]["fp16_auto"]["concurrency_runs"]["8"]["output_throughput_tok_s"] - vllm_c8) < 0.2
        ex = _load_strict_json(RECEIPTS_DIR / f"p1a_exllamav3_serve_{tag}.json")
        assert abs(ex["variants"]["fork2_9dfc7714_f16acc1"]["generator_serving"]["8"]["output_throughput_tok_s"] - exl_f16_c8) < 0.2
        fa = _load_strict_json(RECEIPTS_DIR / f"p1a_fa_turing_serve_{tag}.json")
        b_tracks = [cv["tracks_input_mutation"] for cv in fa["true_fa_prefill_cudagraph_fa28"]["B_upstream"]["cases"].values()]
        c_tracks = [cv["tracks_input_mutation"] for cv in fa["true_fa_prefill_cudagraph_fa28"]["C_patched"]["cases"].values()]
        assert b_tracks == [False] * 4 and c_tracks == [True] * 4

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    mixed_sum = re.search(r"46\.498\s*Gbps[^\n]*?\(`(\d+\.\d+)\s*\+\s*(\d+\.\d+)\s*Gbps`", readme)
    if mixed_sum:
        a, b = float(mixed_sum.group(1)), float(mixed_sum.group(2))
        if abs((a + b) - 46.498) > 0.005:
            errors.append(f"README.md dual-pair sum mismatch: {a:.3f} + {b:.3f} != 46.498")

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
                # Ignore README prose stating "Zero `PENDING_` slots remain" (no suffix after underscore)
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: remaining marker {m.group(0)!r}")
    assert hits == [], "Stale/remaining pending markers found:\n" + "\n".join(hits)
