"""Repository integrity, receipt schema, OPSEC, and build verification tests."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_CHARTS = (
    "fa_turing_3way_attribution.png",
    "exl3_hgemm_m_crossover.png",
    "rocev2_kv_vs_recompute_crossover.png",
    "fa75_vs_sdpa_turing.png",
    "m1_qsa_tc_vs_triton36.png",
    "humming_sm75_precision_ladder.png",
    "sage_attention_amdahl_roofline.png",
    "tok_per_watt_crown.png",
    "rocev2_kv_transfer_latency.png",
)

REQUIRED_WRITEUPS = (
    "01_solving_triton36_sm75_scalar_fma_qsa.md",
    "02_turing_sm75_precision_ladder_and_sage_nogo.md",
    "03_heterogeneous_rocev2_and_vulkan_edge_economics.md",
)

REQUIRED_PATCHES = (
    "flash_attention_turing.md",
    "exllamav3.md",
    "magnitude.md",
    "humming.md",
    "freetoken.md",
)


def _assert_finite_json(value: object, path_label: str) -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float {value!r} in {path_label}"
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_finite_json(v, f"{path_label}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_json(item, f"{path_label}[{idx}]")


def test_opsec_hygiene_passes() -> None:
    script = REPO_ROOT / ".github" / "scripts" / "opsec_hygiene_check.py"
    assert script.is_file()
    spec = importlib.util.spec_from_file_location("opsec_hygiene_check", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    findings = mod.scan_repository(REPO_ROOT)
    assert findings == [], f"OPSEC violations found: {findings}"


def test_json_receipts_valid_and_finite() -> None:
    receipts_dir = REPO_ROOT / "benchmarks" / "receipts"
    json_files = sorted(receipts_dir.glob("*.json"))
    assert len(json_files) >= 10, f"Expected >= 10 JSON receipts, found {len(json_files)}"
    for path in json_files:
        raw = path.read_text(encoding="utf-8")

        def _reject_constant(constant: str, name: str = path.name) -> None:
            raise ValueError(f"Disallowed JSON constant {constant} in {name}")

        data = json.loads(raw, parse_constant=_reject_constant)
        assert isinstance(data, dict) and data, f"Receipt {path.name} must be a non-empty object"
        _assert_finite_json(data, path.name)


def test_required_assets_and_readme_links_exist() -> None:
    charts_dir = REPO_ROOT / "charts"
    for name in REQUIRED_CHARTS:
        p = charts_dir / name
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing or tiny chart: {name}"

    writeups_dir = REPO_ROOT / "writeups"
    for name in REQUIRED_WRITEUPS:
        p = writeups_dir / name
        assert p.is_file() and p.stat().st_size > 1_000, f"Missing writeup: {name}"

    patches_dir = REPO_ROOT / "patches"
    for name in REQUIRED_PATCHES:
        p = patches_dir / name
        assert p.is_file() and p.stat().st_size > 1_000, f"Missing patch draft: {name}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for match in re.finditer(r"!\[[^\]]*\]\((charts/[^)]+\.png)\)", readme):
        target = REPO_ROOT / match.group(1)
        assert target.is_file(), f"README references missing chart: {match.group(1)}"
    for name in REQUIRED_CHARTS:
        assert f"charts/{name}" in readme, f"README missing link to charts/{name}"


def test_qsa_sm75_tc_python_syntax() -> None:
    qsa_root = REPO_ROOT / "kernels" / "qsa_sm75_tc"
    py_files = sorted(qsa_root.rglob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path.relative_to(REPO_ROOT)))


def _is_ci_env() -> bool:
    return os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


def test_receipt_manifest_inventory_exact() -> None:
    """Reconcile benchmarks/receipts/SHA256SUMS against disk inventory (0 missing, 0 stale, 0 dup)."""
    import hashlib

    receipts_dir = REPO_ROOT / "benchmarks" / "receipts"
    manifest = receipts_dir / "SHA256SUMS"
    assert manifest.is_file()
    entries = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    parsed = [line.split("  ", 1) for line in entries]
    assert all(len(parts) == 2 for parts in parsed), "Malformed line in SHA256SUMS"
    rel_paths = [parts[1] for parts in parsed]
    assert len(rel_paths) == len(set(rel_paths)), "Duplicate entries in SHA256SUMS"

    on_disk = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in receipts_dir.iterdir()
        if p.is_file() and p.name != "SHA256SUMS"
    )
    assert sorted(rel_paths) == on_disk, (
        f"SHA256SUMS mismatch: missing={sorted(set(on_disk) - set(rel_paths))}, "
        f"stale={sorted(set(rel_paths) - set(on_disk))}"
    )
    for expected_sha, rel_path in parsed:
        actual = hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()
        assert actual == expected_sha, f"SHA-256 mismatch for {rel_path}"

    json_count = sum(1 for p in on_disk if p.endswith(".json"))
    non_json_count = len(on_disk) - json_count
    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    notes = zenodo.get("notes", "")
    assert f"{json_count}/{json_count}" in notes, f".zenodo.json notes missing {json_count}/{json_count}"
    assert f"{len(on_disk)}/{len(on_disk)}" in notes, f".zenodo.json notes missing {len(on_disk)}/{len(on_disk)}"
    assert non_json_count == 1 and "freetoken_offload_2080ti.txt" in notes


def test_mag_roce_kv_cargo_test() -> None:
    manifest = REPO_ROOT / "transport" / "mag_roce_kv" / "Cargo.toml"
    assert manifest.is_file()
    env = os.environ.copy()
    cargo = shutil.which("cargo", path=env.get("PATH"))
    if cargo is None:
        if _is_ci_env():
            raise AssertionError("cargo not found on PATH")
        pytest.skip(
            "cargo not found on PATH; install the Rust toolchain to run mag-roce-kv cargo tests"
        )
    proc = subprocess.run(
        [cargo, "test", "--manifest-path", str(manifest)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cargo test failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.parametrize("ci_val,should_fail", [("", False), ("0", False), ("false", False), ("true", True)])
def test_mag_roce_kv_cargo_missing_behavior(
    monkeypatch: pytest.MonkeyPatch, ci_val: str, should_fail: bool
) -> None:
    monkeypatch.setattr(shutil, "which", lambda *_a, **_kw: None)
    if ci_val:
        monkeypatch.setenv("CI", ci_val)
    else:
        monkeypatch.delenv("CI", raising=False)
    if should_fail:
        with pytest.raises(AssertionError, match="cargo not found on PATH"):
            test_mag_roce_kv_cargo_test()
    else:
        with pytest.raises(pytest.skip.Exception, match="cargo not found on PATH"):
            test_mag_roce_kv_cargo_test()
