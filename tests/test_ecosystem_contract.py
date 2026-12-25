# SPDX-License-Identifier: Apache-2.0
"""Standalone contract, schema, isolation, and OPSEC tests for ecosystem capability v1."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "emit_ecosystem_capability.py"
MANIFEST_PATH = REPO_ROOT / "ecosystem" / "capability.v1.json"
OPSEC_SCRIPT = REPO_ROOT / ".github" / "scripts" / "opsec_hygiene_check.py"

EXPECTED_PRODUCES_SCHEMAS = (
    "boylenet.turing.v1",
    "p0c_crossover_v1",
    "p0c_occupancy_ptxas_v1",
    "boylenet.m3.arc_vulkan_3node_clean.v2",
)
EXPECTED_RECEIPT_SCHEMAS = (
    "p0c_crossover_v1",
    "p0c_occupancy_ptxas_v1",
    "boylenet.m3.arc_vulkan_3node_clean.v2",
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _emitter() -> Any:
    return _load_module("emit_ecosystem_capability", SCRIPT_PATH)


def test_checked_in_manifest_matches_generator_and_citation() -> None:
    mod = _emitter()
    assert MANIFEST_PATH.is_file(), "ecosystem/capability.v1.json must exist"
    raw_bytes = MANIFEST_PATH.read_bytes()
    actual_text = raw_bytes.decode("utf-8", errors="strict")
    actual = mod.strict_load_json(raw_bytes)
    expected = mod.build_capability_manifest(REPO_ROOT)

    assert mod.validate_capability_manifest(actual) == expected
    assert actual_text == mod.serialize_manifest(expected)
    assert actual["version"] == mod.read_citation_version(REPO_ROOT)


def test_manifest_declares_required_schemas_and_metadata() -> None:
    mod = _emitter()
    manifest = mod.strict_load_json(MANIFEST_PATH.read_bytes())

    assert manifest["schema_version"] == "boylenet.ecosystem.capability.v1"
    assert manifest["project_id"] == "boylenet-turing"
    assert manifest["role"] == "workload_runtime"
    assert manifest["execution_mode"] == "live_optional"
    assert manifest["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": True,
    }
    assert manifest["consumes_schemas"] == []
    assert tuple(manifest["produces_schemas"]) == EXPECTED_PRODUCES_SCHEMAS
    assert manifest["power_meter_sources"] == ["nvml_board", "rapl_pkg", "rapl_psys"]
    assert manifest["legacy_adapted"] is False
    assert manifest["source_schema"] == "boylenet.turing.v1"
    assert 0 < len(manifest["notes"]) <= 512

    found_receipt_schemas: set[str] = set()
    for receipt_file in sorted((REPO_ROOT / "benchmarks" / "receipts").glob("*.json")):
        payload = json.loads(receipt_file.read_text(encoding="utf-8"))
        schema_tag = payload.get("schema")
        if isinstance(schema_tag, str):
            found_receipt_schemas.add(schema_tag)
    for schema_tag in EXPECTED_RECEIPT_SCHEMAS:
        assert schema_tag in found_receipt_schemas, (
            f"Declared receipt schema {schema_tag!r} missing from benchmarks/receipts/"
        )


def test_validator_rejects_invalid_and_unsafe_manifests() -> None:
    mod = _emitter()
    base = mod.build_capability_manifest(REPO_ROOT)

    missing_key = copy.deepcopy(base)
    missing_key.pop("notes")
    with pytest.raises(ValueError, match="missing"):
        mod.validate_capability_manifest(missing_key)

    extra_key = copy.deepcopy(base)
    extra_key["unexpected"] = True
    with pytest.raises(ValueError, match="extra"):
        mod.validate_capability_manifest(extra_key)

    bad_schema_ver = copy.deepcopy(base)
    bad_schema_ver["schema_version"] = "boylenet.ecosystem.capability.v0"
    with pytest.raises(ValueError, match="schema_version"):
        mod.validate_capability_manifest(bad_schema_ver)

    bad_project = copy.deepcopy(base)
    bad_project["project_id"] = "Invalid Upper"
    with pytest.raises(ValueError, match="project_id"):
        mod.validate_capability_manifest(bad_project)

    bad_version = copy.deepcopy(base)
    bad_version["version"] = "v1"
    with pytest.raises(ValueError, match="semver"):
        mod.validate_capability_manifest(bad_version)

    bad_role = copy.deepcopy(base)
    bad_role["role"] = "orchestrator"
    with pytest.raises(ValueError, match="role"):
        mod.validate_capability_manifest(bad_role)

    bad_mode = copy.deepcopy(base)
    bad_mode["execution_mode"] = "unrestricted"
    with pytest.raises(ValueError, match="execution_mode"):
        mod.validate_capability_manifest(bad_mode)

    non_bool_effect = copy.deepcopy(base)
    non_bool_effect["side_effects"]["subprocess_execution"] = 1
    with pytest.raises(TypeError, match="boolean"):
        mod.validate_capability_manifest(non_bool_effect)

    sim_with_effect = copy.deepcopy(base)
    sim_with_effect["execution_mode"] = "simulation_only"
    sim_with_effect["side_effects"]["subprocess_execution"] = True
    with pytest.raises(ValueError, match="simulation_only"):
        mod.validate_capability_manifest(sim_with_effect)

    grid_live = copy.deepcopy(base)
    grid_live["project_id"] = "boylenet-grid"
    grid_live["execution_mode"] = "live_optional"
    with pytest.raises(ValueError, match="boylenet-grid"):
        mod.validate_capability_manifest(grid_live)

    dup_schema = copy.deepcopy(base)
    dup_schema["produces_schemas"].append("boylenet.turing.v1")
    with pytest.raises(ValueError, match="duplicate"):
        mod.validate_capability_manifest(dup_schema)

    bad_meter = copy.deepcopy(base)
    bad_meter["power_meter_sources"].append("estimated_tdp")
    with pytest.raises(ValueError, match="power_meter_sources"):
        mod.validate_capability_manifest(bad_meter)

    long_notes = copy.deepcopy(base)
    long_notes["notes"] = "a" * 513
    with pytest.raises(ValueError, match="notes"):
        mod.validate_capability_manifest(long_notes)

    with pytest.raises(ValueError, match="Duplicate"):
        mod.strict_load_json('{"a": 1, "a": 2}')

    with pytest.raises(ValueError, match="non-finite"):
        mod.strict_load_json('{"a": NaN}')


def test_emitter_uses_pure_stdlib_imports_only() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=SCRIPT_PATH.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports are disallowed in standalone script"
            if node.module:
                top = node.module.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"


def test_standalone_zero_sibling_execution(tmp_path: Path) -> None:
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    for args in (
        ["--check"],
        ["--validate", str(MANIFEST_PATH)],
        ["--stdout"],
    ):
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(SCRIPT_PATH), *args],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Standalone run failed for {args}: stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        if args == ["--stdout"]:
            assert proc.stdout == MANIFEST_PATH.read_text(encoding="utf-8")

    # Verify --check fails closed on tampered drift without mutating repo files.
    drifted = tmp_path / "drifted.json"
    mod = _emitter()
    payload = mod.build_capability_manifest(REPO_ROOT)
    payload["notes"] = "drifted copy"
    drifted.write_text(mod.serialize_manifest(payload), encoding="utf-8")

    drift_proc = subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT_PATH), "--check", "--input", str(drifted)],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert drift_proc.returncode != 0
    assert "drift" in drift_proc.stderr.lower()


def test_opsec_cleanliness_of_ecosystem_files() -> None:
    mod = _emitter()
    a, b, c, d = 10, 20, 30, 40
    controls = (
        ("private_ipv4", f"addr={a}.{b}.{c}.{d}"),
        ("user_home_path", "/" + "ho" + "me/demo/work"),
        ("internal_dns_suffix", "node." + "loc" + "al"),
        ("token_prefix_github", "gh" + "p_" + ("A1b2C3d4" * 4)),
    )
    for expected_code, sample in controls:
        assert expected_code in mod.scan_text_opsec(sample), (
            f"OPSEC positive control failed for {expected_code}"
        )

    bad_manifest = mod.build_capability_manifest(REPO_ROOT)
    bad_manifest["notes"] = f"leaked host {a}.{b}.{c}.{d}"
    with pytest.raises(ValueError, match="OPSEC"):
        mod.validate_capability_manifest(bad_manifest)

    raw_manifest_text = MANIFEST_PATH.read_text(encoding="utf-8")
    assert mod.scan_text_opsec(raw_manifest_text) == []

    opsec_mod = _load_module("opsec_hygiene_check", OPSEC_SCRIPT)
    for target in (MANIFEST_PATH, SCRIPT_PATH, Path(__file__)):
        text = target.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            hits = opsec_mod._scan_line_patterns(line)
            assert hits == [], f"{target.name}:{lineno}: OPSEC pattern hit {hits}"
