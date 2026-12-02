#!/usr/bin/env python3
"""
tests/test_phase3_release_contracts.py
Sub-second contract tests for mshqc v2.1.0 CPC Phase 3 packaging & manual release workflow.
"""
from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VER = "2.1.0"


def test_version_synchronized_across_all_release_manifests() -> None:
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == EXPECTED_VER

    cmake_txt = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert f"project(mshqc VERSION {EXPECTED_VER} LANGUAGES CXX C)" in cmake_txt

    init_txt = (ROOT / "python/mshqc/__init__.py").read_text(encoding="utf-8")
    assert f'__version__ = "{EXPECTED_VER}"' in init_txt

    pyi_txt = (ROOT / "python/mshqc/_mshqc.pyi").read_text(encoding="utf-8")
    assert f"(v{EXPECTED_VER})" in pyi_txt

    cff_txt = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'version: "{EXPECTED_VER}"' in cff_txt

    zen = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zen["version"] == EXPECTED_VER

    st8_txt = (ROOT / "tests/test_thin_core_stage8_parity.py").read_text(encoding="utf-8")
    assert f'assert mshqc.__version__ == "{EXPECTED_VER}"' in st8_txt


def test_release_workflow_is_strictly_manual_with_cibuildwheel_smoke_test() -> None:
    wf = (ROOT / ".github/workflows/release_public.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in wf
    assert "\n  tags:" not in wf
    assert "\n  push:" not in wf
    assert "startsWith(github.ref, 'refs/tags/v')" not in wf
    assert 'CIBW_TEST_SKIP: ""' in wf
    assert 'CIBW_TEST_COMMAND: "python {project}/repro_cpc/run_cpc_test_run.py --quick"' in wf


def test_cpc_repro_artifacts_and_license_hygiene() -> None:
    for rel in (
        "repro_cpc/run_cpc_test_run.py",
        "repro_cpc/generate_cpc_figures.py",
    ):
        p = ROOT / rel
        assert p.is_file(), f"Berkas Phase 3 hilang: {rel}"
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    assert (ROOT / "Dockerfile.cpc").is_file()
    mol_cc = (ROOT / "src/core/molecule.cc").read_text(encoding="utf-8")
    assert "MIT License" not in mol_cc
    assert "Muhamad Sahrul Hidayat" not in mol_cc

    chg = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{EXPECTED_VER}]" in chg
