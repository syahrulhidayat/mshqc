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


def test_generate_cpc_figures_matches_real_phase1_phase2_json_schemas(
    tmp_path: Path,
) -> None:
    import importlib.util
    import subprocess
    import sys

    fig_src = (ROOT / "repro_cpc/generate_cpc_figures.py").read_text(encoding="utf-8")
    for req_key in (
        'scaling.get("cases")',
        '"t_rhf"',
        '"t_omp2"',
        '"t_lt_sos"',
        '"t_omp3"',
        '"speedup_omp2_vs_psi4"',
        '"speedup_omp3_vs_psi4"',
        '"delta_vs_omp2_mha"',
    ):
        assert req_key in fig_src, f"Kunci skema JSON {req_key} hilang"

    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "`mshqc` v2.1 is a lean" in readme_txt
    assert "repro_cpc/run_cpc_test_run.py" in readme_txt

    if importlib.util.find_spec("matplotlib") is None:
        return

    art = tmp_path / "artifacts"
    out = tmp_path / "figs"
    art.mkdir()

    (art / "phase1_error_bounds.json").write_text(
        json.dumps({
            "cholesky_convergence": [
                {"tau_cd": 1e-4, "de_rhf_ha": 3.9e-5, "de_omp2_ha": 5.0e-5, "de_omp3_ha": 4.3e-5},
                {"tau_cd": 1e-8, "de_rhf_ha": 5.5e-9, "de_omp2_ha": 6.8e-9, "de_omp3_ha": 6.2e-9},
            ],
            "kappa_sweep": [
                {"system": "H2O_eq (0.96 A)", "kappa": 0.5, "delta_vs_omp2_mha": 49.6},
                {"system": "H2O_eq (0.96 A)", "kappa": 10.0, "delta_vs_omp2_mha": 0.0},
            ],
        }),
        encoding="utf-8",
    )

    (art / "phase2_scaling_raw.json").write_text(
        json.dumps({
            "homologous_dz_scaling_exponents": {
                "df_rhf_alpha": 3.93,
                "df_omp2_alpha": 4.36,
                "lt_sos_omp2_alpha": 4.00,
                "df_omp3_alpha": 4.98,
            },
            "cases": [
                {
                    "case_id": "C4H6_DZ", "basis": "cc-pVDZ", "nbf": 86,
                    "t_rhf": 0.12, "t_omp2": 0.40, "t_lt_sos": 1.00, "t_omp3": 2.20,
                },
                {
                    "case_id": "C6H6_DZ", "basis": "cc-pVDZ", "nbf": 114,
                    "t_rhf": 0.31, "t_omp2": 1.31, "t_lt_sos": 2.01, "t_omp3": 7.70,
                },
                {
                    "case_id": "C10H8_DZ", "basis": "cc-pVDZ", "nbf": 180,
                    "t_rhf": 2.80, "t_omp2": 10.03, "t_lt_sos": 15.59, "t_omp3": 91.78,
                },
            ],
        }),
        encoding="utf-8",
    )

    (art / "phase2_head2head_summary.json").write_text(
        json.dumps({
            "psi4_comparison": [
                {
                    "case_id": "C4H6_DZ", "nbf": 86,
                    "speedup_omp2_vs_psi4": 14.11, "speedup_omp3_vs_psi4": 2.23,
                },
                {
                    "case_id": "C6H6_DZ", "nbf": 114,
                    "speedup_omp2_vs_psi4": 5.44, "speedup_omp3_vs_psi4": 1.48,
                },
            ],
        }),
        encoding="utf-8",
    )

    (art / "phase2_physics_cases.json").write_text(
        json.dumps({
            "h2o_symmetric_stretch": [
                {
                    "r_angstrom": 0.96,
                    "rhf": {"energy_ha": -76.02},
                    "omp2": {"energy_ha": -76.23},
                    "kappa_omp2": {"energy_ha": -76.22},
                    "omp3": {"energy_ha": -76.24},
                },
                {
                    "r_angstrom": 1.75,
                    "rhf": {"energy_ha": -75.67},
                    "omp2": {"energy_ha": -75.96},
                    "kappa_omp2": {"energy_ha": -75.91},
                    "omp3": {"energy_ha": -75.95},
                },
            ],
            "oh_radical_dissociation": [
                {
                    "r_angstrom": 0.97,
                    "uhf": {"s_squared": 0.754},
                    "omp2": {"s_squared": 0.753},
                    "kappa_omp2": {"s_squared": 0.753},
                    "omp3": {"s_squared": 0.753},
                },
                {
                    "r_angstrom": 2.60,
                    "uhf": {"s_squared": 1.742},
                    "omp2": {"s_squared": 1.736},
                    "kappa_omp2": {"s_squared": 1.737},
                    "omp3": {"s_squared": 1.736},
                },
            ],
        }),
        encoding="utf-8",
    )

    (art / "cuda_gpu_benchmark_raw.json").write_text(
        json.dumps({
            "gpu_name": "NVIDIA L4",
            "fp64_gemm_4096_tflops": 0.411,
            "records": [
                {
                    "label": "C6H6 (114 BF, FC)", "basis": "cc-pVDZ", "nbf": 114,
                    "t_rhf_cpu": 0.39, "t_rhf_gpu": 0.26,
                    "speedup_omp2": 0.94, "speedup_lt_sos": 1.24, "speedup_omp3": 1.02,
                },
                {
                    "label": "C14H10 (246 BF, FC)", "basis": "cc-pVDZ", "nbf": 246,
                    "t_rhf_cpu": 6.73, "t_rhf_gpu": 1.79,
                    "speedup_omp2": 1.20, "speedup_lt_sos": 1.25, "speedup_omp3": 1.20,
                },
            ],
        }),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "repro_cpc/generate_cpc_figures.py"),
            "--artifacts-dir", str(art),
            "--out-dir", str(out),
        ],
        check=True,
    )
    for stem in (
        "fig1_scaling_and_h2h",
        "fig2_physics_dissociation_and_spin",
        "fig3_error_bounds",
        "fig4_gpu_roofline_and_speedup",
    ):
        assert (out / f"{stem}.pdf").is_file() and (out / f"{stem}.pdf").stat().st_size > 1000
        assert (out / f"{stem}.png").is_file() and (out / f"{stem}.png").stat().st_size > 1000


def test_wheel_packaging_includes_methods_and_backends_subpackages() -> None:
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    st = pyproj.get("tool", {}).get("setuptools", {})
    pkgs = st.get("packages")
    if isinstance(pkgs, list):
        assert {"mshqc", "mshqc.methods", "mshqc.backends"}.issubset(set(pkgs))
    else:
        inc = pkgs["find"].get("include", [])
        assert any(pat in ("mshqc*", "mshqc.*") for pat in inc)

    assert (ROOT / "python/mshqc/methods/__init__.py").is_file()
    assert (ROOT / "python/mshqc/backends/__init__.py").is_file()

    wf = (ROOT / ".github/workflows/release_public.yml").read_text(encoding="utf-8")
    assert 'CIBW_TEST_REQUIRES_MACOS: "numpy<2.4"' in wf
    assert 'CIBW_TEST_ENVIRONMENT_MACOS: "DYLD_LIBRARY_PATH="' in wf


def test_zenodo_publisher_page_size_auth_and_fast_retry_contracts() -> None:
    z_src = (ROOT / ".github/scripts/publish_zenodo.py").read_text(encoding="utf-8")
    ast.parse(z_src, filename="publish_zenodo.py")
    assert '"size": 25' in z_src
    assert '"size": 50' not in z_src
    assert "def _normalize_token(" in z_src
    assert "existing_draft=" in z_src

    wf = (ROOT / ".github/workflows/release_public.yml").read_text(encoding="utf-8")
    assert "skip_build_from_github_release:" in wf
    assert "gh release download" in wf


def test_v210_zenodo_doi_synchronized_across_metadata() -> None:
    expected_doi = "10.5281/zenodo.24755334"
    assert expected_doi in (ROOT / "README.md").read_text(encoding="utf-8")
    assert expected_doi in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    scope_txt = (ROOT / "repro_cpc/CPC_RELEASE_SCOPE.md").read_text(encoding="utf-8")
    assert expected_doi in scope_txt
    assert "- [x] **Phase 3:**" in scope_txt
