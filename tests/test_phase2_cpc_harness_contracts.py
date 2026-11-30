#!/usr/bin/env python3
"""
tests/test_phase2_cpc_harness_contracts.py
Unit test kontrak sub-detik (tanpa kompilasi C++ / Psi4) untuk memastikan
harness Fase 2 CPC tidak lagi menyembunyikan stderr atau salah membaca <S^2>.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_physics_harness_extracts_s2_attribute() -> None:
    mod = _load_module("repro_cpc/run_phase2_physics_cases.py", "repro_p2_phys")
    dummy_hybrid = SimpleNamespace(energy_total=-75.5, converged=True, iterations=4, grad_rms=1e-7, s2=0.7512)
    out = mod._safe_eval(lambda: dummy_hybrid)
    assert out["s_squared"] == pytest.approx(0.7512, abs=1e-12)
    assert out["grad_rms"] == pytest.approx(1e-7, abs=1e-12)

    dummy_legacy = SimpleNamespace(energy_total=-75.4, converged=True, iterations=3, s_squared=0.7600)
    out_legacy = mod._safe_eval(lambda: dummy_legacy)
    assert out_legacy["s_squared"] == pytest.approx(0.7600, abs=1e-12)


def test_scaling_h2h_uses_all_electron_and_surfaces_worker_stderr() -> None:
    mod = _load_module("repro_cpc/run_phase2_scaling.py", "repro_p2_scale")
    assert all(fc is False for _, _, _, fc, _ in mod.H2H_CASES), (
        "H2H_CASES wajib All-Electron (False) agar kompatibel 100% dengan Psi4 dfocc OMP2/OMP3."
    )
    with pytest.raises(RuntimeError, match="WORKER STDERR"):
        mod._spawn_worker(["--mode", "mode-yang-tidak-valid"])


def test_pyscf_worker_uses_dfmp2_submodule() -> None:
    src = (ROOT / "repro_cpc/run_phase2_scaling.py").read_text(encoding="utf-8")
    assert "from pyscf.mp import dfmp2" in src
    assert "dfmp2.DFMP2(" in src
    assert "mp.DFMP2(" not in src
