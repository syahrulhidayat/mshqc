#!/usr/bin/env python3
"""
repro_cpc/run_phase2_physics_cases.py
Runner resmi Fase 2B CPC — 2 Studi Kasus Fisika Substantif:
  1. Kurva Disosiasi Ikatan (cc-pVDZ, DF):
     - (1A) Peregangan simetris H2O (RHF, R_OH = 0.85..1.95 A): memperlihatkan
       penyempitan celah HOMO-LUMO dan stabilisasi regularisasi kappa-OOMP2 (kappa=1.45)
       vs OMP2/OMP2.5/OMP3.
     - (1B) Disosiasi radikal OH (UHF, R_OH = 0.85..2.60 A): memperlihatkan
       pertumbuhan kontaminasi spin <S^2> pada UHF/UMP2 dan penekanannya oleh
       OMP2, kappa-OOMP2, OMP2.5, dan OMP3.
  2. Optimisasi Geometri & Frekuensi Vibrasi Harmonik (DF-OMP2 vs DF-kappa-OOMP2):
     - Himpunan kulit tertutup + radikal terbuka: HF, H2O (AE & FC), OH, NH2, CH3
       menggunakan gradien nuklir analitik DF (termasuk Strict Frozen-Core Z-vector).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import mshqc
from mshqc import methods as M


def _extract_s2(obj: Any) -> Optional[float]:
    for attr in ("s2", "s_squared"):
        val = getattr(obj, attr, None)
        if val is not None:
            return float(val)
    return None


def _safe_eval(fn) -> Dict[str, Any]:
    try:
        r = fn()
        g_rms = getattr(r, "grad_rms", None)
        return {
            "energy_ha": float(r.energy_total),
            "converged": bool(getattr(r, "converged", True)),
            "iterations": int(getattr(r, "iterations", 1)),
            "grad_rms": float(g_rms) if g_rms is not None else None,
            "s_squared": _extract_s2(r),
        }
    except Exception as exc:
        return {
            "energy_ha": None,
            "converged": False,
            "iterations": 0,
            "grad_rms": None,
            "s_squared": None,
            "error": str(exc),
        }


def _bond_angle_deg(coords: np.ndarray, i: int, center: int, j: int) -> float:
    v1 = coords[i] - coords[center]
    v2 = coords[j] - coords[center]
    cos_t = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return float(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))))


def run_h2o_symmetric_stretch() -> List[dict]:
    theta = math.radians(104.5 / 2.0)
    distances = [0.85, 0.96, 1.15, 1.35, 1.55, 1.75, 1.95]
    rows = []
    for r in distances:
        mol = mshqc.Molecule(0, 1)
        mol.add_atom("O", 0.0, 0.0, 0.0, units="angstrom")
        mol.add_atom("H", 0.0,  r * math.sin(theta), r * math.cos(theta), units="angstrom")
        mol.add_atom("H", 0.0, -r * math.sin(theta), r * math.cos(theta), units="angstrom")

        calc = mshqc.MSHQCCalculator(mol, basis_name="cc-pVDZ", eri_method="df", threshold=1e-10)
        scf_r = calc.run_scf()
        eps = np.asarray(scf_r.orbital_energies_alpha, dtype=np.float64)
        hl_gap = float(eps[calc.n_alpha] - eps[calc.n_alpha - 1])

        row = {
            "r_angstrom": r,
            "homo_lumo_gap_ha": round(hl_gap, 5),
            "rhf": {"energy_ha": float(scf_r.energy_total), "converged": bool(scf_r.converged)},
            "rmp2": _safe_eval(lambda: calc.run_mp2(scf_r)),
            "omp2": _safe_eval(lambda: calc.run_omp2(scf_r, grad_thresh=1e-6, max_iter=150)),
            "kappa_omp2": _safe_eval(lambda: calc.run_kappa_omp2(scf_r, kappa=1.45, grad_thresh=1e-6, max_iter=150)),
            "omp25": _safe_eval(lambda: calc.run_omp25(scf_r, grad_thresh=1e-6, max_iter=150)),
            "omp3": _safe_eval(lambda: calc.run_omp3(scf_r, grad_thresh=1e-6, max_iter=150)),
        }
        rows.append(row)
        print(
            f"[H2O R={r:.2f} A] gap={hl_gap:.3f} | OMP2={row['omp2']['energy_ha']} "
            f"(conv={row['omp2']['converged']}) | k-OOMP2={row['kappa_omp2']['energy_ha']} "
            f"(conv={row['kappa_omp2']['converged']})",
            flush=True,
        )
    return rows


def run_oh_radical_dissociation() -> List[dict]:
    distances = [0.85, 0.97, 1.20, 1.50, 1.80, 2.20, 2.60]
    rows = []
    for r in distances:
        mol = mshqc.Molecule(0, 2)
        mol.add_atom("O", 0.0, 0.0, 0.0, units="angstrom")
        mol.add_atom("H", 0.0, 0.0, r, units="angstrom")

        calc = mshqc.MSHQCCalculator(mol, basis_name="cc-pVDZ", eri_method="df", reference="uhf", threshold=1e-10)
        scf_r = calc.run_scf()

        row = {
            "r_angstrom": r,
            "uhf": {
                "energy_ha": float(scf_r.energy_total),
                "converged": bool(scf_r.converged),
                "s_squared": _extract_s2(scf_r),
            },
            "ump2": _safe_eval(lambda: calc.run_mp2(scf_r)),
            "omp2": _safe_eval(lambda: calc.run_omp2(scf_r, grad_thresh=1e-6, max_iter=150)),
            "kappa_omp2": _safe_eval(lambda: calc.run_kappa_omp2(scf_r, kappa=1.45, grad_thresh=1e-6, max_iter=150)),
            "omp25": _safe_eval(lambda: calc.run_omp25(scf_r, grad_thresh=1e-6, max_iter=150)),
            "omp3": _safe_eval(lambda: calc.run_omp3(scf_r, grad_thresh=1e-6, max_iter=150)),
        }
        rows.append(row)
        def _ps2(val: Optional[float]) -> str:
            return f"{val:.4f}" if val is not None else "None"

        print(
            f"[OH  R={r:.2f} A] <S2>: UHF={_ps2(row['uhf']['s_squared'])} | "
            f"OMP2={_ps2(row['omp2']['s_squared'])} | k-OOMP2={_ps2(row['kappa_omp2']['s_squared'])} | "
            f"OMP3={_ps2(row['omp3']['s_squared'])}",
            flush=True,
        )
    return rows


def _make_geom_systems():
    def mk_hf():
        m = mshqc.Molecule(0, 1)
        m.add_atom("F", 0.0, 0.0, 0.0, units="angstrom")
        m.add_atom("H", 0.0, 0.0, 0.95, units="angstrom")
        return m

    def mk_h2o():
        m = mshqc.Molecule(0, 1)
        m.add_atom("O", 0.0, 0.0, 0.125, units="angstrom")
        m.add_atom("H", 0.0,  0.78, -0.49, units="angstrom")
        m.add_atom("H", 0.0, -0.78, -0.49, units="angstrom")
        return m

    def mk_oh():
        m = mshqc.Molecule(0, 2)
        m.add_atom("O", 0.0, 0.0, 0.0, units="angstrom")
        m.add_atom("H", 0.0, 0.0, 1.00, units="angstrom")
        return m

    def mk_nh2():
        m = mshqc.Molecule(0, 2)
        m.add_atom("N", 0.0, 0.0, 0.14, units="angstrom")
        m.add_atom("H", 0.0,  0.82, -0.50, units="angstrom")
        m.add_atom("H", 0.0, -0.82, -0.50, units="angstrom")
        return m

    def mk_ch3():
        m = mshqc.Molecule(0, 2)
        r0 = 1.09
        m.add_atom("C", 0.0, 0.0, 0.02, units="angstrom")
        for k in range(3):
            ang = 2.0 * math.pi * k / 3.0
            m.add_atom("H", r0 * math.cos(ang), r0 * math.sin(ang), 0.0, units="angstrom")
        return m

    return [
        ("HF (RHF, FC)",     mk_hf,  "rhf", True,  "F1-H2", None),
        ("H2O (RHF, AE)",    mk_h2o, "rhf", False, "O1-H2", (1, 0, 2)),
        ("H2O (RHF, FC)",    mk_h2o, "rhf", True,  "O1-H2", (1, 0, 2)),
        ("OH (UHF, FC)",     mk_oh,  "uhf", True,  "O1-H2", None),
        ("NH2 (UHF, FC)",    mk_nh2, "uhf", True,  "N1-H2", (1, 0, 2)),
        ("CH3 (UHF, FC)",    mk_ch3, "uhf", True,  "C1-H2", (1, 0, 2)),
    ]


def run_geom_and_vibrations() -> List[dict]:
    rows = []
    for label, factory, ref, fc, bond_key, angle_idx in _make_geom_systems():
        for method in ("omp2", "kappa-omp2"):
            mol = factory()
            opt = M.optimize_geometry_thin_core(
                mol,
                method=method,
                eri_mode="df",
                basis="cc-pVDZ",
                reference=ref,
                freeze_core=fc,
                g_rms_tol=1e-6,
                g_max_tol=3e-6,
                dx_rms_tol=4e-6,
                dx_max_tol=1.2e-5,
            )
            vib = M.compute_frequencies_thin_core(
                mol,
                method=method,
                eri_mode="df",
                basis="cc-pVDZ",
                reference=ref,
                freeze_core=fc,
            )
            r_eq = float(opt.bond_lengths_angstrom[bond_key])
            ang_deg = (
                _bond_angle_deg(opt.coordinates_angstrom, *angle_idx)
                if angle_idx is not None
                else None
            )
            freqs = [round(float(f), 2) for f in sorted(vib.frequencies_cm1)]
            row = {
                "system": label,
                "method": f"DF-{method.upper()}",
                "converged": bool(opt.converged),
                "iterations": int(opt.iterations),
                "r_eq_angstrom": round(r_eq, 5),
                "angle_deg": round(ang_deg, 2) if ang_deg is not None else None,
                "e_opt_ha": float(opt.final_energy),
                "frequencies_cm1": freqs,
                "n_imaginary": int(vib.n_imaginary),
                "zpe_kcal_mol": round(float(vib.zpe_kcal_mol), 3),
                "wall_time_s": round(float(opt.wall_time_sec), 3),
            }
            rows.append(row)
            print(
                f"[GEOM {label:14s} | {row['method']:13s}] R={r_eq:.5f} A | "
                f"freqs={freqs} | imag={row['n_imaginary']} | {row['wall_time_s']:.2f}s",
                flush=True,
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="CPC Phase 2B Substantive Physics Cases Runner")
    parser.add_argument("--out-json", default="phase2_physics_cases.json")
    parser.add_argument("--out-md", default="phase2_physics_cases.md")
    args = parser.parse_args()

    t0 = time.perf_counter()
    h2o_pes = run_h2o_symmetric_stretch()
    oh_pes = run_oh_radical_dissociation()
    geom_rows = run_geom_and_vibrations()

    def _fmt_e(d: dict) -> str:
        if d.get("energy_ha") is None:
            return "FAIL"
        mark = "" if d.get("converged", True) else "*"
        return f"{d['energy_ha']:.6f}{mark}"

    def _fmt_s2(d: dict) -> str:
        val = d.get("s_squared")
        return f"{val:.4f}" if val is not None else "-"

    md = [
        f"### Phase 2B — mshqc v{mshqc.__version__} Substantive Physics Benchmarks (`cc-pVDZ`, DF)",
        "",
        "#### 1A. Symmetric O–H Bond Stretch of $\\text{H}_2\\text{O}$ (RHF, `*` = non-converged within 150 iter)",
        "| R (A) | HOMO-LUMO (Ha) | RHF | RMP2 | OMP2 | kappa-OOMP2 (1.45) | OMP2.5 | OMP3 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in h2o_pes:
        md.append(
            f"| {r['r_angstrom']:.2f} | {r['homo_lumo_gap_ha']:.4f} | {_fmt_e(r['rhf'])} | "
            f"{_fmt_e(r['rmp2'])} | {_fmt_e(r['omp2'])} | {_fmt_e(r['kappa_omp2'])} | "
            f"{_fmt_e(r['omp25'])} | {_fmt_e(r['omp3'])} |"
        )

    def _fmt_oh_e(d: dict) -> str:
        e_val = d.get("energy_ha")
        if e_val is None or not math.isfinite(e_val):
            return "FAIL"
        if e_val < -77.0 or e_val > -74.0:
            return f"{e_val:.3f} (DIV)"
        mark = "" if d.get("converged", True) else "*"
        return f"{e_val:.6f}{mark}"

    md += [
        "",
        "#### 1B. Open-Shell OH Radical Dissociation & Spin Contamination $\\langle \\hat{S}^2 \\rangle$ (UHF, Ideal = 0.7500; `*` = non-converged within 150 iter, `DIV` = intruder-state divergence)",
        "| R (A) | E_UHF | E_OMP2 | E_kOOMP2 | E_OMP3 | <S^2> UHF | <S^2> OMP2 | <S^2> kOOMP2 | <S^2> OMP2.5 | <S^2> OMP3 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in oh_pes:
        md.append(
            f"| {r['r_angstrom']:.2f} | {_fmt_oh_e(r['uhf'])} | {_fmt_oh_e(r['omp2'])} | "
            f"{_fmt_oh_e(r['kappa_omp2'])} | {_fmt_oh_e(r['omp3'])} | "
            f"{_fmt_s2(r['uhf'])} | {_fmt_s2(r['omp2'])} | {_fmt_s2(r['kappa_omp2'])} | "
            f"{_fmt_s2(r['omp25'])} | {_fmt_s2(r['omp3'])} |"
        )

    md += [
        "",
        "#### 2. Analytic DF-Gradient Geometry Optimization & Harmonic Vibrations (Closed-Shell + Open-Shell Radicals)",
        "| System | Method | R_eq (A) | Angle (deg) | E_opt (Ha) | Frequencies (cm^-1) | ZPE (kcal/mol) | Imag | Iter | Time (s) |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in geom_rows:
        ang_s = f"{r['angle_deg']:.2f}" if r["angle_deg"] is not None else "-"
        f_s = ", ".join(f"{x:.1f}" for x in r["frequencies_cm1"])
        md.append(
            f"| {r['system']} | {r['method']} | {r['r_eq_angstrom']:.5f} | {ang_s} | "
            f"{r['e_opt_ha']:.8f} | {f_s} | {r['zpe_kcal_mol']:.3f} | {r['n_imaginary']} | "
            f"{r['iterations']} | {r['wall_time_s']:.2f} |"
        )

    md_text = "\n".join(md) + "\n"
    payload = {
        "mshqc_version": mshqc.__version__,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "h2o_symmetric_stretch": h2o_pes,
        "oh_radical_dissociation": oh_pes,
        "geometry_and_vibrations": geom_rows,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
