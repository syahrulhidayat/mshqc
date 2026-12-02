#!/usr/bin/env python3
"""
repro_cpc/run_cpc_test_run.py
Deterministic CPC Program Summary Test Run (< 30 s) & cibuildwheel smoke check (--quick).
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import mshqc
from mshqc import methods as M


def run_quick_smoke() -> Dict[str, Any]:
    t0 = time.perf_counter()
    res = mshqc.run(
        "H2O",
        method=["rhf", "omp2"],
        basis="cc-pVDZ",
        eri_method="df",
        threshold=1e-10,
        grad_thresh=1e-6,
    )
    e_rhf = float(res["rhf"]["energy"])
    e_omp2 = float(res["omp2"]["energy"])
    assert res["rhf"]["result"].converged, "H2O DF-RHF gagal konvergen"
    assert res["omp2"]["result"].converged, "H2O DF-OMP2 gagal konvergen"
    assert abs(e_rhf - (-76.02784962)) < 1.0e-5, f"H2O RHF drift: {e_rhf}"
    assert abs(e_omp2 - (-76.23271837)) < 1.0e-5, f"H2O OMP2 drift: {e_omp2}"
    dt = time.perf_counter() - t0
    print(
        f"[MSHQC v{mshqc.__version__} QUICK SMOKE PASS] "
        f"H2O DF-RHF={e_rhf:.8f} Ha | DF-OMP2={e_omp2:.8f} Ha ({dt:.2f} s)",
        flush=True,
    )
    return {"version": mshqc.__version__, "e_rhf": e_rhf, "e_omp2": e_omp2, "elapsed_s": round(dt, 3)}


def run_full_cpc_test_run() -> Dict[str, Any]:
    t_start = time.perf_counter()

    # 1. Closed-shell H2O multi-method hierarchy (DF, cc-pVDZ)
    h2o = M.align_principal_axes(mshqc.molecule("H2O"))
    sym_h2o = M.detect_abelian_symmetry(h2o)
    assert sym_h2o.point_group == "C2v", f"Point group H2O salah: {sym_h2o.point_group}"

    h2o_methods = ["rhf", "rmp2", "omp2", "lt-sos-omp2", "kappa-omp2", "omp2.5", "omp3"]
    h2o_res = mshqc.run(
        h2o,
        method=h2o_methods,
        basis="cc-pVDZ",
        eri_method="df",
        threshold=1e-10,
        grad_thresh=1e-6,
    )
    h2o_energies = {k: float(h2o_res[k]["energy"]) for k in h2o_methods}
    for k in ("rhf", "omp2", "lt-sos-omp2", "kappa-omp2", "omp2.5", "omp3"):
        assert h2o_res[k]["result"].converged, f"H2O {k} tidak konvergen"
    assert h2o_energies["omp3"] < h2o_energies["omp2"] < h2o_energies["rhf"]

    # 2. Open-shell CN radical spin-contamination suppression (UHF vs OMP2 / kappa-OOMP2)
    cn = mshqc.Molecule(0, 2)
    cn.add_atom("C", 0.0, 0.0, 0.0, units="angstrom")
    cn.add_atom("N", 0.0, 0.0, 1.1718, units="angstrom")
    cn_calc = mshqc.MSHQCCalculator(
        cn, basis_name="cc-pVDZ", eri_method="df", reference="uhf", threshold=1e-10
    )
    cn_uhf = cn_calc.run_scf()
    cn_omp2 = cn_calc.run_omp2(cn_uhf, grad_thresh=1e-5, max_iter=200)
    cn_komp2 = cn_calc.run_kappa_omp2(cn_uhf, kappa=1.45, grad_thresh=1e-5, max_iter=200)
    assert cn_uhf.converged, f"CN UHF gagal konvergen (iter={cn_uhf.iterations})"
    assert cn_omp2.converged, f"CN OMP2 gagal konvergen (iter={cn_omp2.iterations}, grad_rms={cn_omp2.grad_rms:.2e})"
    assert cn_komp2.converged, f"CN k-OOMP2 gagal konvergen (iter={cn_komp2.iterations}, grad_rms={cn_komp2.grad_rms:.2e})"
    assert cn_omp2.s2 < cn_uhf.s2 - 0.30, "Supresi spin CN tidak tercapai"

    # 3. Analytic DF-OMP2 nuclear gradient conservation & geometry optimization (H2O)
    e_grad, g_ana = M.compute_df_gradient(
        h2o, method="omp2", basis_name="cc-pVDZ", reference="rhf", threshold=1e-11, orb_grad_tol=1e-8
    )
    trans_err = float(np.max(np.abs(np.sum(g_ana, axis=0))))
    assert trans_err < 1.0e-11, f"Invariansi translasi terlanggar: {trans_err:.2e}"

    h2o_opt = h2o.optimize_geometry(method="omp2", basis="cc-pVDZ", g_convergence="gau_tight")
    assert h2o_opt.converged, "Optimasi geometri H2O gagal konvergen"

    # 4. Pure-NumPy pluggable backend parity check
    from mshqc.backends import use_backend

    calc_p = mshqc.MSHQCCalculator(h2o, basis_name="cc-pVDZ", eri_method="df", threshold=1e-10)
    scf_cpp = calc_p.run_scf()
    with use_backend("numpy"):
        scf_np = calc_p.run_scf()
    de_backend = abs(float(scf_cpp.energy_total) - float(scf_np.energy_total))
    assert de_backend < 1.0e-11, f"Paritas backend C++ vs NumPy melampaui batas: {de_backend:.2e}"

    elapsed = time.perf_counter() - t_start
    payload = {
        "mshqc_version": str(mshqc.__version__),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "elapsed_s": round(elapsed, 3),
        "h2o_point_group": sym_h2o.point_group,
        "h2o_cc_pvdz_df_energies_ha": {k: round(v, 10) for k, v in h2o_energies.items()},
        "cn_radical_spin_suppression": {
            "uhf_s2": round(float(cn_uhf.s2), 6),
            "omp2_s2": round(float(cn_omp2.s2), 6),
            "kappa_omp2_s2": round(float(cn_komp2.s2), 6),
            "omp2_energy_ha": round(float(cn_omp2.energy_total), 10),
        },
        "h2o_analytic_gradient_df_omp2": {
            "energy_ha": round(float(e_grad), 10),
            "max_trans_residual_ha_bohr": trans_err,
            "opt_energy_ha": round(float(h2o_opt.final_energy), 10),
            "opt_iterations": int(h2o_opt.iterations),
        },
        "backend_cpp_vs_numpy_de_ha": de_backend,
    }

    print("=" * 78)
    print(f" mshqc v{mshqc.__version__} — CPC Program Summary Deterministic Test Run")
    print("=" * 78)
    print(f" Platform       : {payload['platform']} (Python {payload['python']})")
    print(f" H2O Symmetry   : {sym_h2o.point_group}")
    for m_name, val in h2o_energies.items():
        print(f" H2O DF-{m_name.upper():<11}: {val:16.10f} Ha")
    print(
        f" CN <S^2>       : UHF={cn_uhf.s2:.4f} -> OMP2={cn_omp2.s2:.4f} "
        f"| k-OOMP2={cn_komp2.s2:.4f} (Ideal=0.7500)"
    )
    print(
        f" H2O Grad/Opt   : trans_err={trans_err:.2e} Ha/Bohr | "
        f"E_opt={h2o_opt.final_energy:.10f} Ha ({h2o_opt.iterations} iter)"
    )
    print(f" Backend Parity : |E_cpp - E_numpy| = {de_backend:.2e} Ha")
    print(f" Total Runtime  : {elapsed:.2f} s  [STATUS: ALL CHECKS PASSED]")
    print("=" * 78)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="mshqc CPC Program Summary deterministic test run")
    parser.add_argument("--quick", action="store_true", help="Fast wheel smoke test (< 2 s)")
    parser.add_argument("--out-json", default="", help="Optional JSON output path")
    args = parser.parse_args()

    payload = run_quick_smoke() if args.quick else run_full_cpc_test_run()
    if args.out_json.strip():
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
