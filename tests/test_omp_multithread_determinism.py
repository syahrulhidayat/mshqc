#!/usr/bin/env python3
"""
OpenMP Multi-Thread Determinism & Race-Free Regression Gate (1 vs 2 vs 4 threads).

Menjalankan seluruh kernel paralel C++20 (DF-AO, RHF/UHF JK, MO 3-indeks,
OMP2, O(N^4) LT-SOS-OMP2, OMP3, dan gradien nuklir analitik DF) pada proses anak
terisolasi untuk OMP_NUM_THREADS = 1, 2, dan 4, lalu memverifikasi paritas
deterministik lintas jumlah thread (< 1e-12 Ha energi, < 1e-11 Ha/Bohr gradien).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

WORKER_CODE = r"""
import json, numpy as np, mshqc
from mshqc import kernels as K, methods as M

h2o = mshqc.Molecule(0, 1)
h2o.add_atom("O", 0.0, 0.0, 0.1173, units="angstrom")
h2o.add_atom("H", 0.0, 0.7572, -0.4692, units="angstrom")
h2o.add_atom("H", 0.0, -0.7572, -0.4692, units="angstrom")

b = mshqc.BasisSet("cc-pVDZ", h2o)
a = mshqc.BasisSet("cc-pVDZ-RI", h2o)
ints = mshqc.IntegralEngine(h2o, b)
H = ints.compute_kinetic() + ints.compute_nuclear()
S = ints.compute_overlap()
v_nn = float(h2o.nuclear_repulsion_energy())
B_ao = K.compute_df_ao_factor(h2o, b, a, 1e-10, False, False)

scf_r = M.run_df_rhf(H, S, v_nn, B_ao, 5, energy_tol=1e-11, density_tol=1e-11)
omp2_r = M.run_df_omp_rhf(H, v_nn, B_ao, scf_r.C_alpha, 5, method_name="omp2", grad_tol=1e-8)
lt_r = M.run_df_lt_sos_omp2_rhf(H, v_nn, B_ao, scf_r.C_alpha, 5, c_os=1.3, grad_tol=1e-8)
omp3_r = M.run_df_omp_rhf(H, v_nn, B_ao, scf_r.C_alpha, 5, method_name="omp3", grad_tol=1e-8)
_, g_h2o = M.compute_df_gradient(
    h2o, method="omp2", basis_name="cc-pVDZ", reference="rhf", threshold=1e-11, orb_grad_tol=1e-9
)

oh = mshqc.Molecule(0, 2)
oh.add_atom("O", 0.0, 0.0, 0.0, units="angstrom")
oh.add_atom("H", 0.0, 0.0, 0.9697, units="angstrom")
bu, au = mshqc.BasisSet("cc-pVDZ", oh), mshqc.BasisSet("cc-pVDZ-RI", oh)
iu = mshqc.IntegralEngine(oh, bu)
Hu = iu.compute_kinetic() + iu.compute_nuclear()
Su = iu.compute_overlap()
vu = float(oh.nuclear_repulsion_energy())
Bu = K.compute_df_ao_factor(oh, bu, au, 1e-10, False, False)
scf_u = M.run_df_uhf(Hu, Su, vu, Bu, 5, 4, energy_tol=1e-11, density_tol=1e-11)
lt_u = M.run_df_lt_sos_omp2_uhf(Hu, Su, vu, Bu, scf_u.C_alpha, scf_u.C_beta, 5, 4, c_os=1.3, grad_tol=1e-7)
omp3_u = M.run_df_omp_uhf(Hu, Su, vu, Bu, scf_u.C_alpha, scf_u.C_beta, 5, 4, method_name="omp3", grad_tol=1e-7)

print(json.dumps({
    "h2o_rhf": float(scf_r.energy_total),
    "h2o_omp2": float(omp2_r.energy_total),
    "h2o_lt_sos": float(lt_r.energy_total),
    "h2o_omp3": float(omp3_r.energy_total),
    "h2o_grad": g_h2o.reshape(-1).tolist(),
    "oh_uhf": float(scf_u.energy_total),
    "oh_lt_sos": float(lt_u.energy_total),
    "oh_omp3": float(omp3_u.energy_total),
}))
"""


def _run_with_threads(n_threads: int) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(n_threads)
    env["TBLIS_NUM_THREADS"] = str(n_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["OMP_MAX_ACTIVE_LEVELS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", WORKER_CODE],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def test_openmp_multithread_determinism_1_2_4_threads() -> None:
    res = {t: _run_with_threads(t) for t in (1, 2, 4)}
    ref = res[1]
    energy_keys = ("h2o_rhf", "h2o_omp2", "h2o_lt_sos", "h2o_omp3", "oh_uhf", "oh_lt_sos", "oh_omp3")

    for t in (2, 4):
        max_de = 0.0
        for key in energy_keys:
            de = abs(res[t][key] - ref[key])
            max_de = max(max_de, de)
            assert de < 1.0e-12, f"Thread mismatch ({t}t vs 1t) on {key}: |dE|={de:.3e} Ha"
        max_dg = max(abs(a - b) for a, b in zip(res[t]["h2o_grad"], ref["h2o_grad"]))
        assert max_dg < 1.0e-11, f"Gradient thread mismatch ({t}t vs 1t): max|dg|={max_dg:.3e}"
        print(f"[OMP-DET {t}t vs 1t] max|dE|={max_de:.2e} Ha | max|dg|={max_dg:.2e} Ha/Bohr")
