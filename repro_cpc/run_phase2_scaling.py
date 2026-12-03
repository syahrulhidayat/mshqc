#!/usr/bin/env python3
"""
repro_cpc/run_phase2_scaling.py
Runner resmi Fase 2A CPC:
  1. `--mode scaling`: Deret ukuran basis sistematis 48..412 BF pada proses anak
     terisolasi (VmHWM murni per sistem), regresi eksponen scaling log-log alpha
     (t ~ N^alpha), titik potong O(N^4) LT-SOS-OMP2 vs O(N^5) DF-OMP2, dan profil
     overhead thin-core (C++20/TBLIS vs Python orchestration).
  2. `--mode head2head-mshqc`, `--mode head2head-psi4`, `--mode head2head-pyscf`,
     dan `--mode compare-h2h`: Perbandingan apple-to-apple waktu, Peak RSS, dan
     paritas energi |dE| pada CPU runner yang sama (C4H6 86 BF, C6H6 114 BF, C10H8 180 BF).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
try:
    import resource
except ImportError:
    resource = None
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Koordinat standar (Angstrom) untuk deret hidrokarbon tak jenuh & PAH sistematis
MOLECULES: Dict[str, List[Tuple[str, float, float, float]]] = {
    "C2H4": [
        ("C", 0.0000, 0.0000,  0.6695), ("C", 0.0000, 0.0000, -0.6695),
        ("H", 0.0000,  0.9289,  1.2321), ("H", 0.0000, -0.9289,  1.2321),
        ("H", 0.0000,  0.9289, -1.2321), ("H", 0.0000, -0.9289, -1.2321),
    ],
    "C4H6": [
        ("C", -1.8420, -0.3280, 0.0), ("C", -0.6060,  0.1720, 0.0),
        ("C",  0.6060, -0.1720, 0.0), ("C",  1.8420,  0.3280, 0.0),
        ("H", -2.7220,  0.3030, 0.0), ("H", -1.9950, -1.4020, 0.0),
        ("H", -0.4940,  1.2530, 0.0), ("H",  0.4940, -1.2530, 0.0),
        ("H",  2.7220, -0.3030, 0.0), ("H",  1.9950,  1.4020, 0.0),
    ],
    "C6H6": [
        ("C",  1.3960,  0.0000, 0.0), ("C",  0.6980,  1.2090, 0.0),
        ("C", -0.6980,  1.2090, 0.0), ("C", -1.3960,  0.0000, 0.0),
        ("C", -0.6980, -1.2090, 0.0), ("C",  0.6980, -1.2090, 0.0),
        ("H",  2.4820,  0.0000, 0.0), ("H",  1.2410,  2.1495, 0.0),
        ("H", -1.2410,  2.1495, 0.0), ("H", -2.4820,  0.0000, 0.0),
        ("H", -1.2410, -2.1495, 0.0), ("H",  1.2410, -2.1495, 0.0),
    ],
    "C10H8": [
        ("C",  0.0000,  0.7100, 0.0), ("C",  0.0000, -0.7100, 0.0),
        ("C",  1.2430,  1.4040, 0.0), ("C",  2.4310,  0.7080, 0.0),
        ("C",  2.4310, -0.7080, 0.0), ("C",  1.2430, -1.4040, 0.0),
        ("C", -1.2430,  1.4040, 0.0), ("C", -2.4310,  0.7080, 0.0),
        ("C", -2.4310, -0.7080, 0.0), ("C", -1.2430, -1.4040, 0.0),
        ("H",  1.2450,  2.4900, 0.0), ("H",  3.3740,  1.2460, 0.0),
        ("H",  3.3740, -1.2460, 0.0), ("H",  1.2450, -2.4900, 0.0),
        ("H", -1.2450,  2.4900, 0.0), ("H", -3.3740,  1.2460, 0.0),
        ("H", -3.3740, -1.2460, 0.0), ("H", -1.2450, -2.4900, 0.0),
    ],
    "C14H10": [
        ("C",  0.0000,  1.4050, 0.0), ("C",  0.0000, -1.4050, 0.0),
        ("C",  1.2200,  0.7150, 0.0), ("C",  1.2200, -0.7150, 0.0),
        ("C", -1.2200,  0.7150, 0.0), ("C", -1.2200, -0.7150, 0.0),
        ("C",  2.4650,  1.4050, 0.0), ("C",  2.4650, -1.4050, 0.0),
        ("C",  3.6550,  0.7100, 0.0), ("C",  3.6550, -0.7100, 0.0),
        ("C", -2.4650,  1.4050, 0.0), ("C", -2.4650, -1.4050, 0.0),
        ("C", -3.6550,  0.7100, 0.0), ("C", -3.6550, -0.7100, 0.0),
        ("H",  0.0000,  2.4900, 0.0), ("H",  0.0000, -2.4900, 0.0),
        ("H",  2.4650,  2.4900, 0.0), ("H",  2.4650, -2.4900, 0.0),
        ("H",  4.6000,  1.2500, 0.0), ("H",  4.6000, -1.2500, 0.0),
        ("H", -2.4650,  2.4900, 0.0), ("H", -2.4650, -2.4900, 0.0),
        ("H", -4.6000,  1.2500, 0.0), ("H", -4.6000, -1.2500, 0.0),
    ],
}

# (case_id, mol_key, basis, freeze_core)
SCALING_CASES = [
    ("C2H4_DZ",   "C2H4",   "cc-pVDZ", True),
    ("C4H6_DZ",   "C4H6",   "cc-pVDZ", True),
    ("C6H6_DZ",   "C6H6",   "cc-pVDZ", True),
    ("C10H8_DZ",  "C10H8",  "cc-pVDZ", True),
    ("C14H10_DZ", "C14H10", "cc-pVDZ", True),
    ("C6H6_TZ",   "C6H6",   "cc-pVTZ", True),
    ("C10H8_TZ",  "C10H8",  "cc-pVTZ", True),
]

H2H_CASES = [
    ("C4H6_DZ", "C4H6", "cc-pVDZ", False, True),
    ("C6H6_DZ", "C6H6", "cc-pVDZ", False, True),
    ("C10H8_DZ", "C10H8", "cc-pVDZ", False, False),
]


def _win_rss_mb() -> Tuple[float, float]:
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    hproc = ctypes.windll.kernel32.GetCurrentProcess()
    if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
        return (
            float(counters.WorkingSetSize) / (1024.0 * 1024.0),
            float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0),
        )
    return 0.0, 0.0


def _peak_rss_mb() -> float:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            pass
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    if sys.platform == "win32":
        return _win_rss_mb()[1]
    return 0.0


def _current_rss_mb() -> float:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            pass
    if sys.platform == "win32":
        return _win_rss_mb()[0]
    return _peak_rss_mb()


def _cpu_model_name() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _atoms_to_xyz_str(atoms: List[Tuple[str, float, float, float]]) -> str:
    return "\n".join(f"{sym} {x:.6f} {y:.6f} {z:.6f}" for sym, x, y, z in atoms)


def _fit_log_log_exponent(nbfs: List[int], times: List[Optional[float]], min_nbf: int = 80) -> Optional[float]:
    xs, ys = [], []
    for n, t in zip(nbfs, times):
        if n >= min_nbf and t is not None and t > 0.05:
            xs.append(math.log(float(n)))
            ys.append(math.log(float(t)))
    if len(xs) < 2:
        return None
    slope, _ = np.polyfit(np.array(xs), np.array(ys), 1)
    return round(float(slope), 2)


class _TimingKernelProxy:
    """Proxy non-invasif di atas C++20 kernels untuk memisahkan waktu C++ vs Python."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.cpp_seconds: float = 0.0
        self.call_count: int = 0

    def reset(self) -> None:
        self.cpp_seconds = 0.0
        self.call_count = 0

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return attr(*args, **kwargs)
            finally:
                self.cpp_seconds += time.perf_counter() - t0
                self.call_count += 1

        return wrapped


def _worker_mshqc_case(
    case_id: str,
    mol_key: str,
    basis: str,
    freeze_core: bool,
    do_omp3: bool,
    profile_overhead: bool = False,
    run_mp2: bool = False,
    method_only: str = "all",
) -> dict:
    import mshqc
    from mshqc.backends import get_backend, register_backend, use_backend

    rss_baseline = _current_rss_mb()
    atoms = MOLECULES[mol_key]

    t_setup0 = time.perf_counter()
    calc = mshqc.MSHQCCalculator(
        atoms,
        basis_name=basis,
        eri_method="df",
        charge=0,
        multiplicity=1,
        units="angstrom",
        threshold=1e-9,
        freeze_core=freeze_core,
    )
    nbf = int(calc.basis.n_basis_functions())
    n_occ_act = int(calc.n_alpha - calc.n_frozen)
    n_vir = int(nbf - calc.n_alpha)
    _ = calc._get_h_core()
    _ = calc._get_s_ovlp()
    _ = calc._get_ao_3index_factor(None)
    t_df_setup = time.perf_counter() - t_setup0

    proxy = _TimingKernelProxy(get_backend("cpp"))
    if profile_overhead:
        register_backend("cpp_profiled", proxy)

    def _run_method(fn):
        if not profile_overhead:
            t0 = time.perf_counter()
            res = fn()
            return res, time.perf_counter() - t0, None
        proxy.reset()
        with use_backend("cpp_profiled"):
            t0 = time.perf_counter()
            res = fn()
            dt = time.perf_counter() - t0
            return res, dt, proxy.cpp_seconds

    scf_r, t_rhf, cpp_rhf = _run_method(lambda: calc.run_scf())

    if method_only == "mp2":
        mp2_r, t_mp2, _ = _run_method(lambda: calc.run_mp2(scf_r))
        peak_mb = _peak_rss_mb()
        return {
            "mshqc_version": str(mshqc.__version__),
            "case_id": case_id,
            "method_only": "mp2",
            "nbf": nbf,
            "e_rhf": float(scf_r.energy_total),
            "t_rhf": round(t_rhf, 4),
            "e_mp2": float(mp2_r.energy_total),
            "t_mp2": round(t_mp2, 4),
            "peak_rss_mb": round(peak_mb, 2),
            "net_working_ram_mb": round(max(0.0, peak_mb - rss_baseline), 2),
        }

    if method_only in ("omp2", "lt_sos"):
        if method_only == "omp2":
            res_m, t_m, _ = _run_method(lambda: calc.run_omp2(scf_r, grad_thresh=1e-5, max_iter=60))
        else:
            res_m, t_m, _ = _run_method(lambda: calc.run_lt_sos_omp2(scf_r, grad_thresh=1e-5, max_iter=60))
        peak_mb = _peak_rss_mb()
        return {
            "mshqc_version": str(mshqc.__version__),
            "case_id": case_id,
            "method_only": method_only,
            "nbf": nbf,
            "energy_ha": float(res_m.energy_total),
            "wall_s": round(t_m, 4),
            "peak_rss_mb": round(peak_mb, 2),
            "net_working_ram_mb": round(max(0.0, peak_mb - rss_baseline), 2),
        }

    mp2_r, t_mp2, e_mp2 = None, None, None
    if run_mp2:
        mp2_r, t_mp2, _ = _run_method(lambda: calc.run_mp2(scf_r))
        e_mp2 = float(mp2_r.energy_total)

    omp2_r, t_omp2, cpp_omp2 = _run_method(lambda: calc.run_omp2(scf_r, grad_thresh=1e-5, max_iter=60))
    lt_r, t_lt, cpp_lt = _run_method(lambda: calc.run_lt_sos_omp2(scf_r, grad_thresh=1e-5, max_iter=60))

    e_omp3, t_omp3, cpp_omp3, it_omp3 = None, None, None, None
    if do_omp3:
        omp3_r, t_omp3, cpp_omp3 = _run_method(lambda: calc.run_omp3(scf_r, grad_thresh=1e-5, max_iter=60))
        e_omp3 = float(omp3_r.energy_total)
        it_omp3 = int(omp3_r.iterations)

    peak_mb = _peak_rss_mb()
    rec = {
        "mshqc_version": str(mshqc.__version__),
        "case_id": case_id,
        "mol": mol_key,
        "basis": basis,
        "nbf": nbf,
        "n_frozen": int(calc.n_frozen),
        "n_occ_act": n_occ_act,
        "n_vir": n_vir,
        "t_df_setup": round(t_df_setup, 4),
        "e_rhf": float(scf_r.energy_total),
        "t_rhf": round(t_rhf, 4),
        "e_mp2": e_mp2,
        "t_mp2": round(t_mp2, 4) if t_mp2 is not None else None,
        "e_omp2": float(omp2_r.energy_total),
        "t_omp2": round(t_omp2, 4),
        "iter_omp2": int(omp2_r.iterations),
        "e_lt_sos": float(lt_r.energy_total),
        "t_lt_sos": round(t_lt, 4),
        "iter_lt_sos": int(lt_r.iterations),
        "e_omp3": e_omp3,
        "t_omp3": round(t_omp3, 4) if t_omp3 is not None else None,
        "iter_omp3": it_omp3,
        "peak_rss_mb": round(peak_mb, 2),
        "net_working_ram_mb": round(max(0.0, peak_mb - rss_baseline), 2),
    }
    if profile_overhead:
        rec["overhead_profile"] = {
            "rhf_cpp_pct": round(100.0 * (cpp_rhf or 0.0) / max(t_rhf, 1e-9), 1),
            "omp2_cpp_pct": round(100.0 * (cpp_omp2 or 0.0) / max(t_omp2, 1e-9), 1),
            "lt_sos_cpp_pct": round(100.0 * (cpp_lt or 0.0) / max(t_lt, 1e-9), 1),
            "omp3_cpp_pct": round(100.0 * (cpp_omp3 or 0.0) / max(t_omp3, 1e-9), 1) if t_omp3 else None,
            "df_setup_s": round(t_df_setup, 4),
        }
    return rec


def _worker_psi4_case(case_id: str, mol_key: str, basis: str, freeze_core: bool, do_omp3: bool) -> dict:
    import psi4

    rss_baseline = _current_rss_mb()
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.set_output_file("NUL" if os.name == "nt" else "/dev/null", False)
    psi4.set_memory("4 GB")
    psi4.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    mol = psi4.geometry(
        f"0 1\n{_atoms_to_xyz_str(MOLECULES[mol_key])}\nunits angstrom\nsymmetry c1\nno_reorient\nno_com\n"
    )
    aux = f"{basis.lower()}-ri"
    base_opts = {
        "basis": basis.lower(),
        "reference": "rhf",
        "df_basis_scf": aux,
        "df_basis_mp2": aux,
        "df_basis_cc": aux,
        "scf_type": "df",
        "mp2_type": "df",
        "mp_type": "df",
        "cc_type": "df",
        "puream": True,
        "freeze_core": "true" if freeze_core else "false",
        "e_convergence": 1e-9,
        "d_convergence": 1e-9,
        "r_convergence": 1e-6,
        "rms_mograd_convergence": 1e-5,
        "max_mograd_convergence": 1e-4,
        "maxiter": 200,
        "mo_maxiter": 60,
        "cachelevel": 2,
        "read_scf_3index": False,
    }
    psi4.set_options(base_opts)

    t0 = time.perf_counter()
    e_rhf, wfn = psi4.energy("scf", molecule=mol, return_wfn=True)
    t_rhf = time.perf_counter() - t0
    nbf = int(wfn.basisset().nbf())

    snap = {
        "e": float(wfn.energy()),
        "Ca": wfn.Ca().clone(),
        "Da": wfn.Da().clone(),
        "Fa": wfn.Fa().clone(),
        "ea": wfn.epsilon_a().clone(),
    }

    def _restore() -> None:
        wfn.set_energy(snap["e"])
        wfn.Ca().copy(snap["Ca"])
        wfn.Da().copy(snap["Da"])
        wfn.Fa().copy(snap["Fa"])
        wfn.epsilon_a().copy(snap["ea"])

    def _run_dfocc(method_name: str) -> Tuple[float, float]:
        psi4.core.clean()
        _restore()
        psi4.set_options(base_opts)
        psi4.set_options({"scf_type": "pk", "read_scf_3index": False})
        try:
            ts = time.perf_counter()
            val = float(psi4.energy(method_name, ref_wfn=wfn, molecule=mol))
            return val, time.perf_counter() - ts
        except Exception:
            psi4.core.clean()
            _restore()
            psi4.set_options(base_opts)
            psi4.set_options({"scf_type": "pk", "read_scf_3index": False, "hess_type": "approx_diag"})
            ts = time.perf_counter()
            val = float(psi4.energy(method_name, ref_wfn=wfn, molecule=mol))
            return val, time.perf_counter() - ts

    e_omp2, t_omp2 = _run_dfocc("omp2")

    e_omp3, t_omp3 = None, None
    if do_omp3:
        e_omp3, t_omp3 = _run_dfocc("omp3")

    peak_mb = _peak_rss_mb()
    psi4.core.clean()
    return {
        "psi4_version": str(getattr(psi4, "__version__", "unknown")),
        "case_id": case_id,
        "mol": mol_key,
        "basis": basis,
        "nbf": nbf,
        "e_rhf": float(e_rhf),
        "t_rhf": round(t_rhf, 4),
        "e_omp2": float(e_omp2),
        "t_omp2": round(t_omp2, 4),
        "e_omp3": float(e_omp3) if e_omp3 is not None else None,
        "t_omp3": round(t_omp3, 4) if t_omp3 is not None else None,
        "peak_rss_mb": round(peak_mb, 2),
        "net_working_ram_mb": round(max(0.0, peak_mb - rss_baseline), 2),
    }


def _worker_pyscf_case(case_id: str, mol_key: str, basis: str, freeze_core: bool) -> dict:
    import pyscf
    from pyscf import gto, scf
    from pyscf.mp import dfmp2

    rss_baseline = _current_rss_mb()
    mol = gto.M(
        atom=_atoms_to_xyz_str(MOLECULES[mol_key]),
        basis=basis,
        unit="Angstrom",
        charge=0,
        spin=0,
        cart=False,
        verbose=0,
    )
    nbf = int(mol.nao_nr())
    aux = f"{basis}-ri"
    nf = sum(1 for sym, *_ in MOLECULES[mol_key] if sym != "H") if freeze_core else 0

    t0 = time.perf_counter()
    mf = scf.RHF(mol).density_fit(auxbasis=aux)
    mf.conv_tol = 1e-9
    e_rhf = float(mf.kernel())
    t_rhf = time.perf_counter() - t0

    t0 = time.perf_counter()
    mymp = dfmp2.DFMP2(mf, frozen=(nf if nf > 0 else None))
    e_corr, _ = mymp.kernel()
    e_mp2 = e_rhf + float(e_corr)
    t_mp2 = time.perf_counter() - t0

    peak_mb = _peak_rss_mb()
    return {
        "pyscf_version": str(getattr(pyscf, "__version__", "unknown")),
        "case_id": case_id,
        "mol": mol_key,
        "basis": basis,
        "nbf": nbf,
        "n_frozen": nf,
        "e_rhf": e_rhf,
        "t_rhf": round(t_rhf, 4),
        "e_mp2": e_mp2,
        "t_mp2": round(t_mp2, 4),
        "peak_rss_mb": round(peak_mb, 2),
        "net_working_ram_mb": round(max(0.0, peak_mb - rss_baseline), 2),
    }


def _spawn_worker(args_list: List[str]) -> dict:
    cmd = [sys.executable, __file__, *args_list]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_msg = (
            f"Worker gagal (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"--- WORKER STDOUT (tail) ---\n{proc.stdout[-2500:]}\n"
            f"--- WORKER STDERR (tail) ---\n{proc.stderr[-2500:]}"
        )
        print(err_msg, file=sys.stderr, flush=True)
        raise RuntimeError(err_msg)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Worker tidak menghasilkan JSON stdout: {' '.join(cmd)}")
    return json.loads(lines[-1])


def _run_scaling_mode(max_omp3_nbf: int, include_412bf: bool, out_json: Path, out_md: Path) -> None:
    rows: List[dict] = []
    mem_iso_rows: List[dict] = []
    for case_id, mol_key, basis, fc in SCALING_CASES:
        if case_id == "C10H8_TZ" and not include_412bf:
            continue
        est_nbf = {"C2H4_DZ": 48, "C4H6_DZ": 86, "C6H6_DZ": 114, "C10H8_DZ": 180, "C14H10_DZ": 246, "C6H6_TZ": 264, "C10H8_TZ": 412}[case_id]
        do_omp3 = est_nbf <= max_omp3_nbf
        do_prof = case_id in ("C6H6_DZ", "C10H8_DZ", "C6H6_TZ")
        cmd = [
            "--mode", "worker-mshqc",
            "--case-id", case_id,
            "--mol-key", mol_key,
            "--basis", basis,
            "--freeze-core" if fc else "--no-freeze-core",
            "--do-omp3" if do_omp3 else "--no-omp3",
        ]
        if do_prof:
            cmd.append("--profile-overhead")
        rec = _spawn_worker(cmd)
        rows.append(rec)
        print(
            f"[SCALING {case_id:9s}] Nbf={rec['nbf']:3d} | RHF={rec['t_rhf']:6.2f}s | "
            f"OMP2={rec['t_omp2']:6.2f}s | LT-SOS={rec['t_lt_sos']:6.2f}s | "
            f"OMP3={str(rec['t_omp3']) + 's' if rec['t_omp3'] is not None else 'skip':>8s} | "
            f"PeakRSS={rec['peak_rss_mb']:6.1f} MB",
            flush=True,
        )
        if case_id in ("C6H6_TZ", "C10H8_TZ"):
            iso_omp2 = _spawn_worker([
                "--mode", "worker-mshqc", "--case-id", case_id, "--mol-key", mol_key,
                "--basis", basis, "--freeze-core" if fc else "--no-freeze-core",
                "--no-omp3", "--method-only", "omp2",
            ])
            iso_lt = _spawn_worker([
                "--mode", "worker-mshqc", "--case-id", case_id, "--mol-key", mol_key,
                "--basis", basis, "--freeze-core" if fc else "--no-freeze-core",
                "--no-omp3", "--method-only", "lt_sos",
            ])
            ratio_ram = iso_omp2["peak_rss_mb"] / max(iso_lt["peak_rss_mb"], 1e-3)
            mem_iso_rows.append({
                "case_id": case_id,
                "nbf": rec["nbf"],
                "peak_rss_omp2_mb": iso_omp2["peak_rss_mb"],
                "peak_rss_lt_sos_mb": iso_lt["peak_rss_mb"],
                "memory_reduction_x": round(ratio_ram, 2),
            })

    ver = rows[0].get("mshqc_version", "2.0.0") if rows else "2.0.0"
    nbfs = [r["nbf"] for r in rows]
    dz_rows = [r for r in rows if r["basis"] == "cc-pVDZ"]
    dz_nbfs = [r["nbf"] for r in dz_rows]
    slopes_dz = {
        "df_rhf_alpha": _fit_log_log_exponent(dz_nbfs, [r["t_rhf"] for r in dz_rows]),
        "df_omp2_alpha": _fit_log_log_exponent(dz_nbfs, [r["t_omp2"] for r in dz_rows]),
        "lt_sos_omp2_alpha": _fit_log_log_exponent(dz_nbfs, [r["t_lt_sos"] for r in dz_rows]),
        "df_omp3_alpha": _fit_log_log_exponent(dz_nbfs, [r["t_omp3"] for r in dz_rows], min_nbf=48),
    }
    slopes_all = {
        "df_rhf_alpha": _fit_log_log_exponent(nbfs, [r["t_rhf"] for r in rows]),
        "df_omp2_alpha": _fit_log_log_exponent(nbfs, [r["t_omp2"] for r in rows]),
        "lt_sos_omp2_alpha": _fit_log_log_exponent(nbfs, [r["t_lt_sos"] for r in rows]),
        "df_omp3_alpha": _fit_log_log_exponent(nbfs, [r["t_omp3"] for r in rows], min_nbf=48),
    }

    md = [
        f"### Phase 2A — mshqc v{ver} Systematic CPU Scaling & Thin-Core Overhead (Isolated Peak RSS)",
        f"- **Host:** `{platform.platform()}` | **OMP_NUM_THREADS:** `{os.environ.get('OMP_NUM_THREADS', '4')}`",
        f"- **Homologous `cc-pVDZ` Exponents ($86\\text{{--}}246\\ \\text{{BF}}$, $t \\propto N^\\alpha$):** "
        f"RHF=`{slopes_dz['df_rhf_alpha']}`, DF-OMP2=`{slopes_dz['df_omp2_alpha']}`, "
        f"LT-SOS-OMP2=`{slopes_dz['lt_sos_omp2_alpha']}`, DF-OMP3=`{slopes_dz['df_omp3_alpha']}`",
        f"- **Combined DZ+TZ Exponents:** RHF=`{slopes_all['df_rhf_alpha']}`, DF-OMP2=`{slopes_all['df_omp2_alpha']}`, LT-SOS-OMP2=`{slopes_all['lt_sos_omp2_alpha']}`",
        "",
        "| Case | Basis | Nbf | (O_act, V) | t_DF_setup (s) | t_RHF (s) | t_OMP2 (s) | t_LT-SOS (s) | Ratio LT/OMP2 | t_OMP3 (s) | Peak RSS (MB) | Net RAM (MB) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        o3_s = f"{r['t_omp3']:.2f}" if r["t_omp3"] is not None else "skip"
        ratio_lt = r["t_lt_sos"] / max(r["t_omp2"], 1e-6)
        md.append(
            f"| {r['case_id']} | {r['basis']} | {r['nbf']} | ({r['n_occ_act']},{r['n_vir']}) | "
            f"{r['t_df_setup']:.2f} | {r['t_rhf']:.2f} | {r['t_omp2']:.2f} | {r['t_lt_sos']:.2f} | "
            f"{ratio_lt:.2f}x | {o3_s} | {r['peak_rss_mb']:.1f} | {r['net_working_ram_mb']:.1f} |"
        )

    if mem_iso_rows:
        md += [
            "",
            "#### Isolated Per-Method Peak RSS: Zero-$T_2$ `LT-SOS-OMP2` vs 4D-$T_2$ `DF-OMP2`",
            "| Case | Nbf | Peak RSS DF-OMP2 (MB) | Peak RSS LT-SOS-OMP2 (MB) | Memory Reduction |",
            "|---|---:|---:|---:|---:|",
        ]
        for mr in mem_iso_rows:
            md.append(
                f"| {mr['case_id']} | {mr['nbf']} | {mr['peak_rss_omp2_mb']:.1f} | "
                f"{mr['peak_rss_lt_sos_mb']:.1f} | {mr['memory_reduction_x']:.2f}x |"
            )

    prof_rows = [r for r in rows if "overhead_profile" in r]
    if prof_rows:
        md += [
            "",
            "#### Thin-Core C++20/TBLIS Kernel Share vs Python Orchestration",
            "| Case | Nbf | RHF C++20 (%) | OMP2 C++20 (%) | LT-SOS C++20 (%) | OMP3 C++20 (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in prof_rows:
            p = r["overhead_profile"]
            o3p = f"{p['omp3_cpp_pct']:.1f}%" if p["omp3_cpp_pct"] is not None else "-"
            md.append(
                f"| {r['case_id']} | {r['nbf']} | {p['rhf_cpp_pct']:.1f}% | "
                f"{p['omp2_cpp_pct']:.1f}% | {p['lt_sos_cpp_pct']:.1f}% | {o3p} |"
            )

    md_text = "\n".join(md) + "\n"
    payload = {
        "mshqc_version": ver,
        "platform": platform.platform(),
        "cpu_model": _cpu_model_name(),
        "omp_threads": int(os.environ.get("OMP_NUM_THREADS", "4")),
        "homologous_dz_scaling_exponents": slopes_dz,
        "empirical_scaling_exponents": slopes_all,
        "isolated_zero_t2_memory": mem_iso_rows,
        "cases": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


def _run_h2h_engine(engine: str, out_json: Path) -> None:
    rows = []
    for case_id, mol_key, basis, fc, do_omp3 in H2H_CASES:
        fc_flag = "--freeze-core" if fc else "--no-freeze-core"
        if engine == "mshqc":
            cmd = [
                "--mode", "worker-mshqc", "--case-id", case_id, "--mol-key", mol_key,
                "--basis", basis, fc_flag, "--run-mp2",
                "--do-omp3" if do_omp3 else "--no-omp3",
            ]
            rec = _spawn_worker(cmd)
            mp2_iso = _spawn_worker([
                "--mode", "worker-mshqc", "--case-id", case_id, "--mol-key", mol_key,
                "--basis", basis, fc_flag, "--no-omp3", "--method-only", "mp2",
            ])
            rec["peak_rss_rhf_mp2_mb"] = mp2_iso["peak_rss_mb"]
        elif engine == "psi4":
            cmd = [
                "--mode", "worker-psi4", "--case-id", case_id, "--mol-key", mol_key,
                "--basis", basis, fc_flag,
                "--do-omp3" if do_omp3 else "--no-omp3",
            ]
            rec = _spawn_worker(cmd)
        else:
            cmd = [
                "--mode", "worker-pyscf", "--case-id", case_id, "--mol-key", mol_key,
                "--basis", basis, fc_flag,
            ]
            rec = _spawn_worker(cmd)
        rows.append(rec)
        print(
            f"[H2H {engine:6s} {case_id}] Nbf={rec['nbf']} | t_RHF={rec['t_rhf']:.2f}s | PeakRSS={rec['peak_rss_mb']:.1f} MB",
            flush=True,
        )
    out_json.write_text(json.dumps({"engine": engine, "cases": rows}, indent=2) + "\n", encoding="utf-8")


def _compare_h2h(mshqc_p: Path, psi4_p: Path, pyscf_p: Path, out_json: Path, out_md: Path) -> None:
    m_cases = json.loads(mshqc_p.read_text())["cases"]
    ver = m_cases[0].get("mshqc_version", "2.0.0") if m_cases else "2.0.0"
    m_map = {r["case_id"]: r for r in m_cases}
    p_map = {r["case_id"]: r for r in json.loads(psi4_p.read_text())["cases"]} if psi4_p.exists() else {}
    y_map = {r["case_id"]: r for r in json.loads(pyscf_p.read_text())["cases"]} if pyscf_p.exists() else {}

    md = [
        "### Phase 2A — Head-to-Head Medium-Scale Comparison (Same Runner CPU, Isolated Peak RSS)",
        "",
        f"#### 1. `mshqc` v{ver} vs `Psi4` (`dfocc`, `cc-pVDZ` / `cc-pVDZ-RI`, All-Electron)",
        "| Case | Nbf | |dE_OMP2| (uHa) | t_OMP2 mshqc/Psi4 (s) | Speedup OMP2 | |dE_OMP3| (uHa) | t_OMP3 mshqc/Psi4 (s) | Speedup OMP3 | Peak RSS mshqc/Psi4 (MB) |",
        "|---|---:|---:|---|---:|---:|---|---:|---|",
    ]
    psi4_rows = []
    for cid, m in m_map.items():
        p = p_map.get(cid)
        if not p:
            continue
        de_o2 = abs(m["e_omp2"] - p["e_omp2"]) * 1e6
        sp_o2 = p["t_omp2"] / max(m["t_omp2"], 1e-6)
        if m.get("e_omp3") is not None and p.get("e_omp3") is not None:
            de_o3 = abs(m["e_omp3"] - p["e_omp3"]) * 1e6
            sp_o3 = p["t_omp3"] / max(m["t_omp3"], 1e-6)
            o3_de_s, o3_t_s, o3_sp_s = f"{de_o3:.2f}", f"{m['t_omp3']:.2f} / {p['t_omp3']:.2f}", f"{sp_o3:.2f}x"
        else:
            de_o3, sp_o3 = None, None
            o3_de_s, o3_t_s, o3_sp_s = "-", "skip", "-"

        md.append(
            f"| {cid} | {m['nbf']} | {de_o2:.2f} | {m['t_omp2']:.2f} / {p['t_omp2']:.2f} | {sp_o2:.2f}x | "
            f"{o3_de_s} | {o3_t_s} | {o3_sp_s} | {m['peak_rss_mb']:.1f} / {p['peak_rss_mb']:.1f} |"
        )
        psi4_rows.append({
            "case_id": cid, "nbf": m["nbf"],
            "de_omp2_uha": round(de_o2, 4), "t_omp2_mshqc": m["t_omp2"], "t_omp2_psi4": p["t_omp2"],
            "speedup_omp2_vs_psi4": round(sp_o2, 2),
            "de_omp3_uha": round(de_o3, 4) if de_o3 is not None else None,
            "t_omp3_mshqc": m.get("t_omp3"), "t_omp3_psi4": p.get("t_omp3"),
            "speedup_omp3_vs_psi4": round(sp_o3, 2) if sp_o3 is not None else None,
            "rss_mshqc_mb": m["peak_rss_mb"], "rss_psi4_mb": p["peak_rss_mb"],
        })

    pyscf_rows = []
    if y_map:
        md += [
            "",
            f"#### 2. `mshqc` v{ver} vs `PySCF` (`DF-RHF` & `DF-MP2`, `cc-pVDZ` / `cc-pVDZ-RI`, All-Electron, Isolated RHF+MP2 RSS)",
            "| Case | Nbf | |dE_RHF| (uHa) | |dE_MP2| (uHa) | t_RHF mshqc/PySCF (s) | t_MP2 mshqc/PySCF (s) | Peak RSS RHF+MP2 mshqc/PySCF (MB) |",
            "|---|---:|---:|---:|---|---|---|",
        ]
        for cid, m in m_map.items():
            y = y_map.get(cid)
            if not y or m.get("e_mp2") is None:
                continue
            de_rhf = abs(m["e_rhf"] - y["e_rhf"]) * 1e6
            de_mp2 = abs(m["e_mp2"] - y["e_mp2"]) * 1e6
            rss_m_mp2 = float(m.get("peak_rss_rhf_mp2_mb", m["peak_rss_mb"]))
            md.append(
                f"| {cid} | {m['nbf']} | {de_rhf:.2f} | {de_mp2:.2f} | "
                f"{m['t_rhf']:.2f} / {y['t_rhf']:.2f} | {m['t_mp2']:.2f} / {y['t_mp2']:.2f} | "
                f"{rss_m_mp2:.1f} / {y['peak_rss_mb']:.1f} |"
            )
            pyscf_rows.append({
                "case_id": cid, "nbf": m["nbf"],
                "de_rhf_uha": round(de_rhf, 4), "de_mp2_uha": round(de_mp2, 4),
                "t_rhf_mshqc": m["t_rhf"], "t_rhf_pyscf": y["t_rhf"],
                "t_mp2_mshqc": m["t_mp2"], "t_mp2_pyscf": y["t_mp2"],
                "rss_rhf_mp2_mshqc_mb": rss_m_mp2, "rss_pyscf_mb": y["peak_rss_mb"],
            })

    md_text = "\n".join(md) + "\n"
    out_json.write_text(
        json.dumps({
            "mshqc_version": ver,
            "cpu_model": _cpu_model_name(),
            "psi4_version": next((r.get("psi4_version") for r in p_map.values() if r.get("psi4_version")), "unknown"),
            "pyscf_version": next((r.get("pyscf_version") for r in y_map.values() if r.get("pyscf_version")), "unknown"),
            "psi4_comparison": psi4_rows,
            "pyscf_comparison": pyscf_rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPC Phase 2A Scaling & Head-to-Head Benchmark Runner")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "scaling", "head2head-mshqc", "head2head-psi4", "head2head-pyscf",
            "compare-h2h", "worker-mshqc", "worker-psi4", "worker-pyscf",
        ],
    )
    parser.add_argument("--max-omp3-nbf", type=int, default=190)
    parser.add_argument("--no-412bf", action="store_true")
    parser.add_argument("--out-json", default="phase2_scaling.json")
    parser.add_argument("--out-md", default="phase2_scaling.md")
    parser.add_argument("--mshqc-json", default="h2h_mshqc.json")
    parser.add_argument("--psi4-json", default="h2h_psi4.json")
    parser.add_argument("--pyscf-json", default="h2h_pyscf.json")
    parser.add_argument("--case-id", default="")
    parser.add_argument("--mol-key", default="")
    parser.add_argument("--basis", default="cc-pVDZ")
    parser.add_argument("--freeze-core", action="store_true")
    parser.add_argument("--no-freeze-core", action="store_true")
    parser.add_argument("--do-omp3", action="store_true")
    parser.add_argument("--no-omp3", action="store_true")
    parser.add_argument("--profile-overhead", action="store_true")
    parser.add_argument("--run-mp2", action="store_true")
    parser.add_argument("--method-only", choices=["all", "mp2", "omp2", "lt_sos"], default="all")
    args = parser.parse_args()

    if args.mode == "worker-mshqc":
        rec = _worker_mshqc_case(
            args.case_id, args.mol_key, args.basis,
            freeze_core=args.freeze_core and not args.no_freeze_core,
            do_omp3=args.do_omp3 and not args.no_omp3,
            profile_overhead=args.profile_overhead,
            run_mp2=args.run_mp2,
            method_only=args.method_only,
        )
        print(json.dumps(rec))
    elif args.mode == "worker-psi4":
        rec = _worker_psi4_case(
            args.case_id, args.mol_key, args.basis,
            freeze_core=args.freeze_core and not args.no_freeze_core,
            do_omp3=args.do_omp3 and not args.no_omp3,
        )
        print(json.dumps(rec))
    elif args.mode == "worker-pyscf":
        rec = _worker_pyscf_case(
            args.case_id, args.mol_key, args.basis,
            freeze_core=args.freeze_core and not args.no_freeze_core,
        )
        print(json.dumps(rec))
    elif args.mode == "scaling":
        _run_scaling_mode(args.max_omp3_nbf, not args.no_412bf, Path(args.out_json), Path(args.out_md))
    elif args.mode == "head2head-mshqc":
        _run_h2h_engine("mshqc", Path(args.out_json))
    elif args.mode == "head2head-psi4":
        _run_h2h_engine("psi4", Path(args.out_json))
    elif args.mode == "head2head-pyscf":
        _run_h2h_engine("pyscf", Path(args.out_json))
    elif args.mode == "compare-h2h":
        _compare_h2h(Path(args.mshqc_json), Path(args.psi4_json), Path(args.pyscf_json), Path(args.out_json), Path(args.out_md))


if __name__ == "__main__":
    main()
