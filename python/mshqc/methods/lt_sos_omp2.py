# Copyright 2026 Muhamad Syahrul Hidayat
# Licensed under the Apache License, Version 2.0
"""
O(N^4) Zero-T2 Laplace-Transformed SOS-OMP2 (RHF & UHF, all-electron & frozen-core).
Kuadratur NNLS sparse dengan caching adaptif + kontraksi paralel OpenMP C++20 `mshqc.kernels`.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple
import numpy as np
from scipy.optimize import lsq_linear, nnls

from ..backends import active_kernels as K  
from .kappa_omp2 import _assemble_subspace_1rdm
from .omp_hybrid import HybridOMPResult, optimize_orbitals_rhf, optimize_orbitals_uhf


def _laplace_rel_err(
    A_val: np.ndarray,
    A_der: np.ndarray,
    der_w: float,
    alpha: np.ndarray,
) -> Tuple[float, float]:
    if alpha.size != A_val.shape[1] or not np.all(np.isfinite(alpha)):
        return float("inf"), float("inf")
    if np.any(alpha < -1.0e-12):
        return float("inf"), float("inf")
    a_pos = np.maximum(alpha, 0.0)
    err_val = float(np.max(np.abs(A_val @ a_pos - 1.0)))
    err_der = float(np.max(np.abs((A_der @ a_pos) / der_w - 1.0)))
    return err_val, err_der


def _solve_laplace_nnls(
    A: np.ndarray,
    b: np.ndarray,
    n_val: int,
    der_w: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Selesaikan min_{alpha>=0} ||A alpha - b||_2 dalam parameterisasi log-measure u=ln(t) yang ter-equilibrasi alami."""
    n_col = int(A.shape[1])
    if n_col == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)

    A_val = A[:n_val, :]
    A_der = A[n_val:, :]
    max_iter = max(2000, 20 * n_col)
    best_alpha: Optional[np.ndarray] = None
    best_score = float("inf")
    best_err_val = float("inf")

    def _consider(cand: Optional[np.ndarray]) -> None:
        nonlocal best_alpha, best_score, best_err_val
        if cand is None or cand.size != n_col or not np.all(np.isfinite(cand)):
            return
        a_pos = np.maximum(np.asarray(cand, dtype=np.float64), 0.0)
        err_val, err_der = _laplace_rel_err(A_val, A_der, der_w, a_pos)
        score = max(err_val, 0.1 * err_der)
        if score < best_score:
            best_alpha = a_pos
            best_score = score
            best_err_val = err_val

    try:
        a_nnls, _ = nnls(A, b, maxiter=max_iter)
        _consider(a_nnls)
    except RuntimeError:
        pass

    if best_score > 1.0e-5:
        try:
            res_bvls = lsq_linear(
                A,
                b,
                bounds=(0.0, np.inf),
                method="bvls",
                tol=1.0e-12,
                max_iter=max_iter,
            )
            _consider(res_bvls.x)
        except Exception:
            pass

    if best_score > 1.0e-5:
        try:
            res_trf = lsq_linear(
                A,
                b,
                bounds=(0.0, np.inf),
                method="trf",
                tol=1.0e-12,
                max_iter=max_iter,
            )
            a_trf = np.maximum(np.asarray(res_trf.x, dtype=np.float64), 0.0)
            a_trf_max = float(np.max(a_trf)) if a_trf.size else 0.0
            sup = a_trf > 1.0e-8 * a_trf_max if a_trf_max > 0.0 else np.zeros(n_col, dtype=bool)
            if np.any(sup):
                try:
                    a_refit, _ = nnls(
                        A[:, sup],
                        b,
                        maxiter=max(1000, 20 * int(np.count_nonzero(sup))),
                    )
                    a_full = np.zeros(n_col, dtype=np.float64)
                    a_full[sup] = np.maximum(a_refit, 0.0)
                    _consider(a_full)
                except RuntimeError:
                    _consider(np.where(sup, a_trf, 0.0))
            _consider(a_trf)
        except Exception:
            pass

    if best_alpha is None or not np.isfinite(best_err_val) or best_err_val > 1.0e-3:
        raise RuntimeError(
            f"build_laplace_quadrature gagal konvergen (rel_err_val={best_err_val:.3e}, score={best_score:.3e})."
        )

    a_max = float(np.max(best_alpha))
    if a_max <= 0.0:
        raise RuntimeError("build_laplace_quadrature menghasilkan bobot nol.")

    keep = best_alpha > 1.0e-10 * a_max
    return best_alpha[keep], np.flatnonzero(keep)


def build_laplace_quadrature(
    delta_min: float,
    delta_max: float,
    n_grid: int = 220,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bangun kuadratur Laplace positif sparse (weights, nodes) untuk 1/x dan 1/x^2 via log-measure w_j = t_j * alpha_j."""
    d_min = max(float(delta_min), 1.0e-6)
    d_max = max(float(delta_max), d_min * 1.05)
    R = d_max / d_min

    n_x = max(160, int(n_grid))
    n_t = min(160, max(120, int(n_grid)))
    x = np.geomspace(0.92, 1.08 * R, n_x)
    t_cand = np.geomspace(2.0e-4 / R, 24.0, n_t)

    Z = np.outer(x, t_cand)
    E = np.exp(-Z)
    A_val = Z * E
    b_val = np.ones_like(x)

    der_w = 0.25
    A_der = der_w * (Z * Z) * E
    b_der = np.full_like(x, der_w)

    A = np.vstack((A_val, A_der))
    b = np.concatenate((b_val, b_der))
    alpha_act, idx_act = _solve_laplace_nnls(A, b, x.size, der_w)

    t_act = t_cand[idx_act]
    weights = (t_act * alpha_act) / d_min
    nodes = t_act / d_min
    return np.ascontiguousarray(weights, dtype=np.float64), np.ascontiguousarray(nodes, dtype=np.float64)


class AdaptiveLaplaceCache:
    """Cache kuadratur NNLS antar iterasi makro OMP selama celah energi berada dalam selubung +-5%."""

    def __init__(self) -> None:
        self.d_min: float = -1.0
        self.d_max: float = -1.0
        self.weights: Optional[np.ndarray] = None
        self.nodes: Optional[np.ndarray] = None
        self.solves: int = 0

    def get(self, delta_min: float, delta_max: float) -> Tuple[np.ndarray, np.ndarray]:
        d0 = max(float(delta_min), 1.0e-5)
        d1 = max(float(delta_max), d0 * 1.1)
        if (
            self.weights is not None
            and self.nodes is not None
            and 0.95 * self.d_min <= d0
            and d1 <= 1.05 * self.d_max
        ):
            return self.weights, self.nodes
        self.d_min = 0.95 * d0
        self.d_max = 1.05 * d1
        self.weights, self.nodes = build_laplace_quadrature(self.d_min, self.d_max)
        self.solves += 1
        return self.weights, self.nodes


def _assemble_lt_1rdm_and_zvec(
    B_oo: np.ndarray,
    B_ov: np.ndarray,
    B_vv: np.ndarray,
    X_conn: np.ndarray,
    X_deriv: np.ndarray,
    eps_o: np.ndarray,
    eps_v: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rakit (g_oo, g_vv, Z_vo) murni via Level-3 BLAS DGEMM berorde O(N^4) tanpa tensor 4D maupun copy penuh B_vv."""
    no, nv = eps_o.size, eps_v.size
    n_aux = B_ov.shape[1]
    if no == 0 or nv == 0 or n_aux == 0:
        return np.zeros((no, no)), np.zeros((nv, nv)), np.zeros((nv, no))

    Bov_3d = B_ov.T.reshape(n_aux, no, nv)
    Xc_3d = X_conn.T.reshape(n_aux, no, nv)
    Xd_3d = X_deriv.T.reshape(n_aux, no, nv)

    Bov_o = Bov_3d.transpose(1, 0, 2).reshape(no, n_aux * nv)
    Xc_o = Xc_3d.transpose(1, 0, 2).reshape(no, n_aux * nv)
    Xd_o = Xd_3d.transpose(1, 0, 2).reshape(no, n_aux * nv)
    g_oo = _assemble_subspace_1rdm(Xc_o @ Bov_o.T, Xd_o @ Bov_o.T, eps_o)
    del Bov_o, Xc_o, Xd_o

    Bov_v = Bov_3d.transpose(2, 0, 1).reshape(nv, n_aux * no)
    Xc_v = Xc_3d.transpose(2, 0, 1).reshape(nv, n_aux * no)
    Xd_v = Xd_3d.transpose(2, 0, 1).reshape(nv, n_aux * no)
    g_vv = _assemble_subspace_1rdm(Xc_v @ Bov_v.T, -(Xd_v @ Bov_v.T), eps_v)
    del Bov_v, Xd_v

    # Chunked Z1 over auxiliary blocks (64 aux) to avoid duplicating full O(V^2 * N_aux) B_vv array
    if hasattr(K, "contract_bvv_x_z1"):
        Z1 = K.contract_bvv_x_z1(B_vv, X_conn, no, nv)
    else:
        Z1 = np.zeros((nv, no), dtype=np.float64)
        aux_blk = 64
        for p0 in range(0, n_aux, aux_blk):
            p1 = min(p0 + aux_blk, n_aux)
            bs = p1 - p0
            b_blk = B_vv[:, p0:p1].T.reshape(bs, nv, nv).transpose(1, 0, 2).reshape(nv, bs * nv)
            x_blk = Xc_3d[p0:p1].transpose(0, 2, 1).reshape(bs * nv, no)
            Z1 += b_blk @ x_blk

    Boo_3d = B_oo.T.reshape(n_aux, no, no)
    Z2 = Xc_v @ Boo_3d.reshape(n_aux * no, no)
    return g_oo, g_vv, Z1 - Z2


def _lt_sos_omp2_rhf_callback(c_os: float = 1.3, cache: Optional[AdaptiveLaplaceCache] = None):
    q_cache = cache if cache is not None else AdaptiveLaplaceCache()

    def corr_fn(B_oo, B_ov, B_vv, eps_o, eps_v):
        no, nv = eps_o.size, eps_v.size
        n_aux = B_ov.shape[1]
        if no == 0 or nv == 0 or n_aux == 0:
            return 0.0, 0.0, np.zeros((no, no)), np.zeros((nv, nv)), np.zeros((nv, no))

        d_ov = np.ascontiguousarray(np.maximum((eps_v[None, :] - eps_o[:, None]).reshape(-1), 1.0e-5), dtype=np.float64)
        weights, nodes = q_cache.get(2.0 * float(np.min(d_ov)), 2.0 * float(np.max(d_ov)))

        e_corr, X_conn, X_deriv = K.eval_lt_sos_intermediates_rhf_df(
            np.ascontiguousarray(B_ov, dtype=np.float64), d_ov, weights, nodes, float(c_os)
        )
        g_oo, g_vv, Z_vo = _assemble_lt_1rdm_and_zvec(B_oo, B_ov, B_vv, X_conn, X_deriv, eps_o, eps_v)
        return float(e_corr), 0.0, g_oo, g_vv, Z_vo

    return corr_fn


def _lt_sos_omp2_uhf_callback(c_os: float = 1.3, cache: Optional[AdaptiveLaplaceCache] = None):
    q_cache = cache if cache is not None else AdaptiveLaplaceCache()

    def corr_fn(B_oo_a, B_ov_a, B_vv_a, B_oo_b, B_ov_b, B_vv_b, eps_oa, eps_va, eps_ob, eps_vb):
        na, va = eps_oa.size, eps_va.size
        nb, vb = eps_ob.size, eps_vb.size
        n_aux = B_ov_a.shape[1]
        if na == 0 or va == 0 or nb == 0 or vb == 0 or n_aux == 0:
            return (
                0.0, 0.0,
                np.zeros((na, na)), np.zeros((va, va)),
                np.zeros((nb, nb)), np.zeros((vb, vb)),
                np.zeros((va, na)), np.zeros((vb, nb)),
            )

        da = np.ascontiguousarray(np.maximum((eps_va[None, :] - eps_oa[:, None]).reshape(-1), 1.0e-5), dtype=np.float64)
        db = np.ascontiguousarray(np.maximum((eps_vb[None, :] - eps_ob[:, None]).reshape(-1), 1.0e-5), dtype=np.float64)
        weights, nodes = q_cache.get(
            float(np.min(da)) + float(np.min(db)),
            float(np.max(da)) + float(np.max(db)),
        )

        e_corr, Xc_a, Xd_a, Xc_b, Xd_b = K.eval_lt_sos_intermediates_uhf_df(
            np.ascontiguousarray(B_ov_a, dtype=np.float64),
            np.ascontiguousarray(B_ov_b, dtype=np.float64),
            da, db, weights, nodes, float(c_os),
        )
        g_oo_a, g_vv_a, Za = _assemble_lt_1rdm_and_zvec(B_oo_a, B_ov_a, B_vv_a, Xc_a, Xd_a, eps_oa, eps_va)
        g_oo_b, g_vv_b, Zb = _assemble_lt_1rdm_and_zvec(B_oo_b, B_ov_b, B_vv_b, Xc_b, Xd_b, eps_ob, eps_vb)
        return float(e_corr), 0.0, g_oo_a, g_vv_a, g_oo_b, g_vv_b, Za, Zb

    return corr_fn


def run_df_lt_sos_omp2_rhf(
    H_core: np.ndarray,
    v_nn: float,
    B_ao: np.ndarray,
    C0: np.ndarray,
    n_occ: int,
    c_os: float = 1.3,
    grad_tol: float = 1e-5,
    energy_tol: float = 1e-9,
    max_iter: int = 40,
    n_frozen: int = 0,
    callback: Optional[Callable[[dict], None]] = None,
) -> HybridOMPResult:
    """Jalankan O(N^4) Zero-T2 LT-SOS-OMP2 RHF (cached NNLS + OpenMP C++20 kernel)."""
    return optimize_orbitals_rhf(
        H_core, v_nn, B_ao, C0, n_occ,
        corr_fn=_lt_sos_omp2_rhf_callback(c_os=c_os),
        method_name="lt-sos-omp2",
        grad_tol=grad_tol, energy_tol=energy_tol, max_iter=max_iter,
        n_frozen=n_frozen, callback=callback,
    )


def run_df_lt_sos_omp2_uhf(
    H_core: np.ndarray,
    S_ovlp: np.ndarray,
    v_nn: float,
    B_ao: np.ndarray,
    C0_a: np.ndarray,
    C0_b: np.ndarray,
    na: int,
    nb: int,
    c_os: float = 1.3,
    grad_tol: float = 1e-5,
    energy_tol: float = 1e-9,
    max_iter: int = 40,
    n_frozen: int = 0,
    callback: Optional[Callable[[dict], None]] = None,
) -> HybridOMPResult:
    """Jalankan O(N^4) Zero-T2 LT-SOS-OMP2 UHF (cached NNLS + OpenMP C++20 kernel)."""
    return optimize_orbitals_uhf(
        H_core, S_ovlp, v_nn, B_ao, C0_a, C0_b, na, nb,
        corr_fn=_lt_sos_omp2_uhf_callback(c_os=c_os),
        method_name="lt-sos-omp2",
        grad_tol=grad_tol, energy_tol=energy_tol, max_iter=max_iter,
        n_frozen=n_frozen, callback=callback,
    )
