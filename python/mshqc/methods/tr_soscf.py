# Copyright 2026 Muhamad Syahrul Hidayat
# Licensed under the Apache License, Version 2.0
"""Pengoptimal orbital Matrix-Free Steihaug-Toint Trust-Region SOSCF (RHF & UHF)."""

from typing import Tuple
import numpy as np
from ..backends import active_kernels as K  # 


def _steihaug_boundary_tau(x_sq: float, xp_dot: float, p_sq: float, radius: float) -> float:
    """Akar positif eksak ||x + tau * p||_2 = radius untuk overshoot kurvatur positif."""
    if p_sq <= 1.0e-30:
        return 0.0
    b = 2.0 * xp_dot
    c = x_sq - radius * radius
    disc = max(0.0, b * b - 4.0 * p_sq * c)
    return (-b + float(np.sqrt(disc))) / (2.0 * p_sq)


def solve_tr_soscf_rhf(
    w_vo: np.ndarray,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    B_oo: np.ndarray,
    B_ov: np.ndarray,
    B_vv: np.ndarray,
    trust_radius: float = 0.25,
    max_cg: int = 15,
) -> np.ndarray:
    """Preconditioned Steihaug-Toint CG untuk langkah rotasi orbital RHF memakai MO-DF Hessian."""
    nv, no = w_vo.shape
    if not np.all(np.isfinite(w_vo)):
        raise FloatingPointError("Gradien orbital RHF mengandung NaN/Inf sebelum langkah TR-SOSCF.")
    grad_norm = float(np.linalg.norm(w_vo))
    if grad_norm == 0.0:
        return np.zeros_like(w_vo)

    level_shift = 0.05 if grad_norm > 0.1 else 0.005
    J_ia = np.sum(B_ov ** 2, axis=1).reshape(no, nv).T
    H_diag = 4.0 * np.maximum(np.abs(eps_vir[:, None] - eps_occ[None, :]), 1e-4) + 8.0 * J_ia + level_shift

    x = np.zeros_like(w_vo)
    r = -w_vo.copy()
    z = r / H_diag
    p = z.copy()
    rz = float(np.sum(r * z))
    tol = min(1e-4, 0.1 * grad_norm)

    for cg_it in range(max_cg):
        if float(np.linalg.norm(r)) < tol:
            break
        Hp = K.apply_mo_df_hessian_rhf(np.ascontiguousarray(p), eps_occ, eps_vir, B_oo, B_ov, B_vv)
        pHp = float(np.sum(p * Hp))
        if pHp <= 1e-12:
            # Approximate HF Hessian tidak selalu PD; jangan melompat ke batas trust_radius.
            if cg_it == 0 or float(np.sum(w_vo * x)) >= 0.0:
                x = -w_vo / H_diag
            break

        alpha = rz / pHp
        x_next = x + alpha * p
        if float(np.linalg.norm(x_next)) >= trust_radius:
            tau = _steihaug_boundary_tau(
                float(np.sum(x * x)), float(np.sum(x * p)), float(np.sum(p * p)), trust_radius
            )
            return x + tau * p

        x = x_next
        r = r - alpha * Hp
        z = r / H_diag
        rz_new = float(np.sum(r * z))
        p = z + (rz_new / max(rz, 1e-30)) * p
        rz = rz_new

    nx = float(np.linalg.norm(x))
    if nx > trust_radius:
        x *= trust_radius / nx
    return x


def solve_tr_soscf_uhf(
    w_vo_a: np.ndarray,
    w_vo_b: np.ndarray,
    eps_oa: np.ndarray,
    eps_va: np.ndarray,
    eps_ob: np.ndarray,
    eps_vb: np.ndarray,
    B_oo_a: np.ndarray,
    B_ov_a: np.ndarray,
    B_vv_a: np.ndarray,
    B_oo_b: np.ndarray,
    B_ov_b: np.ndarray,
    B_vv_b: np.ndarray,
    trust_radius: float = 0.25,
    max_cg: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preconditioned Steihaug-Toint CG terkopel (alpha + beta) untuk langkah TR-SOSCF UHF."""
    va, na = w_vo_a.shape
    vb, nb = w_vo_b.shape
    if not (np.all(np.isfinite(w_vo_a)) and np.all(np.isfinite(w_vo_b))):
        raise FloatingPointError("Gradien orbital UHF mengandung NaN/Inf sebelum langkah TR-SOSCF.")
    grad_norm = float(np.sqrt(np.sum(w_vo_a ** 2) + np.sum(w_vo_b ** 2)))
    if grad_norm == 0.0:
        return np.zeros_like(w_vo_a), np.zeros_like(w_vo_b)

    level_shift = 0.05 if grad_norm > 0.1 else 0.005
    J_a = np.sum(B_ov_a ** 2, axis=1).reshape(na, va).T if (na > 0 and va > 0) else np.zeros((va, na))
    J_b = np.sum(B_ov_b ** 2, axis=1).reshape(nb, vb).T if (nb > 0 and vb > 0) else np.zeros((vb, nb))
    H_da = 2.0 * np.maximum(np.abs(eps_va[:, None] - eps_oa[None, :]), 1e-4) + 4.0 * J_a + level_shift
    H_db = 2.0 * np.maximum(np.abs(eps_vb[:, None] - eps_ob[None, :]), 1e-4) + 4.0 * J_b + level_shift

    xa, xb = np.zeros_like(w_vo_a), np.zeros_like(w_vo_b)
    ra, rb = -w_vo_a.copy(), -w_vo_b.copy()
    za, zb = ra / H_da, rb / H_db
    pa, pb = za.copy(), zb.copy()
    rz = float(np.sum(ra * za) + np.sum(rb * zb))
    tol = min(1e-4, 0.1 * grad_norm)

    for cg_it in range(max_cg):
        if float(np.sqrt(np.sum(ra ** 2) + np.sum(rb ** 2))) < tol:
            break
        Hpa, Hpb = K.apply_mo_df_hessian_uhf(
            np.ascontiguousarray(pa), np.ascontiguousarray(pb),
            eps_oa, eps_va, eps_ob, eps_vb,
            B_oo_a, B_ov_a, B_vv_a, B_oo_b, B_ov_b, B_vv_b,
        )
        pHp = float(np.sum(pa * Hpa) + np.sum(pb * Hpb))
        if pHp <= 1e-12:
            g_dot_x = float(np.sum(w_vo_a * xa) + np.sum(w_vo_b * xb))
            if cg_it == 0 or g_dot_x >= 0.0:
                xa, xb = -w_vo_a / H_da, -w_vo_b / H_db
            break

        alpha = rz / pHp
        xa_next, xb_next = xa + alpha * pa, xb + alpha * pb
        n_next = float(np.sqrt(np.sum(xa_next ** 2) + np.sum(xb_next ** 2)))
        if n_next >= trust_radius:
            x_sq = float(np.sum(xa * xa) + np.sum(xb * xb))
            xp = float(np.sum(xa * pa) + np.sum(xb * pb))
            p_sq = float(np.sum(pa * pa) + np.sum(pb * pb))
            tau = _steihaug_boundary_tau(x_sq, xp, p_sq, trust_radius)
            return xa + tau * pa, xb + tau * pb

        xa, xb = xa_next, xb_next
        ra, rb = ra - alpha * Hpa, rb - alpha * Hpb
        za, zb = ra / H_da, rb / H_db
        rz_new = float(np.sum(ra * za) + np.sum(rb * zb))
        beta = rz_new / max(rz, 1e-30)
        pa, pb = za + beta * pa, zb + beta * pb
        rz = rz_new

    nx = float(np.sqrt(np.sum(xa ** 2) + np.sum(xb ** 2)))
    if nx > trust_radius:
        scale = trust_radius / nx
        xa, xb = xa * scale, xb * scale
    return xa, xb
