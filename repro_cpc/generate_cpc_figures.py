#!/usr/bin/env python3
"""
repro_cpc/generate_cpc_figures.py
Pembangkit figur vektor PDF + PNG (300 DPI) langsung dari artefak JSON Fase 1-2C untuk naskah CPC.
Skema kunci diselaraskan eksak dengan:
  - phase1_error_bounds.json (run_phase1_error_bounds.py)
  - phase2_scaling_raw.json & phase2_head2head_summary.json (run_phase2_scaling.py)
  - phase2_physics_cases.json (run_phase2_physics_cases.py)
  - cuda_gpu_benchmark_raw.json (benchmarks/kaggle_cuda_benchmark.py)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _load_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    print(f"[SAVED] {out_dir / (stem + '.pdf')} & .png")


def _configure_style(plt) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
    })


def plot_fig1_scaling_and_h2h(
    plt, scaling: Optional[dict], h2h: Optional[dict], out_dir: Path
) -> None:
    if scaling is None:
        return
    rows = scaling.get("cases") or scaling.get("scaling_rows") or scaling.get("records") or []
    if not rows:
        return

    n_panels = 2 if (h2h is not None and h2h.get("psi4_comparison")) else 1
    fig, axes = plt.subplots(
        1, n_panels, figsize=(5.4 * n_panels, 4.0), constrained_layout=True
    )
    ax0 = axes[0] if n_panels > 1 else axes

    dz_rows = [r for r in rows if str(r.get("basis", "")).lower() == "cc-pvdz"]
    src_rows = dz_rows if len(dz_rows) >= 3 else rows
    slopes = scaling.get("homologous_dz_scaling_exponents") or {}

    series = [
        ("t_rhf", "df_rhf_alpha", "DF-RHF", "o-"),
        ("t_omp2", "df_omp2_alpha", "DF-OMP2", "s-"),
        ("t_lt_sos", "lt_sos_omp2_alpha", "LT-SOS-OMP2", "^-"),
        ("t_omp3", "df_omp3_alpha", "DF-OMP3", "D-"),
    ]
    for key, alpha_key, base_label, style in series:
        xs, ys = [], []
        for r in src_rows:
            v = r.get(key)
            if v is not None and float(v) > 0:
                xs.append(float(r["nbf"]))
                ys.append(float(v))
        if xs:
            alpha_val = slopes.get(alpha_key)
            lbl = (
                f"{base_label} ($\\alpha={alpha_val:.2f}$)"
                if alpha_val is not None
                else base_label
            )
            ax0.loglog(xs, ys, style, label=lbl)

    ax0.set_xlabel(r"Number of Basis Functions ($N_{\mathrm{bf}}$, cc-pVDZ)")
    ax0.set_ylabel("Wall-Clock Time (s)")
    ax0.set_title("(a) Systematic CPU Scaling (4 Threads)")
    ax0.legend(frameon=True)

    if n_panels > 1 and h2h is not None:
        ax1 = axes[1]
        psi4_rows = h2h.get("psi4_comparison") or []
        labels = [f"{r.get('case_id', '')}\n({r.get('nbf', '')} BF)" for r in psi4_rows]
        x = np.arange(len(labels))
        sp_o2 = [float(r.get("speedup_omp2_vs_psi4") or 0.0) for r in psi4_rows]
        sp_o3 = [float(r.get("speedup_omp3_vs_psi4") or 0.0) for r in psi4_rows]
        w = 0.36
        ax1.bar(x - w / 2, sp_o2, width=w, label="DF-OMP2 vs Psi4")
        ax1.bar(x + w / 2, sp_o3, width=w, label="DF-OMP3 vs Psi4")
        ax1.axhline(1.0, color="black", linewidth=0.9, linestyle=":")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("Speedup Factor (Psi4 / mshqc)")
        ax1.set_title("(b) Head-to-Head Speedup vs Psi4 (0.00 uHa Parity)")
        ax1.legend(frameon=True)

    _save_fig(fig, out_dir, "fig1_scaling_and_h2h")
    plt.close(fig)


def plot_fig2_physics(plt, physics: Optional[dict], out_dir: Path) -> None:
    if physics is None:
        return
    h2o = physics.get("h2o_symmetric_stretch") or []
    oh = physics.get("oh_radical_dissociation") or []
    if not h2o or not oh:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)

    ax0 = axes[0]
    for key, label, style in (
        ("rhf", "RHF", "k--"),
        ("omp2", "DF-OMP2", "o-"),
        ("kappa_omp2", r"DF-$\kappa$-OOMP2 ($\kappa=1.45$)", "s-"),
        ("omp3", "DF-OMP3", "^-"),
    ):
        ys = [
            float(x[key]["energy_ha"])
            for x in h2o
            if x.get(key, {}).get("energy_ha") is not None
        ]
        xs = [
            float(x["r_angstrom"])
            for x in h2o
            if x.get(key, {}).get("energy_ha") is not None
        ]
        if xs:
            ax0.plot(xs, ys, style, label=label)
    ax0.set_xlabel(r"Symmetric O--H Distance $R$ ($\mathrm{\AA}$)")
    ax0.set_ylabel("Total Energy (Ha)")
    ax0.set_title(r"(a) $\mathrm{H_2O}$ Symmetric Stretch (RHF/cc-pVDZ)")
    ax0.legend(frameon=True)

    ax1 = axes[1]
    for key, label, style in (
        ("uhf", "UHF", "k--"),
        ("omp2", "DF-OMP2", "o-"),
        ("kappa_omp2", r"DF-$\kappa$-OOMP2", "s-"),
        ("omp3", "DF-OMP3", "^-"),
    ):
        xs, s2s = [], []
        for row in oh:
            val = row.get(key, {}).get("s_squared")
            if val is not None:
                xs.append(float(row["r_angstrom"]))
                s2s.append(float(val))
        if xs:
            ax1.plot(xs, s2s, style, label=label)
    ax1.axhline(0.75, color="gray", linestyle=":", linewidth=1.0, label="Pure Doublet (0.75)")
    ax1.axhline(1.75, color="gray", linestyle="-.", linewidth=1.0, label="BS Limit (1.75)")
    ax1.set_xlabel(r"O--H Bond Distance $R$ ($\mathrm{\AA}$)")
    ax1.set_ylabel(r"Spin Expectation $\langle \hat{S}^2 \rangle$")
    ax1.set_title(r"(b) OH Radical Dissociation $\langle \hat{S}^2 \rangle$ (cc-pVDZ)")
    ax1.legend(frameon=True, loc="lower right")

    _save_fig(fig, out_dir, "fig2_physics_dissociation_and_spin")
    plt.close(fig)


def plot_fig3_error_bounds(plt, phase1: Optional[dict], out_dir: Path) -> None:
    if phase1 is None:
        return
    cd_rows = phase1.get("cholesky_convergence") or []
    k_rows = phase1.get("kappa_sweep") or []
    if not cd_rows:
        return

    n_panels = 2 if k_rows else 1
    fig, axes = plt.subplots(
        1, n_panels, figsize=(5.3 * n_panels, 4.0), constrained_layout=True
    )
    ax0 = axes[0] if n_panels > 1 else axes

    taus = [float(r["tau_cd"]) for r in cd_rows]
    ax0.loglog(taus, [float(r["de_rhf_ha"]) for r in cd_rows], "o-", label="RHF")
    ax0.loglog(taus, [float(r["de_omp2_ha"]) for r in cd_rows], "s-", label="OMP2")
    ax0.loglog(taus, [float(r["de_omp3_ha"]) for r in cd_rows], "^-", label="OMP3")
    ax0.loglog(taus, taus, "k:", linewidth=1.0, label=r"$|\Delta E| = \tau_{\mathrm{CD}}$")
    ax0.invert_xaxis()
    ax0.set_xlabel(r"Cholesky Threshold $\tau_{\mathrm{CD}}$")
    ax0.set_ylabel(r"$|E_{\mathrm{CD}} - E_{\mathrm{exact}}|$ (Ha)")
    ax0.set_title("(a) Controlled Cholesky Error Convergence")
    ax0.legend(frameon=True)

    if n_panels > 1 and k_rows:
        ax1 = axes[1]
        systems = sorted({str(r["system"]) for r in k_rows})
        for sys_name in systems:
            sub = [r for r in k_rows if str(r["system"]) == sys_name]
            ks = [float(r["kappa"]) for r in sub]
            diffs = [
                max(
                    abs(float(r.get("delta_vs_omp2_mha", r.get("de_vs_omp2_mha", 0.0)))),
                    1.0e-5,
                )
                for r in sub
            ]
            ax1.loglog(ks, diffs, "o-", label=sys_name)
        ax1.set_xlabel(r"Regularization Parameter $\kappa$ ($\mathrm{Ha}^{-1}$)")
        ax1.set_ylabel(r"$|E(\kappa\text{-OOMP2}) - E(\text{OMP2})|$ (mHa)")
        ax1.set_title(r"(b) $\kappa$-OOMP2 Convergence to Unregularized OMP2")
        ax1.legend(frameon=True)

    _save_fig(fig, out_dir, "fig3_error_bounds")
    plt.close(fig)


def plot_fig4_gpu(plt, gpu: Optional[dict], out_dir: Path) -> None:
    if gpu is None:
        return
    recs = gpu.get("records") or []
    if not recs:
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.1), constrained_layout=True)
    labels = [f"{r['label'].split(' ')[0]}\n{r['basis']} ({r['nbf']})" for r in recs]
    x = np.arange(len(labels))
    w = 0.20

    sp_rhf = [float(r["t_rhf_cpu"]) / max(float(r["t_rhf_gpu"]), 1e-6) for r in recs]
    sp_o2 = [float(r.get("speedup_omp2") or 0.0) for r in recs]
    sp_lt = [float(r.get("speedup_lt_sos") or 0.0) for r in recs]
    sp_o3 = [float(r.get("speedup_omp3") or 0.0) for r in recs]

    ax.bar(x - 1.5 * w, sp_rhf, width=w, label="DF-RHF")
    ax.bar(x - 0.5 * w, sp_o2, width=w, label="DF-OMP2")
    ax.bar(x + 0.5 * w, sp_lt, width=w, label="LT-SOS-OMP2")
    ax.bar(x + 1.5 * w, sp_o3, width=w, label="DF-OMP3")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GPU / 4-Thread CPU Speedup")
    gpu_name = gpu.get("gpu_name", "CUDA GPU")
    tflops = gpu.get("fp64_gemm_4096_tflops", "N/A")
    ax.set_title(
        f"PyTorch CUDA FP64 Backend ({gpu_name}, Roofline = {tflops} TFLOPS FP64)"
    )
    ax.legend(frameon=True, ncol=2)

    _save_fig(fig, out_dir, "fig4_gpu_roofline_and_speedup")
    plt.close(fig)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description="Generate CPC publication figures (PDF + PNG) from JSON artifacts."
    )
    parser.add_argument(
        "--artifacts-dir", default="artifacts", help="Folder with Phase 1-2C JSON files"
    )
    parser.add_argument(
        "--out-dir", default="repro_cpc/figures", help="Output folder for PDF/PNG"
    )
    args = parser.parse_args()

    art = Path(args.artifacts_dir)
    out = Path(args.out_dir)
    _configure_style(plt)

    phase1 = _load_json(art / "phase1_error_bounds.json")
    scaling = _load_json(art / "phase2_scaling_raw.json")
    h2h = _load_json(art / "phase2_head2head_summary.json")
    physics = _load_json(art / "phase2_physics_cases.json")
    gpu = _load_json(art / "cuda_gpu_benchmark_raw.json")

    plot_fig1_scaling_and_h2h(plt, scaling, h2h, out)
    plot_fig2_physics(plt, physics, out)
    plot_fig3_error_bounds(plt, phase1, out)
    plot_fig4_gpu(plt, gpu, out)


if __name__ == "__main__":
    main()
