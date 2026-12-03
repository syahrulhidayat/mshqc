#!/usr/bin/env python3
"""
repro_cpc/generate_cpc_figures.py
Pembangkit figur vektor PDF + PNG (300 DPI) berstandar publikasi Elsevier CPC
langsung dari artefak JSON Fase 1-2C:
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

MOL_TEX: Dict[str, str] = {
    "C2H4": r"$\mathrm{C_2H_4}$",
    "C4H6": r"$\mathrm{C_4H_6}$",
    "C6H6": r"$\mathrm{C_6H_6}$",
    "C10H8": r"$\mathrm{C_{10}H_8}$",
    "C14H10": r"$\mathrm{C_{14}H_{10}}$",
}


def _fmt_mol(token: str) -> str:
    base = token.split("_")[0].split(" ")[0]
    return MOL_TEX.get(base, base)


def _fmt_sci_tex(val: float) -> str:
    if val <= 0.0:
        return "0"
    mant, exp = f"{val:.2e}".split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"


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
        "legend.fontsize": 8.4,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 1.8,
        "lines.markersize": 5.8,
    })


def plot_fig1_scaling_and_h2h(
    plt, scaling: Optional[dict], h2h: Optional[dict], out_dir: Path
) -> None:
    from matplotlib.ticker import NullFormatter

    if scaling is None:
        return
    rows = scaling.get("cases") or scaling.get("scaling_rows") or scaling.get("records") or []
    if not rows:
        return

    n_panels = 2 if (h2h is not None and h2h.get("psi4_comparison")) else 1
    fig, axes = plt.subplots(
        1, n_panels, figsize=(5.5 * n_panels, 4.1), constrained_layout=True
    )
    ax0 = axes[0] if n_panels > 1 else axes

    dz_rows = [r for r in rows if str(r.get("basis", "")).lower() == "cc-pvdz"]
    src_rows = dz_rows if len(dz_rows) >= 3 else rows
    slopes = scaling.get("homologous_dz_scaling_exponents") or {}

    series = [
        ("t_rhf", "df_rhf_alpha", "DF-RHF", "o-", "#0072B2"),
        ("t_omp2", "df_omp2_alpha", "DF-OMP2", "s-", "#E69F00"),
        ("t_lt_sos", "lt_sos_omp2_alpha", "LT-SOS-OMP2", "^-", "#009E73"),
        ("t_omp3", "df_omp3_alpha", "DF-OMP3", "D-", "#D55E00"),
    ]
    nbf_ticks = sorted({int(r["nbf"]) for r in src_rows if r.get("nbf") is not None})

    for key, alpha_key, base_label, style, color in series:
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
            ax0.loglog(xs, ys, style, color=color, label=lbl)

    if nbf_ticks:
        ax0.set_xticks(nbf_ticks)
        ax0.set_xticklabels([str(n) for n in nbf_ticks])
        ax0.xaxis.set_minor_formatter(NullFormatter())
    ax0.set_xlabel(r"Number of Basis Functions ($N_{\mathrm{bf}}$, cc-pVDZ)")
    ax0.set_ylabel("Wall-Clock Time (s)")
    ax0.set_title("(a) Systematic CPU Scaling (4 Threads)")
    ax0.legend(frameon=True, loc="upper left")

    if n_panels > 1 and h2h is not None:
        ax1 = axes[1]
        psi4_rows = h2h.get("psi4_comparison") or []
        labels = [
            f"{_fmt_mol(str(r.get('case_id', '')))}\n({r.get('nbf', '')} BF)"
            for r in psi4_rows
        ]
        x = np.arange(len(labels))
        sp_o2 = [r.get("speedup_omp2_vs_psi4") for r in psi4_rows]
        sp_o3 = [r.get("speedup_omp3_vs_psi4") for r in psi4_rows]
        w = 0.36

        b1 = ax1.bar(
            x - w / 2,
            [float(v or 0.0) for v in sp_o2],
            width=w,
            color="#0072B2",
            label="DF-OMP2 vs Psi4",
        )
        b2 = ax1.bar(
            x + w / 2,
            [float(v or 0.0) for v in sp_o3],
            width=w,
            color="#E69F00",
            label="DF-OMP3 vs Psi4",
        )
        ymax = max([float(v or 0.0) for v in sp_o2 + sp_o3] + [2.0])
        ax1.set_ylim(0.0, ymax * 1.16)

        for rect, val in zip(b1, sp_o2):
            if val is not None and float(val) > 0:
                ax1.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    float(val) + 0.02 * ymax,
                    f"{float(val):.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                )
        for rect, val in zip(b2, sp_o3):
            cx = rect.get_x() + rect.get_width() / 2.0
            if val is not None and float(val) > 0:
                ax1.text(
                    cx,
                    float(val) + 0.02 * ymax,
                    f"{float(val):.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                )
            else:
                ax1.text(
                    cx,
                    0.025 * ymax,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#666666",
                    style="italic",
                )

        ax1.axhline(1.0, color="black", linewidth=0.9, linestyle=":")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("Speedup Factor (Psi4 / mshqc)")
        ax1.set_title(r"(b) Head-to-Head Speedup vs Psi4 ($0.00\ \mu\mathrm{Ha}$ Parity)")
        ax1.legend(frameon=True, loc="upper right")

    _save_fig(fig, out_dir, "fig1_scaling_and_h2h")
    plt.close(fig)


def plot_fig2_physics(plt, physics: Optional[dict], out_dir: Path) -> None:
    if physics is None:
        return
    h2o = physics.get("h2o_symmetric_stretch") or []
    oh = physics.get("oh_radical_dissociation") or []
    if not h2o or not oh:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)

    ax0 = axes[0]
    styles_h2o = [
        ("rhf", "RHF", "--", None, "#222222", "full", 5.5),
        ("omp2", "DF-OMP2", "-", "o", "#0072B2", "none", 6.8),
        ("kappa_omp2", r"DF-$\kappa$-OOMP2 ($\kappa=1.45$)", "-", "s", "#E69F00", "full", 5.4),
        ("omp3", "DF-OMP3", "-", "^", "#009E73", "full", 5.2),
    ]
    has_nonconv = False
    for key, label, ls, mk, color, fill, ms in styles_h2o:
        pts = [
            (float(x["r_angstrom"]), float(x[key]["energy_ha"]), bool(x[key].get("converged", True)))
            for x in h2o
            if x.get(key, {}).get("energy_ha") is not None
        ]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax0.plot(
                xs,
                ys,
                linestyle=ls,
                marker=mk,
                color=color,
                fillstyle=fill,
                markersize=ms,
                label=label,
            )
            nc_x = [p[0] for p in pts if not p[2]]
            nc_y = [p[1] for p in pts if not p[2]]
            if nc_x:
                ax0.plot(
                    nc_x,
                    nc_y,
                    linestyle="None",
                    marker="x",
                    color="#D55E00",
                    markersize=8.5,
                    markeredgewidth=2.0,
                    zorder=6,
                    label="Non-converged (150 iter)" if not has_nonconv else None,
                )
                has_nonconv = True
    ax0.set_xlabel("Symmetric O\u2013H Distance $R$ ($\\mathrm{\\AA}$)")
    ax0.set_ylabel("Total Energy (Ha)")
    ax0.set_title(r"(a) $\mathrm{H_2O}$ Symmetric Stretch (RHF/cc-pVDZ)")
    ax0.legend(frameon=True, loc="upper left")

    ax1 = axes[1]
    styles_oh = [
        ("uhf", "UHF", "--", None, "#222222", "full", 5.5),
        ("omp2", "DF-OMP2", "-", "o", "#0072B2", "none", 7.2),
        ("kappa_omp2", r"DF-$\kappa$-OOMP2 ($\kappa=1.45$)", "-", "s", "#E69F00", "full", 5.4),
        ("omp3", "DF-OMP3", "-", "^", "#009E73", "full", 5.0),
    ]
    for key, label, ls, mk, color, fill, ms in styles_oh:
        xs, s2s = [], []
        for row in oh:
            val = row.get(key, {}).get("s_squared")
            if val is not None:
                xs.append(float(row["r_angstrom"]))
                s2s.append(float(val))
        if xs:
            ax1.plot(
                xs,
                s2s,
                linestyle=ls,
                marker=mk,
                color=color,
                fillstyle=fill,
                markersize=ms,
                label=label,
            )
    ax1.axhline(0.75, color="#666666", linestyle=":", linewidth=1.0, label="Pure Doublet (0.75)")
    ax1.axhline(1.75, color="#666666", linestyle="-.", linewidth=1.0, label="BS Limit (1.75)")
    ax1.set_xlabel("O\u2013H Bond Distance $R$ ($\\mathrm{\\AA}$)")
    ax1.set_ylabel(r"Spin Expectation $\langle \hat{S}^2 \rangle$")
    ax1.set_title(r"(b) OH Radical Dissociation $\langle \hat{S}^2 \rangle$ (cc-pVDZ)")
    ax1.legend(frameon=True, loc="lower right")

    _save_fig(fig, out_dir, "fig2_physics_dissociation_and_spin")
    plt.close(fig)


def plot_fig3_error_bounds(plt, phase1: Optional[dict], out_dir: Path) -> None:
    from matplotlib.ticker import NullFormatter

    if phase1 is None:
        return
    cd_rows = phase1.get("cholesky_convergence") or []
    k_rows = phase1.get("kappa_sweep") or []
    if not cd_rows:
        return

    n_panels = 2 if k_rows else 1
    fig, axes = plt.subplots(
        1, n_panels, figsize=(5.5 * n_panels, 4.1), constrained_layout=True
    )
    ax0 = axes[0] if n_panels > 1 else axes

    taus = [float(r["tau_cd"]) for r in cd_rows]
    ax0.loglog(taus, [float(r["de_rhf_ha"]) for r in cd_rows], "o-", color="#0072B2", label="RHF")
    ax0.loglog(taus, [float(r["de_omp2_ha"]) for r in cd_rows], "s-", color="#E69F00", label="OMP2")
    ax0.loglog(taus, [float(r["de_omp3_ha"]) for r in cd_rows], "^-", color="#009E73", label="OMP3")
    ax0.loglog(taus, taus, "k:", linewidth=1.1, label=r"$|\Delta E| = \tau_{\mathrm{CD}}$")
    ax0.invert_xaxis()
    ax0.set_xlabel(r"Cholesky Threshold $\tau_{\mathrm{CD}}$")
    ax0.set_ylabel(r"$|E_{\mathrm{CD}} - E_{\mathrm{exact}}|$ (Ha)")
    ax0.set_title("(a) Controlled Cholesky Error Convergence")
    ax0.legend(frameon=True, loc="upper right")

    if n_panels > 1 and k_rows:
        ax1 = axes[1]
        limit_floor = 1.0e-4
        sys_labels = {
            "H2O_eq (0.96 A)": r"$\mathrm{H_2O}$ eq. ($0.96\ \mathrm{\AA}$)",
            "H2O_stretched (1.80 A)": r"$\mathrm{H_2O}$ stretched ($1.80\ \mathrm{\AA}$)",
        }
        palette = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
        markers = ["o", "s", "^", "D"]
        systems = sorted({str(r["system"]) for r in k_rows})
        all_ks = sorted({float(r["kappa"]) for r in k_rows})
        has_below_floor = False

        for idx, sys_name in enumerate(systems):
            sub = sorted(
                [r for r in k_rows if str(r["system"]) == sys_name],
                key=lambda item: float(item["kappa"]),
            )
            col = palette[idx % len(palette)]
            mk = markers[idx % len(markers)]
            ks_pos, ys_pos = [], []
            first_lim_k: Optional[float] = None
            for r in sub:
                k_val = float(r["kappa"])
                raw_d = abs(float(r.get("delta_vs_omp2_mha", r.get("de_vs_omp2_mha", 0.0))))
                if raw_d >= limit_floor:
                    ks_pos.append(k_val)
                    ys_pos.append(raw_d)
                elif first_lim_k is None:
                    first_lim_k = k_val
                    has_below_floor = True

            if ks_pos:
                ax1.loglog(
                    ks_pos,
                    ys_pos,
                    linestyle="-",
                    marker=mk,
                    color=col,
                    label=sys_labels.get(sys_name, sys_name),
                )
            if first_lim_k is not None:
                if ks_pos:
                    ax1.loglog(
                        [ks_pos[-1], first_lim_k],
                        [ys_pos[-1], limit_floor],
                        linestyle="--",
                        color=col,
                        linewidth=1.35,
                        alpha=0.85,
                    )
                ax1.loglog(
                    [first_lim_k],
                    [limit_floor],
                    linestyle="None",
                    marker="v",
                    markersize=6.8,
                    markeredgecolor=col,
                    markerfacecolor="white",
                    markeredgewidth=1.5,
                    zorder=5,
                )

        if has_below_floor:
            ax1.axhline(
                limit_floor,
                color="#666666",
                linestyle=":",
                linewidth=1.0,
                label=r"$< 10^{-4}\ \mathrm{mHa}$ (OMP2 limit)",
            )
        tick_candidates = [k for k in (0.5, 1.0, 2.0, 4.0, 10.0, 50.0) if k in all_ks]
        if len(tick_candidates) >= 2:
            ax1.set_xticks(tick_candidates)
            ax1.set_xticklabels([f"{k:g}" for k in tick_candidates])
            ax1.xaxis.set_minor_formatter(NullFormatter())
        ax1.set_ylim(limit_floor * 0.45, 400.0)
        ax1.set_xlabel(r"Regularization Parameter $\kappa$ ($\mathrm{Ha}^{-1}$)")
        ax1.set_ylabel(r"$|E(\kappa\text{-OOMP2}) - E(\text{OMP2})|$ (mHa)")
        ax1.set_title(r"(b) $\kappa$-OOMP2 Convergence to Unregularized OMP2")
        ax1.legend(frameon=True, loc="lower left")

    _save_fig(fig, out_dir, "fig3_error_bounds")
    plt.close(fig)


def plot_fig4_gpu(plt, gpu: Optional[dict], out_dir: Path) -> None:
    from matplotlib.patches import Patch

    if gpu is None:
        return
    recs = gpu.get("records") or []
    if not recs:
        return

    has_vram = all(r.get("peak_vram_mb") is not None for r in recs)
    n_panels = 2 if has_vram else 1
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(11.4, 4.3) if has_vram else (7.4, 4.2),
        gridspec_kw={"width_ratios": [1.45, 1.0]} if has_vram else None,
        constrained_layout=True,
    )
    ax0 = axes[0] if n_panels > 1 else axes

    labels = [
        f"{_fmt_mol(str(r['label']))}\n{r['basis']} ({r['nbf']})"
        for r in recs
    ]
    x = np.arange(len(labels))
    w = 0.20

    sp_rhf = [float(r["t_rhf_cpu"]) / max(float(r["t_rhf_gpu"]), 1e-6) for r in recs]
    sp_o2 = [r.get("speedup_omp2") for r in recs]
    sp_lt = [r.get("speedup_lt_sos") for r in recs]
    sp_o3 = [r.get("speedup_omp3") for r in recs]

    bars = [
        (ax0.bar(x - 1.5 * w, sp_rhf, width=w, color="#0072B2", label="DF-RHF"), sp_rhf),
        (
            ax0.bar(
                x - 0.5 * w,
                [float(v or 0.0) for v in sp_o2],
                width=w,
                color="#E69F00",
                label="DF-OMP2",
            ),
            sp_o2,
        ),
        (
            ax0.bar(
                x + 0.5 * w,
                [float(v or 0.0) for v in sp_lt],
                width=w,
                color="#009E73",
                label="LT-SOS-OMP2",
            ),
            sp_lt,
        ),
        (
            ax0.bar(
                x + 1.5 * w,
                [float(v or 0.0) for v in sp_o3],
                width=w,
                color="#D55E00",
                label="DF-OMP3",
            ),
            sp_o3,
        ),
    ]
    ymax = max(sp_rhf + [float(v or 0.0) for v in sp_o2 + sp_lt + sp_o3] + [1.5])
    ax0.set_ylim(0.0, ymax * 1.24)

    for rect_group, vals in bars:
        for rect, val in zip(rect_group, vals):
            cx = rect.get_x() + rect.get_width() / 2.0
            if val is not None and float(val) > 0:
                ax0.text(
                    cx,
                    float(val) + 0.018 * ymax,
                    f"{float(val):.2f}x",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    rotation=90,
                )
            else:
                ax0.text(
                    cx,
                    0.03 * ymax,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    color="#666666",
                    style="italic",
                    rotation=90,
                )

    ax0.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("GPU / 4-Thread CPU Speedup")
    gpu_name = gpu.get("gpu_name", "CUDA GPU")
    tflops = gpu.get("fp64_gemm_4096_tflops", "N/A")
    title_a = (
        f"(a) {gpu_name} Speedup (FP64 Roofline = {tflops} TFLOPS)"
        if has_vram
        else f"PyTorch CUDA FP64 Backend ({gpu_name}, Roofline = {tflops} TFLOPS FP64)"
    )
    ax0.set_title(title_a)
    ax0.legend(frameon=True, ncol=2, loc="upper left")

    if has_vram:
        ax1 = axes[1]
        vram_gb = [float(r["peak_vram_mb"]) / 1024.0 for r in recs]
        bar_colors = [
            "#0072B2" if str(r.get("basis", "")).lower() == "cc-pvdz" else "#009E73"
            for r in recs
        ]
        v_bars = ax1.bar(x, vram_gb, width=0.58, color=bar_colors)
        ymax_v = max(vram_gb + [1.0]) * 1.32
        ax1.set_ylim(0.0, ymax_v)

        for rect, vy in zip(v_bars, vram_gb):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                vy + 0.02 * ymax_v,
                f"{vy:.2f} GB",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.0)
        ax1.set_ylabel("Peak Allocated VRAM (GB)")
        ax1.set_title("(b) GPU Memory Footprint & FP64 Parity")
        dz_count = sum(1 for r in recs if str(r.get("basis", "")).lower() == "cc-pvdz")
        if 0 < dz_count < len(recs):
            ax1.axvline(dz_count - 0.5, color="#888888", linestyle="--", linewidth=1.1, alpha=0.8)

        handles = [
            Patch(facecolor="#0072B2", label="cc-pVDZ"),
            Patch(facecolor="#009E73", label="cc-pVTZ"),
        ]
        ax1.legend(handles=handles, frameon=True, ncol=2, loc="upper left")

        de_vals = [
            max(
                float(r.get("de_rhf") or 0.0),
                float(r.get("de_omp2") or 0.0),
                float(r.get("de_lt_sos") or 0.0),
                float(r.get("de_omp3") or 0.0),
            )
            for r in recs
        ]
        de_max = max(de_vals) if de_vals else 0.0
        vram_cap = float(gpu.get("gpu_vram_gb", 22.0))
        info_txt = (
            f"Max $|\\Delta E|$ vs CPU:\n"
            f"$\\leq {_fmt_sci_tex(de_max)}\\ \\mathrm{{Ha}}$ (FP64)\n"
            f"VRAM cap: {vram_cap:.1f} GB"
        )
        ax1.text(
            0.03,
            0.80,
            info_txt,
            transform=ax1.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )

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
