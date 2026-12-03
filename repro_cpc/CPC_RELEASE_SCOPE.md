# mshqc v2.1.0 — CPC (Computer Programs in Physics) Release Scope

## 1. Feature Freeze (Included in Manuscript #1 — CPC CPiP)
- **Architecture:** Pure Thin-Core C++20 (9 core files, zero-HDF5, zero-copy TBLIS/BLAS mapping) + modular Python orchestration + PySCF interoperability (`run_from_pyscf`) + orbital optimization plugin hooks (`optimize_orbitals_rhf`, `optimize_orbitals_uhf`).
- **References & Symmetry:** RHF, UHF, ROHF (SAD guess, diagonal-equilibrated Pulay DIIS, optional Pure-Python Abelian point-group symmetry `C1..D2h`).
- **Orbital-Optimized Perturbation Methods:** OMP2, SCS-OMP2, SOS-OMP2, OMP2.5, OMP3 across `EXACT`, `CHOLESKY`, and `DF` integral modes (all-electron & strict frozen-core).
- **Reduced-Scaling & Regularized Extensions:** $O(N^4)$ zero-$T_2$ `LT-SOS-OMP2` (log-measure NNLS quadrature) and regularized `kappa-OOMP2`.
- **Analytic Nuclear Gradients:** DF-SCF, DF-OMP2/SCS/SOS, and DF-kappa-OOMP2 (All-Electron & Strict Frozen-Core Z-vector, verified `1.18e-10..5.14e-10 Ha/Bohr` vs 4-point $O(h^4)$ FD).
- **GPU Acceleration:** PyTorch CUDA FP64 backend (`torch_backend.py`, 0 lines of CUDA C++), verified `<= 2.84e-13 Ha` parity up to 412 BF on NVIDIA L4 (`0.411 TFLOPS` FP64 roofline, `<= 4.71 GB` VRAM; A100 supported).

## 2. Quarantined / Deferred (Excluded from v2.1.0 CPC Manuscript)
- `experimental/oo_dh_dft/`: deferred until full exchange-correlation kernel response term `f_xc[P_corr]` passes central finite-difference verification.
- Multi-reference solvers (DMRG, CASSCF, MC-PDFT) and analytic OMP3 nuclear gradients: explicitly documented under *Restrictions / Future Work*.

## 3. Verified Exit Gates
- [x] **Phase 0:** Zero active references to `oo_dh_dft`; `test_phase0_release_hygiene.py` PASS; `test_mshqc_hybrid.yml` 100% manual across Linux, macOS ARM64, and Windows MSVC x64.
- [x] **Phase 1:** FD4 gradients `1.18e-10..5.14e-10 Ha/Bohr`, translation `<= 1.44e-14`, torque `<= 2.45e-11 Ha`, Cholesky `<= 6.84e-9 Ha`, LT-SOS `1.42e-14..1.71e-13 Ha`, $\kappa$-sweep exact convergence, ASan/UBSan 16/16 PASS, OpenMP determinism (`max|dE| <= 8.53e-14 Ha`, `max|dg| <= 1.69e-14 Ha/Bohr`).
- [x] **Phase 2A:** CPU scaling 48–412 BF (homologous `cc-pVDZ` exponents: `LT-SOS=4.00`, `OMP2=4.36`, `OMP3=4.98`, `1.23x` RAM reduction at 412 BF, `93.9–99.8%` C++20 share); H2H vs Psi4 (`0.00 uHa`, `5.44x–14.11x` OMP2, `1.48x–2.23x` OMP3) & PySCF (`<= 0.01 uHa`).
- [x] **Phase 2B:** H2O symmetric stretch (OMP2 vs $\kappa$-OOMP2), OH radical broken-symmetry dissociation (`0.85..2.60 A`, divergence-free), 4-radical spin-contamination suppression (`CN: 1.1504 -> 0.7557`), and 12/12 analytic-gradient geometries/vibrations (`Imag=0`).
- [x] **Phase 2C:** CUDA FP64 benchmark 114–412 BF on Google Colab NVIDIA L4 (`0.411 TFLOPS`, `<= 2.84e-13 Ha`, RHF `4.33x`, OMP2 `1.20x` at 246 BF, LT-SOS `1.25x`, OMP3 `1.27x`).
- [x] **Phase 3:** `repro_cpc/run_cpc_test_run.py` (`5.19 s`), `repro_cpc/generate_cpc_figures.py`, `Dockerfile.cpc`, PyPI `mshqc==2.1.0` (Linux/macOS/Windows wheels + `cibuildwheel` smoke tests), GitHub Release `v2.1.0`, and Zenodo DOI `10.5281/zenodo.24755334`.
