# mshqc v2.0.0 — CPC (Computer Programs in Physics) Release Scope

## 1. Feature Freeze (Included in Manuscript #1)
- **Architecture:** Thin-core C++20 (9 core files, zero-HDF5, zero-copy TBLIS/BLAS mapping) + Python orchestration + PySCF interoperability (`run_from_pyscf`) + orbital optimization plugin hooks (`optimize_orbitals_rhf`, `optimize_orbitals_uhf`).
- **References:** RHF, UHF, ROHF.
- **Orbital-Optimized Perturbation Methods:** OMP2, SCS-OMP2, SOS-OMP2, OMP2.5, OMP3 across `EXACT`, `CHOLESKY`, and `DF` integral modes.
- **Reduced-Scaling & Regularized Extensions:** O(N^4) Zero-T2 `LT-SOS-OMP2` and regularized `kappa-OOMP2`.
- **Analytic Nuclear Gradients:** DF-SCF, DF-OMP2/SCS/SOS, and DF-kappa-OOMP2 (All-Electron & Strict Frozen-Core Z-vector, verified <= 5.5e-10 Ha/Bohr vs 4-point O(h^4) FD).
- **GPU Acceleration:** PyTorch CUDA FP64 backend (`torch_backend.py`) verified on NVIDIA GPU hardware (Kaggle P100/T4, zero CUDA C++ lines).

## 2. Quarantined / Deferred (Excluded from v2.0.0 CPC Manuscript)
- `experimental/oo_dh_dft/`: deferred until full exchange-correlation kernel response term `f_xc[P_corr]` passes central finite-difference verification.
- Multi-reference solvers (DMRG, CASSCF, MC-PDFT): out of scope for Paper #1; planned for ecosystem interoperability via OO-MP2 natural orbitals.

## 3. Phase 0 Exit Gates (Completed)
- [x] Zero active references to `oo_dh_dft` in public `mshqc` exports or default test suite.
- [x] `test_mshqc_hybrid.yml` 8/8 fast CPU verification passing on `ubuntu-latest` and `macos-latest`.
- [x] Heavy Bab IV/Psi4 jobs gated behind `workflow_dispatch` (`run_full_benchmarks=true`).

## 4. Phase 1 Exit Gates (Completed / Closing with OpenMP Determinism)
- [x] `tests/test_phase1_cpc_verification.py` green (FD4 max error 1.27e-10..5.02e-10 Ha/Bohr, rotational torque <= 2.45e-11 Ha, Cholesky/Laplace/kappa bounds, edge cases).
- [x] `cpp-asan-ubsan` 16/16 PASS (zero memory leaks, zero OOB, zero UB).
- [ ] `omp-multithread-determinism` (1 vs 2 vs 4 threads, < 1e-12 Ha) green in `cpc_sanitizers.yml`.

## 5. Phase 2 Exit Gates (Active — CPC Manuscript Evidence)
- [ ] `phase2-scaling-mshqc`: 48..412 BF systematic CPU scaling, isolated Peak RSS, log-log exponents, and C++20/Python overhead profile archived (`phase2_scaling_raw.json`).
- [ ] `phase2-head2head-psi4-pyscf`: same-CPU comparison against Psi4 `dfocc` and PySCF archived (`phase2_head2head_summary.json`).
- [ ] `phase2-physics-cases`: H2O symmetric stretch + OH radical dissociation + 5-molecule analytic-gradient geometry/frequency benchmark archived (`phase2_physics_cases.json`).
- [ ] Kaggle GPU P100 FP64 `cpc_scaling` run archived (`cuda_gpu_benchmark_raw.json`).
