#!/usr/bin/env python3
"""
tests/test_phase2_cpc_harness_contracts.py
Unit test kontrak sub-detik (tanpa kompilasi C++ / Psi4) untuk memastikan
harness Fase 2 CPC tidak lagi menyembunyikan stderr atau salah membaca <S^2>.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_physics_harness_extracts_s2_attribute() -> None:
    mod = _load_module("repro_cpc/run_phase2_physics_cases.py", "repro_p2_phys")
    dummy_hybrid = SimpleNamespace(energy_total=-75.5, converged=True, iterations=4, grad_rms=1e-7, s2=0.7512)
    out = mod._safe_eval(lambda: dummy_hybrid)
    assert out["s_squared"] == pytest.approx(0.7512, abs=1e-12)
    assert out["grad_rms"] == pytest.approx(1e-7, abs=1e-12)

    dummy_legacy = SimpleNamespace(energy_total=-75.4, converged=True, iterations=3, s_squared=0.7600)
    out_legacy = mod._safe_eval(lambda: dummy_legacy)
    assert out_legacy["s_squared"] == pytest.approx(0.7600, abs=1e-12)


def test_scaling_h2h_uses_all_electron_and_surfaces_worker_stderr() -> None:
    mod = _load_module("repro_cpc/run_phase2_scaling.py", "repro_p2_scale")
    assert all(fc is False for _, _, _, fc, _ in mod.H2H_CASES), (
        "H2H_CASES wajib All-Electron (False) agar kompatibel 100% dengan Psi4 dfocc OMP2/OMP3."
    )
    with pytest.raises(RuntimeError, match="WORKER STDERR"):
        mod._spawn_worker(["--mode", "mode-yang-tidak-valid"])


def test_pyscf_worker_uses_dfmp2_submodule() -> None:
    src = (ROOT / "repro_cpc/run_phase2_scaling.py").read_text(encoding="utf-8")
    assert "from pyscf.mp import dfmp2" in src
    assert "dfmp2.DFMP2(" in src
    assert "mp.DFMP2(" not in src


def test_mol_gradient_forwards_freeze_core_and_tolerances() -> None:
    src = (ROOT / "python/mshqc/__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_mol_gradient")
    arg_names = [a.arg for a in fn.args.args]
    for req in ("freeze_core", "n_frozen", "threshold", "orb_grad_tol"):
        assert req in arg_names, f"_mol_gradient harus menerima argumen {req}"


def test_phase2_polish_contracts() -> None:
    phys_src = (ROOT / "repro_cpc/run_phase2_physics_cases.py").read_text(encoding="utf-8")
    assert "def run_equilibrium_spin_contamination_radicals(" in phys_src
    assert "def _run_uhf_lowest_state(" in phys_src

    scale_src = (ROOT / "repro_cpc/run_phase2_scaling.py").read_text(encoding="utf-8")
    assert "homologous_dz_scaling_exponents" in scale_src
    assert "isolated_zero_t2_memory" in scale_src
    assert '"pyscf_comparison": pyscf_rows' in scale_src


def test_lt_sos_z1_uses_aux_chunking_and_omp_frees_mo_blocks() -> None:
    lt_src = (ROOT / "python/mshqc/methods/lt_sos_omp2.py").read_text(encoding="utf-8")
    assert "aux_blk = 64" in lt_src
    omp_src = (ROOT / "python/mshqc/methods/omp_hybrid.py").read_text(encoding="utf-8")
    assert "B_oo = B_ov = B_vv = None" in omp_src
    cmake_src = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "if(NOT OpenMP_ROOT AND DEFINED ENV{OpenMP_ROOT}" in cmake_src


def test_phase2_windows_compat_and_speed_contracts() -> None:
    phys_src = (ROOT / "repro_cpc/run_phase2_physics_cases.py").read_text(encoding="utf-8")
    assert "calc.mol." not in phys_src
    assert "calc.molecule.n_atoms()" in phys_src

    scale_src = (ROOT / "repro_cpc/run_phase2_scaling.py").read_text(encoding="utf-8")
    assert "except ImportError:\n    resource = None" in scale_src
    assert "def _win_rss_mb(" in scale_src

    prim_cc = (ROOT / "src/kernels/primitives.cc").read_text(encoding="utf-8")
    assert "selfadjointView<Eigen::Lower>().rankUpdate(T_batch)" in prim_cc
    assert "eval_rmp2_energy_df(" in prim_cc


def test_gpu_kaggle_manual_only_and_colab_a100_notebook_valid() -> None:
    import json
    yml_txt = (ROOT / ".github/workflows/gpu_cuda_kaggle.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in yml_txt
    assert "\n  push:" not in yml_txt
    assert 'if [ "$COMPLETED" -ne 1 ]' in yml_txt
    assert 'if [ ! -f kaggle_artifacts/kaggle_cuda_status.txt ]' in yml_txt

    nb_path = ROOT / "notebooks/colab_a100_cpc_benchmark.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["metadata"]["colab"]["gpuType"] == "A100"
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "mshqc_gpu_results" in joined
    assert "mshqc_sync" not in joined
    assert "--mode', 'cpc_scaling'" in joined


def test_oh_fragment_bs_guess_and_omp_step_damping_contracts() -> None:
    phys_src = (ROOT / "repro_cpc/run_phase2_physics_cases.py").read_text(encoding="utf-8")
    assert "K.build_jk_3c_uhf(B, Ca_occ, Cb_occ, nbf)" in phys_src
    assert "mol_o = mshqc.Molecule(0, 3)" in phys_src

    omp_src = (ROOT / "python/mshqc/methods/omp_hybrid.py").read_text(encoding="utf-8")
    assert "step_scale = max(0.10, 0.5 * step_scale)" in omp_src


def test_pyi_stub_has_eval_rmp2_energy_df_and_hybrid_wf_is_manual_selectable() -> None:
    pyi_src = (ROOT / "python/mshqc/_mshqc.pyi").read_text(encoding="utf-8")
    assert "def eval_rmp2_energy_df(" in pyi_src

    wf_src = (ROOT / ".github/workflows/test_mshqc_hybrid.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in wf_src
    assert "\n  push:" not in wf_src
    for key in ("run_linux:", "run_macos:", "run_windows:", "run_core_tests:", "run_bab4_mshqc:", "run_bab4_psi4:"):
        assert key in wf_src, f"Input {key} hilang di test_mshqc_hybrid.yml"


def test_windows_heavy_benchmark_and_colab_editable_refresh_contracts() -> None:
    heavy_src = (ROOT / "benchmarks/run_heavy_large_v2.py").read_text(encoding="utf-8")
    assert "except ImportError:\n    resource = None" in heavy_src
    assert "GetProcessMemoryInfo" in heavy_src

    cuda_src = (ROOT / "benchmarks/kaggle_cuda_benchmark.py").read_text(encoding="utf-8")
    assert "def _refresh_editable_import_path(" in cuda_src
    tree = ast.parse(cuda_src)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    refresh_lines = [
        n.lineno
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_refresh_editable_import_path"
    ]
    import_lines = [
        n.lineno
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Import) and any(alias.name == "mshqc" for alias in n.names)
    ]
    assert refresh_lines and import_lines and min(refresh_lines) < min(import_lines)


def _load_laplace_solver_namespace():
    """Muat solver Laplace dari lt_sos_omp2.py tanpa memerlukan ekstensi C++ terkompilasi."""
    import numpy as np
    from scipy.optimize import lsq_linear, nnls
    from typing import Optional, Tuple

    src = (ROOT / "python/mshqc/methods/lt_sos_omp2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = {"_laplace_rel_err", "_solve_laplace_nnls", "build_laplace_quadrature"}
    sub_body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert len(sub_body) == 3, "Fungsi _laplace_rel_err, _solve_laplace_nnls, build_laplace_quadrature wajib ada"
    mod_ast = ast.Module(body=sub_body, type_ignores=[])
    ns = {
        "np": np,
        "nnls": nnls,
        "lsq_linear": lsq_linear,
        "Optional": Optional,
        "Tuple": Tuple,
    }
    exec(compile(mod_ast, str(ROOT / "python/mshqc/methods/lt_sos_omp2.py"), "exec"), ns)
    return ns


def test_laplace_quadrature_stability_and_nnls_fallback() -> None:
    import numpy as np
    from scipy.optimize import lsq_linear as real_lsq_linear

    ns = _load_laplace_solver_namespace()
    build_q = ns["build_laplace_quadrature"]

    regimes = [
        (0.50, 4.0, 1.0e-7, 5.0e-6),
        (0.45, 11.5, 1.0e-7, 5.0e-6),
        (0.35, 35.0, 1.0e-7, 5.0e-6),
        (0.10, 40.0, 1.0e-6, 5.0e-5),
    ]
    for d_min, d_max, tol_val, tol_der in regimes:
        w, t = build_q(d_min, d_max)
        assert 1 <= w.size <= 80, f"Jumlah titik kuadratur terlalu besar: {w.size} untuk [{d_min}, {d_max}]"
        assert np.all(np.isfinite(w)) and np.all(np.isfinite(t))
        assert np.all(w > 0.0) and np.all(t > 0.0)
        assert float(np.max(w / t)) < 15.0, f"Bobot log-measure alpha=w/t terlalu besar: {float(np.max(w / t)):.2e}"
        x_eval = np.geomspace(d_min, d_max, 120)
        E = np.exp(-np.outer(x_eval, t))
        err_val = float(np.max(np.abs(x_eval * (E @ w) - 1.0)))
        err_der = float(np.max(np.abs((x_eval ** 2) * (E @ (w * t)) - 1.0)))
        assert err_val < tol_val, f"Rel err 1/x={err_val:.2e} melebihi {tol_val:.1e} untuk [{d_min}, {d_max}]"
        assert err_der < tol_der, f"Rel err 1/x^2={err_der:.2e} melebihi {tol_der:.1e} untuk [{d_min}, {d_max}]"

    def _boom_nnls(*_args, **_kwargs):
        raise RuntimeError("Maximum number of iterations reached.")

    ns["nnls"] = _boom_nnls
    w_bvls, t_bvls = build_q(0.45, 11.5)
    assert 1 <= w_bvls.size <= 160
    assert float(np.max(w_bvls / t_bvls)) < 15.0
    x_eval = np.geomspace(0.45, 11.5, 120)
    err_bvls = float(np.max(np.abs(x_eval * (np.exp(-np.outer(x_eval, t_bvls)) @ w_bvls) - 1.0)))
    assert err_bvls < 1.0e-5

    def _trf_only_lsq(*args, **kwargs):
        if kwargs.get("method") == "bvls":
            raise RuntimeError("Simulated BVLS failure")
        return real_lsq_linear(*args, **kwargs)

    ns["lsq_linear"] = _trf_only_lsq
    w_trf, t_trf = build_q(0.45, 11.5)
    assert 1 <= w_trf.size <= 160
    assert np.all(w_trf > 0.0) and np.all(t_trf > 0.0)
    err_trf = float(np.max(np.abs(x_eval * (np.exp(-np.outer(x_eval, t_trf)) @ w_trf) - 1.0)))
    assert err_trf < 1.0e-5

    tr_src = (ROOT / "python/mshqc/methods/tr_soscf.py").read_text(encoding="utf-8")
    assert "Gradien orbital RHF mengandung NaN/Inf" in tr_src
    assert "Gradien orbital UHF mengandung NaN/Inf" in tr_src


def test_torch_backend_hardening_and_cuda_import_order_contracts() -> None:
    import importlib.util
    import numpy as np

    tb_src = (ROOT / "python/mshqc/backends/torch_backend.py").read_text(encoding="utf-8")
    assert "Lt = L_t.T.contiguous()" in tb_src
    assert "def build_exchange_3c_diag(" in tb_src
    assert "e_sum_t = torch.zeros((), dtype=torch.float64, device=self.device)" in tb_src
    assert "half_o = torch.matmul(B3, Co_t)" in tb_src

    cuda_src = (ROOT / "benchmarks/kaggle_cuda_benchmark.py").read_text(encoding="utf-8")
    tree = ast.parse(cuda_src)
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    mshqc_lines = [
        n.lineno
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Import) and any(a.name == "mshqc" for a in n.names)
    ]
    torch_lines = [
        n.lineno
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Import) and any(a.name == "torch" for a in n.names)
    ]
    assert mshqc_lines and torch_lines and min(mshqc_lines) < min(torch_lines), (
        "kaggle_cuda_benchmark.py wajib import mshqc sebelum torch agar BLAS/OpenMP tidak bentrok."
    )

    if importlib.util.find_spec("torch") is not None:
        from mshqc.backends.numpy_backend import NumpyKernelBackend
        from mshqc.backends.torch_backend import TorchKernelBackend

        rng = np.random.default_rng(42)
        nbf, n_aux, no, nv = 12, 28, 4, 8
        n_tri = nbf * (nbf + 1) // 2
        L_packed = rng.standard_normal((n_tri, n_aux))
        C_occ = rng.standard_normal((nbf, no))
        C_vir = rng.standard_normal((nbf, nv))
        d_diag = np.abs(rng.standard_normal(nbf)) + 0.1

        np_b = NumpyKernelBackend()
        th_b = TorchKernelBackend(device="cpu", fallback_to_cpp=False)

        J_np, K_np = np_b.build_jk_3c_rhf(L_packed, C_occ, nbf)
        J_th, K_th = th_b.build_jk_3c_rhf(L_packed, C_occ, nbf)
        assert np.allclose(J_np, J_th, atol=1.0e-11)
        assert np.allclose(K_np, K_th, atol=1.0e-11)

        Kd_np = np_b.build_exchange_3c_diag(L_packed, d_diag, nbf)
        Kd_th = th_b.build_exchange_3c_diag(L_packed, d_diag, nbf)
        assert np.allclose(Kd_np, Kd_th, atol=1.0e-11)

        Boo_n, Bov_n, Bvv_n = np_b.transform_3c_mo_blocks(L_packed, C_occ, C_vir, nbf)
        Boo_t, Bov_t, Bvv_t = th_b.transform_3c_mo_blocks(L_packed, C_occ, C_vir, nbf)
        assert np.allclose(Boo_n, Boo_t, atol=1.0e-11)
        assert np.allclose(Bov_n, Bov_t, atol=1.0e-11)
        assert np.allclose(Bvv_n, Bvv_t, atol=1.0e-11)

        L_packed_2 = rng.standard_normal((n_tri, n_aux))
        J2_np, _ = np_b.build_jk_3c_rhf(L_packed_2, C_occ, nbf)
        J2_th, _ = th_b.build_jk_3c_rhf(L_packed_2, C_occ, nbf)
        assert np.allclose(J2_np, J2_th, atol=1.0e-11)


def test_torch_backend_omp2_omp3_ltsos_gpu_kernels_and_a100_lock() -> None:
    import importlib.util
    import json
    import numpy as np

    tb_src = (ROOT / "python/mshqc/backends/torch_backend.py").read_text(encoding="utf-8")
    for sym in (
        "def eval_omp2_1rdm_rhf(",
        "def eval_omp2_zvec_rhf_df(",
        "def eval_omp3_1rdm_rhf(",
        "def contract_bvv_x_z1(",
    ):
        assert sym in tb_src, f"Simbol {sym} hilang di torch_backend.py"

    lt_src = (ROOT / "python/mshqc/methods/lt_sos_omp2.py").read_text(encoding="utf-8")
    assert 'hasattr(K, "contract_bvv_x_z1")' in lt_src

    cuda_src = (ROOT / "benchmarks/kaggle_cuda_benchmark.py").read_text(encoding="utf-8")
    assert '"--require-gpu"' in cuda_src

    nb = json.loads((ROOT / "notebooks/colab_a100_cpc_benchmark.ipynb").read_text(encoding="utf-8"))
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "REQUIRE_A100 = True" in joined
    assert "'--require-gpu', 'A100'" in joined

    if importlib.util.find_spec("torch") is not None:
        from mshqc.backends.torch_backend import TorchKernelBackend

        rng = np.random.default_rng(123)
        no, nv, n_aux = 4, 8, 20
        T4 = rng.standard_normal((no, no, nv, nv))
        T4 = 0.5 * (T4 + T4.transpose(1, 0, 3, 2))
        L4 = rng.standard_normal((no, no, nv, nv))
        L4 = 0.5 * (L4 + L4.transpose(1, 0, 3, 2))

        T2_mat = np.ascontiguousarray(T4.transpose(3, 2, 0, 1).reshape(nv * nv, no * no))
        L2_mat = np.ascontiguousarray(L4.transpose(3, 2, 0, 1).reshape(nv * nv, no * no))

        Boo3 = rng.standard_normal((n_aux, no, no))
        Boo3 = 0.5 * (Boo3 + Boo3.transpose(0, 2, 1))
        B_oo = np.ascontiguousarray(Boo3.reshape(n_aux, no * no).T)

        Bov3 = rng.standard_normal((no, nv, n_aux))
        B_ov = np.ascontiguousarray(Bov3.reshape(no * nv, n_aux))

        Bvv3 = rng.standard_normal((n_aux, nv, nv))
        Bvv3 = 0.5 * (Bvv3 + Bvv3.transpose(0, 2, 1))
        B_vv = np.ascontiguousarray(Bvv3.reshape(n_aux, nv * nv).T)

        th_b = TorchKernelBackend(device="cpu", fallback_to_cpp=False)

        for c_os, c_ss in ((1.0, 1.0), (1.2, 1.0 / 3.0), (1.3, 0.0)):
            Te4 = (c_os + c_ss) * T4 - c_ss * T4.transpose(0, 1, 3, 2)
            goo_ref = -np.einsum("ikab,jkab->ij", T4, Te4)
            goo_ref = 0.5 * (goo_ref + goo_ref.T)
            gvv_ref = np.einsum("ijab,ijcb->ac", T4, Te4)
            gvv_ref = 0.5 * (gvv_ref + gvv_ref.T)

            goo_th, gvv_th = th_b.eval_omp2_1rdm_rhf(T2_mat, no, nv, c_os=c_os, c_ss=c_ss)
            assert np.allclose(goo_th, goo_ref, atol=1.0e-11)
            assert np.allclose(gvv_th, gvv_ref, atol=1.0e-11)

            X3_ref = np.einsum("ijab,jbP->iaP", Te4, Bov3)
            Z1_ref = np.einsum("Pca,iaP->ci", Bvv3, X3_ref)
            Z2_ref = np.einsum("iaP,Pik->ak", X3_ref, Boo3)
            Z_th = th_b.eval_omp2_zvec_rhf_df(T2_mat, B_oo, B_ov, B_vv, no, nv, c_os=c_os, c_ss=c_ss)
            assert np.allclose(Z_th, Z1_ref - Z2_ref, atol=1.0e-11)

            Z1_th = th_b.contract_bvv_x_z1(B_vv, np.ascontiguousarray(X3_ref.reshape(no * nv, n_aux)), no, nv)
            assert np.allclose(Z1_th, Z1_ref, atol=1.0e-11)

        Tt4 = 2.0 * T4 - T4.transpose(0, 1, 3, 2)
        Sum4 = Tt4 + (2.0 * L4 - L4.transpose(0, 1, 3, 2))
        goo3_ref = -(np.einsum("ikab,jkab->ij", T4, Sum4) + np.einsum("ikab,jkab->ij", L4, Tt4))
        goo3_ref = 0.5 * (goo3_ref + goo3_ref.T)
        gvv3_ref = np.einsum("ijab,ijcb->ac", T4, Sum4) + np.einsum("ijab,ijcb->ac", L4, Tt4)
        gvv3_ref = 0.5 * (gvv3_ref + gvv3_ref.T)

        goo3_th, gvv3_th = th_b.eval_omp3_1rdm_rhf(T2_mat, L2_mat, no, nv)
        assert np.allclose(goo3_th, goo3_ref, atol=1.0e-11)
        assert np.allclose(gvv3_th, gvv3_ref, atol=1.0e-11)
