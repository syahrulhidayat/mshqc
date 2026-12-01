#!/usr/bin/env python3
"""
benchmarks/kaggle_cuda_benchmark.py
Runner CUDA FP64 universal untuk Kaggle GPU & Google Colab (A100/L4/T4)
berbasis PyTorch backend mshqc v2.0+ (0 baris CUDA C++).
Menghasilkan cuda_gpu_benchmark_summary.md dan cuda_gpu_benchmark_raw.json
secara inkremental (termasuk FP64 GEMM 4096x4096 roofline).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
try:
    import resource
except ImportError:
    resource = None
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


def run_cmd(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def peak_cpu_rss_mb() -> float:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            pass
    if resource is not None:
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    return 0.0


def ensure_native_deps(cache_dir: Optional[Path] = None) -> None:
    if not Path("/usr/include/eigen3/Eigen/Dense").exists() or shutil.which("ninja") is None:
        run_cmd(
            "apt-get update -qq && apt-get install -y -qq "
            "cmake ninja-build build-essential pkg-config "
            "libopenblas-dev liblapacke-dev libeigen3-dev libomp-dev"
        )

    restored = False
    if cache_dir is not None:
        c_lib = cache_dir / "lib"
        c_inc = cache_dir / "include"
        if (c_lib / "libtblis.a").exists() and (c_lib / "libcint.a").exists() and c_inc.exists():
            print(f"[CACHE HIT] Memulihkan libcint & TBLIS dari {cache_dir} ...", flush=True)
            run_cmd(f'cp -rf "{c_inc}/"* /usr/local/include/ && cp -rf "{c_lib}/"* /usr/local/lib/ && ldconfig')
            restored = True
        else:
            legacy_cache = Path("/content/drive/MyDrive/mshqc_sync/gpu_results/_colab_native_cache")
            if (
                legacy_cache != cache_dir
                and (legacy_cache / "lib" / "libtblis.a").exists()
                and (legacy_cache / "lib" / "libcint.a").exists()
                and (legacy_cache / "include").exists()
            ):
                print(f"[CACHE MIGRATE] Menyalin cache lama {legacy_cache} -> {cache_dir} ...", flush=True)
                c_inc.mkdir(parents=True, exist_ok=True)
                c_lib.mkdir(parents=True, exist_ok=True)
                run_cmd(
                    f'cp -rf "{legacy_cache}/include/"* "{c_inc}/" && '
                    f'cp -rf "{legacy_cache}/lib/"* "{c_lib}/" && '
                    f'cp -rf "{c_inc}/"* /usr/local/include/ && '
                    f'cp -rf "{c_lib}/"* /usr/local/lib/ && ldconfig'
                )
                restored = True

    if not restored and (not Path("/usr/local/lib/libtblis.a").exists() or not Path("/usr/local/lib/libcint.a").exists()):
        ncpu = str(min(8, os.cpu_count() or 4))
        run_cmd("rm -rf /tmp/libcint && git clone --depth 1 -b v6.1.2 https://github.com/sunqm/libcint.git /tmp/libcint")
        run_cmd(
            "cmake -S /tmp/libcint -B /tmp/libcint/build -GNinja "
            "-DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_POSITION_INDEPENDENT_CODE=ON "
            "-DCMAKE_C_FLAGS='-O3 -fPIC -std=gnu17' -DENABLE_EXAMPLE=0 -DENABLE_TEST=0 -DBUILD_SHARED_LIBS=OFF && "
            f"cmake --build /tmp/libcint/build -j{ncpu} && cmake --install /tmp/libcint/build"
        )
        run_cmd("rm -rf /tmp/tblis && git clone --depth 1 -b v1.2.0 https://github.com/devinamatthews/tblis.git /tmp/tblis")
        run_cmd(
            "cd /tmp/tblis && git submodule update --init --recursive && "
            "sed -i 's/SIGSTKSZ/8192/g' src/external/catch/catch.hpp && "
            "for f in src/external/marray/include/short_vector.hpp src/external/marray/include/range.hpp src/util/thread.h; "
            "do sed -i '1i #include <limits>' $f; done && "
            "sed -i '1i #include <stdlib.h>' src/external/tci/tci/task_set.c && "
            "./configure --prefix=/usr/local --enable-static --disable-shared --with-pic --without-hwloc "
            "--enable-config=haswell,zen,core2,reference CFLAGS='-O3 -fPIC -std=gnu17' CXXFLAGS='-O3 -fPIC -std=c++17' && "
            f"make -j{ncpu} bin_PROGRAMS= noinst_PROGRAMS= check_PROGRAMS= && "
            "make install bin_PROGRAMS= noinst_PROGRAMS= check_PROGRAMS= && ldconfig"
        )
        if cache_dir is not None:
            (cache_dir / "include").mkdir(parents=True, exist_ok=True)
            (cache_dir / "lib").mkdir(parents=True, exist_ok=True)
            run_cmd(
                f'cp -rf /usr/local/include/cint*.h /usr/local/include/tci* /usr/local/include/tblis "{cache_dir}/include/" && '
                f'cp -rf /usr/local/lib/libcint.a /usr/local/lib/libtblis.a /usr/local/lib/libtci.a "{cache_dir}/lib/"'
            )
            print(f"[CACHE SAVED] libcint & TBLIS disimpan ke {cache_dir}", flush=True)

    if not Path("data/basis").exists() or not any(Path("data/basis").glob("*.gbs")):
        run_cmd("rm -rf /tmp/mshqc-basis && git clone --depth 1 https://github.com/syahrulhidayat/mshqc-basis.git /tmp/mshqc-basis")
        run_cmd("mkdir -p data/basis python/mshqc/basis && cp -rf /tmp/mshqc-basis/data/basis/* data/basis/ && cp -rf /tmp/mshqc-basis/data/basis/* python/mshqc/basis/")


def _detect_provider(arg_provider: str) -> str:
    if arg_provider != "auto":
        return arg_provider
    if Path("/content").exists() or "COLAB_RELEASE_TAG" in os.environ:
        return "google_colab"
    if Path("/kaggle").exists():
        return "kaggle"
    return "linux_cuda"


def _refresh_editable_import_path() -> None:
    """Segarkan sys.path & cache importlib setelah `pip install -e .` di proses yang sama."""
    import importlib
    import site

    py_src = str((Path.cwd() / "python").resolve())
    if Path(py_src).is_dir() and py_src not in sys.path:
        sys.path.insert(0, py_src)
    for sp in list(site.getsitepackages()) + [site.getusersitepackages()]:
        if sp and Path(sp).is_dir():
            site.addsitedir(sp)
    importlib.invalidate_caches()


def main() -> None:
    parser = argparse.ArgumentParser(description="mshqc CUDA FP64 Benchmark Runner (Colab A100 / Kaggle)")
    parser.add_argument("--mode", choices=["smoke", "heavy", "cpc_scaling"], default="cpc_scaling")
    parser.add_argument("--provider", choices=["auto", "google_colab", "kaggle", "linux_cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4, help="Jumlah thread CPU pembanding (default 4 agar sejajar CI)")
    parser.add_argument("--out-dir", default="/kaggle/working")
    parser.add_argument("--deps-cache-dir", default="", help="Folder cache opsional (mis. Google Drive) untuk libcint/TBLIS")
    parser.add_argument("--git-sha", default=os.environ.get("MSHQC_GIT_SHA", "local"))
    parser.add_argument("--require-gpu", default="", help="Wajibkan nama GPU mengandung substring ini (mis. A100)")
    args = parser.parse_args()

    provider = _detect_provider(args.provider)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.deps_cache_dir) if args.deps_cache_dir.strip() else None

    n_thr = str(max(1, int(args.cpu_threads)))
    os.environ["OMP_NUM_THREADS"] = n_thr
    os.environ["TBLIS_NUM_THREADS"] = n_thr
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_MAX_ACTIVE_LEVELS"] = "1"
    os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] = str(min(8, os.cpu_count() or 4))

    if shutil.which("nvidia-smi") is None:
        raise SystemExit("CUDA GPU tidak terdeteksi (nvidia-smi tidak tersedia). Aktifkan GPU runtime terlebih dahulu.")

    if args.require_gpu.strip():
        smi_gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
        ).strip()
        if args.require_gpu.strip().lower() not in smi_gpu.lower():
            raise SystemExit(
                f"GPU terdeteksi ({smi_gpu}) tidak cocok dengan --require-gpu={args.require_gpu!r}. "
                "Klik Runtime -> Disconnect and delete runtime lalu pilih A100 GPU."
            )

    ensure_native_deps(cache_dir=cache_dir)
    os.environ["MSHQC_BASIS_PATH"] = str(Path("data/basis").resolve())

    py = f'"{sys.executable}"'
    run_cmd(f'{py} -m pip install -q "nanobind>=1.9.0" pytest')
    run_cmd(f"CMAKE_BUILD_PARALLEL_LEVEL={os.environ['CMAKE_BUILD_PARALLEL_LEVEL']} {py} -m pip install --no-build-isolation --no-deps -e .")
    run_cmd(f"{py} -m pytest tests/test_thin_core_stage12_polish.py -v -s")

    _refresh_editable_import_path()
    import mshqc
    from mshqc.backends import enable_torch_backend, use_backend
    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU tidak terdeteksi oleh PyTorch. Aktifkan Runtime -> Change runtime type -> A100 GPU (Colab) atau GPU (Kaggle).")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    print(f"=== [{provider}] GPU Info: {gpu_name} ({gpu_total_gb:.1f} GB, CUDA {torch.version.cuda}, CPU threads={n_thr}) ===", flush=True)

    # Ukur throughput FP64 GEMM 4096x4096 (2x warmup + rata-rata 5x) untuk roofline CPC akurat
    n_gemm = 4096
    n_rep = 5
    a = torch.ones((n_gemm, n_gemm), dtype=torch.float64, device="cuda")
    b = torch.ones((n_gemm, n_gemm), dtype=torch.float64, device="cuda")
    for _ in range(2):
        _ = a @ b
    torch.cuda.synchronize()
    tg0 = time.perf_counter()
    for _ in range(n_rep):
        _ = a @ b
    torch.cuda.synchronize()
    fp64_tflops = (n_rep * 2.0 * (n_gemm ** 3)) / ((time.perf_counter() - tg0) * 1e12)
    del a, b
    torch.cuda.empty_cache()
    print(f"=== Measured FP64 GEMM 4096x4096 Roofline: {fp64_tflops:.3f} TFLOPS ===", flush=True)

    cuda_backend = enable_torch_backend(device="cuda", name="cuda", fallback_to_cpp=True)

    naphthalene = [
        ("C", 0.0000, 0.7100, 0.0), ("C", 0.0000, -0.7100, 0.0),
        ("C", 1.2430, 1.4040, 0.0), ("C", 2.4310, 0.7080, 0.0),
        ("C", 2.4310, -0.7080, 0.0), ("C", 1.2430, -1.4040, 0.0),
        ("C", -1.2430, 1.4040, 0.0), ("C", -2.4310, 0.7080, 0.0),
        ("C", -2.4310, -0.7080, 0.0), ("C", -1.2430, -1.4040, 0.0),
        ("H", 1.2450, 2.4900, 0.0), ("H", 3.3740, 1.2460, 0.0),
        ("H", 3.3740, -1.2460, 0.0), ("H", 1.2450, -2.4900, 0.0),
        ("H", -1.2450, 2.4900, 0.0), ("H", -3.3740, 1.2460, 0.0),
        ("H", -3.3740, -1.2460, 0.0), ("H", -1.2450, -2.4900, 0.0),
    ]
    anthracene = [
        ("C", 0.0000, 1.4050, 0.0), ("C", 0.0000, -1.4050, 0.0),
        ("C", 1.2200, 0.7150, 0.0), ("C", 1.2200, -0.7150, 0.0),
        ("C", -1.2200, 0.7150, 0.0), ("C", -1.2200, -0.7150, 0.0),
        ("C", 2.4650, 1.4050, 0.0), ("C", 2.4650, -1.4050, 0.0),
        ("C", 3.6550, 0.7100, 0.0), ("C", 3.6550, -0.7100, 0.0),
        ("C", -2.4650, 1.4050, 0.0), ("C", -2.4650, -1.4050, 0.0),
        ("C", -3.6550, 0.7100, 0.0), ("C", -3.6550, -0.7100, 0.0),
        ("H", 0.0000, 2.4900, 0.0), ("H", 0.0000, -2.4900, 0.0),
        ("H", 2.4650, 2.4900, 0.0), ("H", 2.4650, -2.4900, 0.0),
        ("H", 4.6000, 1.2500, 0.0), ("H", 4.6000, -1.2500, 0.0),
        ("H", -2.4650, 2.4900, 0.0), ("H", -2.4650, -2.4900, 0.0),
        ("H", -4.6000, 1.2500, 0.0), ("H", -4.6000, -1.2500, 0.0),
    ]

    systems = [
        ("C6H6 (114 BF, FC)", mshqc.molecule("C6H6"), "cc-pVDZ", True, True, True),
    ]
    if args.mode in {"heavy", "cpc_scaling"}:
        systems.append(("C10H8 (180 BF, FC)", mshqc.build_molecule(naphthalene, units="angstrom"), "cc-pVDZ", True, True, True))
    if args.mode == "cpc_scaling":
        systems.append(("C14H10 (246 BF, FC)", mshqc.build_molecule(anthracene, units="angstrom"), "cc-pVDZ", True, True, True))
        systems.append(("C6H6 (264 BF, FC)", mshqc.molecule("C6H6"), "cc-pVTZ", True, True, True))
        systems.append(("C10H8 (412 BF, FC)", mshqc.build_molecule(naphthalene, units="angstrom"), "cc-pVTZ", True, True, False))
    elif args.mode == "heavy":
        systems.append(("C6H6 (264 BF, FC)", mshqc.molecule("C6H6"), "cc-pVTZ", True, True, False))

    header_lines = [
        f"### mshqc v{mshqc.__version__} CUDA FP64 Benchmark ({gpu_name}, provider={provider}, mode={args.mode})",
        f"- **FP64 GEMM 4096 Throughput:** `{fp64_tflops:.3f} TFLOPS` | **VRAM:** `{gpu_total_gb:.1f} GB` | **CUDA:** `{torch.version.cuda}` | **CPU Threads:** `{n_thr}` | **Source:** `hybrid-v2@{args.git_sha[:10]}`",
        "",
        "| System | Basis | Nbf | t_RHF (CPU/GPU) | t_OMP2 (CPU/GPU) | t_LT-SOS (CPU/GPU) | Speedup LT-SOS | t_OMP3 (CPU/GPU) | Speedup OMP3 | |dE_max| | Peak VRAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    table_lines = []
    records = []

    def _flush_outputs() -> None:
        report_md = "\n".join(header_lines + table_lines) + "\n"
        payload = {
            "mshqc_version": str(mshqc.__version__),
            "git_sha": args.git_sha,
            "mode": args.mode,
            "provider": provider,
            "gpu_name": gpu_name,
            "gpu_vram_gb": round(gpu_total_gb, 2),
            "cpu_threads": int(n_thr),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "fp64_gemm_4096_tflops": round(fp64_tflops, 3),
            "platform": platform.platform(),
            "records": records,
            "markdown": report_md,
        }
        (out_dir / "cuda_gpu_benchmark_summary.md").write_text(report_md, encoding="utf-8")
        (out_dir / "cuda_gpu_benchmark_raw.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for label, mol, basis, fc, do_omp2, do_omp3 in systems:
        print(f"\n--- Running {label} [{basis}] (do_omp3={do_omp3}) ---", flush=True)
        calc_c = mshqc.MSHQCCalculator(mol, basis_name=basis, eri_method="df", freeze_core=fc)
        nbf = int(calc_c.basis.n_basis_functions())
        t0 = time.perf_counter(); scf_c = calc_c.run_scf(); t_rhf_c = time.perf_counter() - t0
        o2_c, t_o2_c = None, None
        if do_omp2:
            t0 = time.perf_counter(); o2_c = calc_c.run_omp2(scf_c, grad_thresh=1e-5); t_o2_c = time.perf_counter() - t0
        t0 = time.perf_counter(); lt_c = calc_c.run_lt_sos_omp2(scf_c, grad_thresh=1e-5); t_lt_c = time.perf_counter() - t0
        o3_c, t_o3_c = None, None
        if do_omp3:
            t0 = time.perf_counter(); o3_c = calc_c.run_omp3(scf_c, grad_thresh=1e-5); t_o3_c = time.perf_counter() - t0

        torch.cuda.reset_peak_memory_stats()
        calc_g = mshqc.MSHQCCalculator(mol, basis_name=basis, eri_method="df", freeze_core=fc)
        with use_backend("cuda"):
            t0 = time.perf_counter(); scf_g = calc_g.run_scf(); torch.cuda.synchronize(); t_rhf_g = time.perf_counter() - t0
            o2_g, t_o2_g = None, None
            if do_omp2:
                t0 = time.perf_counter(); o2_g = calc_g.run_omp2(scf_g, grad_thresh=1e-5); torch.cuda.synchronize(); t_o2_g = time.perf_counter() - t0
            t0 = time.perf_counter(); lt_g = calc_g.run_lt_sos_omp2(scf_g, grad_thresh=1e-5); torch.cuda.synchronize(); t_lt_g = time.perf_counter() - t0
            o3_g, t_o3_g = None, None
            if do_omp3:
                t0 = time.perf_counter(); o3_g = calc_g.run_omp3(scf_g, grad_thresh=1e-5); torch.cuda.synchronize(); t_o3_g = time.perf_counter() - t0

        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        peak_cpu_mb = peak_cpu_rss_mb()

        de_rhf = abs(scf_c.energy_total - scf_g.energy_total)
        de_lt = abs(lt_c.energy_total - lt_g.energy_total)
        de_o2 = abs(o2_c.energy_total - o2_g.energy_total) if (o2_c and o2_g) else 0.0
        de_o3 = abs(o3_c.energy_total - o3_g.energy_total) if (o3_c and o3_g) else 0.0
        de_max = max(de_rhf, de_o2, de_lt, de_o3)

        if de_rhf >= 1e-9:
            import numpy as np
            Bc = calc_c._get_ao_3index_factor(scf_c)
            Bg = calc_g._get_ao_3index_factor(scf_g)
            C_occ_dbg = np.ascontiguousarray(scf_c.C_alpha[:, :scf_c.n_occ_alpha])
            Jc_dbg, Kc_dbg = mshqc.kernels.build_jk_3c_rhf(Bc, C_occ_dbg, nbf)
            Jg_dbg, Kg_dbg = cuda_backend.build_jk_3c_rhf(Bg, C_occ_dbg, nbf)
            raise AssertionError(
                f"RHF CUDA parity mismatch: |dE|={de_rhf:.3e} | "
                f"E_cpu={scf_c.energy_total:.10f} (conv={scf_c.converged}, it={scf_c.iterations}) | "
                f"E_gpu={scf_g.energy_total:.10f} (conv={scf_g.converged}, it={scf_g.iterations}) | "
                f"max|Bc|={float(np.max(np.abs(Bc))):.3e} max|Bg|={float(np.max(np.abs(Bg))):.3e} "
                f"max|dB|={float(np.max(np.abs(Bc - Bg))):.3e} | "
                f"max|dJ|={float(np.max(np.abs(Jc_dbg - Jg_dbg))):.3e} "
                f"max|dK|={float(np.max(np.abs(Kc_dbg - Kg_dbg))):.3e}"
            )
        assert de_lt < 1e-9, f"LT-SOS-OMP2 CUDA parity mismatch: {de_lt}"
        if o2_c and o2_g:
            assert de_o2 < 1e-9, f"OMP2 CUDA parity mismatch: {de_o2}"
        if o3_c and o3_g:
            assert de_o3 < 1e-9, f"OMP3 CUDA parity mismatch: {de_o3}"

        sp_lt = t_lt_c / max(t_lt_g, 1e-6)
        o2_col = f"{t_o2_c:.2f}s / {t_o2_g:.2f}s" if (t_o2_c is not None and t_o2_g is not None) else "skip"
        if t_o3_c is not None and t_o3_g is not None:
            o3_col = f"{t_o3_c:.2f}s / {t_o3_g:.2f}s"
            sp_o3 = t_o3_c / max(t_o3_g, 1e-6)
            sp_col = f"{sp_o3:.2f}x"
        else:
            o3_col, sp_o3, sp_col = "skip", None, "-"

        row_md = (
            f"| {label} | {basis} | {nbf} | {t_rhf_c:.2f}s / {t_rhf_g:.2f}s | "
            f"{o2_col} | {t_lt_c:.2f}s / {t_lt_g:.2f}s | {sp_lt:.2f}x | {o3_col} | {sp_col} | "
            f"{de_max:.2e} | {peak_vram_mb:.1f} |"
        )
        table_lines.append(row_md)
        records.append({
            "label": label,
            "basis": basis,
            "nbf": nbf,
            "freeze_core": fc,
            "t_rhf_cpu": round(t_rhf_c, 4), "t_rhf_gpu": round(t_rhf_g, 4), "de_rhf": de_rhf,
            "t_omp2_cpu": round(t_o2_c, 4) if t_o2_c is not None else None,
            "t_omp2_gpu": round(t_o2_g, 4) if t_o2_g is not None else None,
            "de_omp2": de_o2,
            "t_lt_sos_cpu": round(t_lt_c, 4), "t_lt_sos_gpu": round(t_lt_g, 4), "de_lt_sos": de_lt,
            "t_omp3_cpu": round(t_o3_c, 4) if t_o3_c is not None else None,
            "t_omp3_gpu": round(t_o3_g, 4) if t_o3_g is not None else None,
            "de_omp3": de_o3,
            "speedup_omp2": round(t_o2_c / max(t_o2_g, 1e-6), 2) if (t_o2_c and t_o2_g) else None,
            "speedup_lt_sos": round(sp_lt, 2),
            "speedup_omp3": round(sp_o3, 2) if sp_o3 is not None else None,
            "peak_vram_mb": round(peak_vram_mb, 2),
            "peak_cpu_rss_mb": round(peak_cpu_mb, 2),
        })
        print(f"[DONE] {row_md}", flush=True)
        cuda_backend.clear_cache()
        _flush_outputs()

    print("\n" + (out_dir / "cuda_gpu_benchmark_summary.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
