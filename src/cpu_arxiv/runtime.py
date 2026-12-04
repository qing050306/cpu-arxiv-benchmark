"""Set native thread limits before loading numerical libraries."""
import os
import platform
import sys
from importlib import metadata


def configure_environment(blas_threads=1, openmp_threads=1):
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = str(blas_threads)
    os.environ["OMP_NUM_THREADS"] = str(openmp_threads)
    os.environ["MPLBACKEND"] = "Agg"


def check_versions(expected):
    actual = {name: metadata.version(name) for name in expected}
    bad = {name: (expected[name], actual[name]) for name in expected if expected[name] != actual[name]}
    if bad:
        raise RuntimeError("Install the pinned environment; version mismatches: " + str(bad))
    return {"python": platform.python_version(), "platform": platform.system(), "machine": platform.machine(),
            "logical_cpus": os.cpu_count(), "packages": actual}


def native_thread_status(blas_threads, openmp_threads):
    import numpy as np
    from threadpoolctl import threadpool_info
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    np.ones((8, 8)) @ np.ones((8, 8))
    pools = threadpool_info()
    blas = None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel.GetModuleHandleW.restype = wintypes.HMODULE
        handle = kernel.GetModuleHandleW("openblas.dll")
        if handle:
            library = ctypes.CDLL("openblas.dll", handle=handle)
            library.openblas_get_num_threads.restype = ctypes.c_int
            library.openblas_get_config.restype = ctypes.c_char_p
            blas = {"num_threads": library.openblas_get_num_threads(),
                    "configuration": library.openblas_get_config().decode("utf-8")}
    if blas is None:
        found = [p for p in pools if p.get("internal_api") == "openblas"]
        if found:
            if any(p["num_threads"] != blas_threads for p in found):
                raise RuntimeError("Not all OpenBLAS libraries use the requested limit.")
            blas = {"num_threads": found[0]["num_threads"], "version": found[0].get("version")}
    effective = _openmp_effective_n_threads()
    if blas is None or blas["num_threads"] != blas_threads or effective != openmp_threads:
        raise RuntimeError(f"Native thread mismatch: BLAS={blas}, OpenMP={effective}; expected {blas_threads}/{openmp_threads}")
    # Library paths can contain user names; publish only library metadata.
    safe_pools = [{k: p.get(k) for k in ["user_api", "internal_api", "num_threads", "version", "prefix"]} for p in pools]
    return {"openblas": blas, "effective_openmp_threads": effective, "pools": safe_pools}

