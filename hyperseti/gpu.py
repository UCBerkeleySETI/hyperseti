"""Optional CuPy backend helpers for CPU/GPU interoperability."""

from __future__ import annotations

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:  # pragma: no cover
    cp = None
    HAS_CUPY = False


def require_cupy(feature: str = "GPU operations"):
    """Return the cupy module or raise a clear ImportError on CPU-only systems."""
    if not HAS_CUPY:
        raise ImportError(
            f"CuPy is required for {feature}. On a CUDA-capable machine, install a matching "
            f"CuPy wheel (e.g. 'pip install hyperseti[cuda12]' or 'conda install -c conda-forge cupy')."
        )
    return cp


def is_cupy_array(arr) -> bool:
    """Return True if arr is a cupy.ndarray."""
    return HAS_CUPY and isinstance(arr, cp.ndarray)


def to_numpy(arr) -> np.ndarray:
    """Convert a CuPy or array-like object to a NumPy ndarray without requiring CuPy."""
    if is_cupy_array(arr):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def as_gpu(arr):
    """Move an array to the GPU as a cupy.ndarray."""
    cupy = require_cupy("as_gpu")
    return cupy.asarray(arr)
