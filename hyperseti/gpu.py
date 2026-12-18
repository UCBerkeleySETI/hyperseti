"""Optional CuPy backend helpers for CPU/GPU interoperability."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:  # pragma: no cover
    cp = None
    HAS_CUPY = False


def require_cupy(feature: str = "GPU operations") -> ModuleType:
    """Return the cupy module or raise a clear ImportError on CPU-only systems.

    Args:
        feature (str): name of the feature that needs CuPy, used in the error message.

    Returns:
        ModuleType: the imported ``cupy`` module.

    Raises:
        ImportError: if CuPy is not installed.
    """
    if not HAS_CUPY:
        raise ImportError(
            f"CuPy is required for {feature}. On a CUDA-capable machine, install a matching "
            f"CuPy wheel (e.g. 'pip install hyperseti[cuda12]' or 'conda install -c conda-forge cupy')."
        )
    return cp


def is_cupy_array(arr: Any) -> bool:
    """Return True if arr is a cupy.ndarray.

    Args:
        arr (Any): object to test. Always False when CuPy is not installed.

    Returns:
        bool: True if ``arr`` is a ``cupy.ndarray``.
    """
    return HAS_CUPY and isinstance(arr, cp.ndarray)


def to_numpy(arr: Any) -> np.ndarray:
    """Convert a CuPy or array-like object to a NumPy ndarray without requiring CuPy.

    Args:
        arr (Any): CuPy array (copied from the GPU) or any array-like accepted by
            ``np.asarray`` (NumPy arrays are returned without a copy).

    Returns:
        np.ndarray: the data as a NumPy array in host memory.
    """
    if is_cupy_array(arr):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def as_gpu(arr: Any) -> cp.ndarray:
    """Move an array to the GPU as a cupy.ndarray.

    Args:
        arr (Any): NumPy array or array-like (a CuPy array is returned without a copy).

    Returns:
        cp.ndarray: the data in GPU memory.

    Raises:
        ImportError: if CuPy is not installed.
    """
    cupy = require_cupy("as_gpu")
    return cupy.asarray(arr)
