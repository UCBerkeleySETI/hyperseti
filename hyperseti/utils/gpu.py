"""Optional CuPy backend helpers for CPU/GPU interoperability."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from inspect import signature
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


def _ensure_cupy_cache_writable() -> None:
    """Point CUPY_CACHE_DIR at a temp dir when $HOME is read-only (e.g. sandboxes)."""
    if os.environ.get('CUPY_CACHE_DIR'):
        return
    try:
        cache_dir = Path.home() / '.cupy' / 'kernel_cache'
        if not cache_dir.exists():
            os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        uid = getattr(os, 'getuid', lambda: 0)()
        os.environ['CUPY_CACHE_DIR'] = str(Path(tempfile.gettempdir()) / f'hyperseti-cupy-{uid}')


_ensure_cupy_cache_writable()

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


def require_jetsum(lorentzian: bool = False) -> ModuleType:
    """Return the jetsum module, used by ``dedoppler.kernel: jetsum``, or raise a clear ImportError.

    Args:
        lorentzian (bool): Also require what ``dedoppler.jetsum.lorentzian`` needs.

    Returns:
        ModuleType: the imported ``jetsum`` module.

    Raises:
        ImportError: if jetsum is not installed, is older than version 0.5.0, or has no Lorentzian
            search that accepts blanked samples when ``lorentzian`` is set.
    """
    try:
        import jetsum
    except ImportError as err:
        raise ImportError(
            "dedoppler.kernel 'jetsum' needs the ESAM package jetsum. Install it with "
            "'pip install jetsum', or set dedoppler.kernel to 'ddsk' "
            "(--kernel ddsk), which does not need it."
        ) from err
    if not hasattr(jetsum.MaskBank, 'to_tracks'):       # new in 0.5.0
        raise ImportError(f"dedoppler.kernel 'jetsum' needs jetsum 0.5.0 or later, not {jetsum.__version__}")
    if lorentzian:
        # Added after 0.5.0 without a new version number, so look for the feature itself
        plan = getattr(jetsum, 'LorentzianPlan', None)
        if plan is None or 'valid' not in signature(plan.execute).parameters:
            raise ImportError("dedoppler.jetsum.lorentzian needs a jetsum whose LorentzianPlan accepts blanked samples, "
                              "newer than the one installed. Update it with "
                              "'pip install --upgrade jetsum'.")
    return jetsum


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


def array_module(arr: Any) -> ModuleType:
    """Return ``cupy`` if ``arr`` is a CuPy array, else ``numpy``.

    Args:
        arr (Any): Array to inspect.

    Returns:
        ModuleType: ``cupy`` or ``numpy``.
    """
    return cp if is_cupy_array(arr) else np


def uniform_filter1d_for(arr: Any) -> Callable[..., Any]:
    """Return ``uniform_filter1d`` (``cupyx.scipy.ndimage`` or ``scipy.ndimage``) for ``arr``.

    Args:
        arr (Any): Array whose backend selects the implementation.

    Returns:
        callable: Matching 1D uniform filter function.
    """
    if is_cupy_array(arr):
        from cupyx.scipy.ndimage import uniform_filter1d
        return uniform_filter1d
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d


def as_gpu_list(gpu_id: int | str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Normalise a GPU spec (int, list, or '0,1' string) to a list of ints.

    Args:
        gpu_id (int, list, tuple, str or None): GPU index, sequence of indexes, or a
            comma-separated string. ``None`` means GPU 0.

    Returns:
        list[int]: Non-empty list of GPU indexes.

    Raises:
        ValueError: If the specification yields no GPU indexes.
    """
    if gpu_id is None:
        return [0]
    if isinstance(gpu_id, (list, tuple)):
        gpus = [int(g) for g in gpu_id]
    elif isinstance(gpu_id, str):
        gpus = [int(g) for g in gpu_id.split(',') if g.strip() != '']
    else:
        gpus = [int(gpu_id)]
    if not gpus:
        raise ValueError("gpu_id must specify at least one GPU")
    return gpus
