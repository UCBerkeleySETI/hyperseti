"""Noise statistics shared by the normalization, spectral kurtosis and hit-feature code."""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from .gpu import array_module

if TYPE_CHECKING:
    import cupy as cp

    from ..core.data_array import DataArray

# Scale factor converting median absolute deviation to Gaussian standard deviation
MAD_TO_STD = 1.4826


def sk_offset(data_array: DataArray, xp: ModuleType | None = None) -> np.ndarray | cp.ndarray | None:
    """Return per-channel ``level / scale`` offset from ``attrs['preprocess']``, or ``None``.

    Divides safely (0 where ``scale == 0`` or non-finite) so normalized data can be
    reconstructed up to scale as ``normalized + sk_offset`` for spectral kurtosis.

    Args:
        data_array (DataArray): DataArray whose ``attrs.get('preprocess')`` may contain
            ``'level'`` and ``'scale'``.
        xp (module, optional): Target array module (``numpy`` or ``cupy``). Defaults to
            ``array_module(data_array.data)``.

    Returns:
        np.ndarray | cp.ndarray | None: Contiguous float32 array of shape ``(B, F)``
        (or matching ``level``), or ``None`` if preprocess level/scale are absent.
    """
    pp = data_array.attrs.get('preprocess', None)
    if pp is None or 'level' not in pp or 'scale' not in pp:
        return None
    if xp is None:
        xp = array_module(data_array.data)
    lvl_raw, scl_raw = pp['level'], pp['scale']
    cached = pp.get('_sk_offset_cache')
    if cached is not None:
        # Compare the arrays themselves: an id() can be reused once an array is freed
        cached_xp, cached_level, cached_scale, cached_offset = cached
        if cached_xp == xp.__name__ and cached_level is lvl_raw and cached_scale is scl_raw:
            return cached_offset
    lvl = xp.asarray(lvl_raw, dtype=xp.float32)
    scl = xp.asarray(scl_raw, dtype=xp.float32)
    if xp is np:
        with np.errstate(divide='ignore', invalid='ignore'):
            off = np.where(scl != 0, lvl / scl, np.float32(0.0))
    else:
        off = xp.where(scl != 0, lvl / scl, xp.float32(0.0))
    off = xp.nan_to_num(off, nan=0.0, posinf=0.0, neginf=0.0)
    off = xp.ascontiguousarray(off, dtype=xp.float32)
    pp['_sk_offset_cache'] = (xp.__name__, lvl_raw, scl_raw, off)
    return off


def n_accumulations(data_array: DataArray) -> int:
    """Number of accumulations per time sample, N_acc = max(1, round(2 * tsamp * |foff|)).

    Same convention as sk_flag and the DDSK kernel (and seticore2's
    n_dof = 2 * n_sti). For Gaussian noise, SK computed with this N_acc is ~1.

    Args:
        data_array (DataArray): data with a frequency dimension. tsamp is the time step
            (s) if there is a ``time`` dimension, else ``attrs['integration_time'] /
            attrs['n_integration']``; foff is the frequency step (Hz).

    Returns:
        int: N_acc, at least 1.
    """
    if 'time' in data_array.dims:
        tsamp = float(data_array.time.step.to('s').value)
    else:
        tsamp = float(data_array.attrs['integration_time'].to('s').value) / data_array.attrs['n_integration']
    df = abs(float(data_array.frequency.step.to('Hz').value))
    return max(1, int(round(2.0 * tsamp * df)))


def _robust_stats(x: np.ndarray | cp.ndarray, noise: str) -> tuple:
    """Return (centre, spread) of x using 'std' (mean/std) or 'mad' (median/1.4826*MAD)."""
    xp = array_module(x)
    if noise == 'mad':
        med = xp.median(x)
        return med, MAD_TO_STD * xp.median(xp.abs(x - med))
    elif noise == 'std':
        return xp.mean(x), xp.std(x)
    raise ValueError(f"Unknown noise estimator '{noise}': use 'std' or 'mad'")
