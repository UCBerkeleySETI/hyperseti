"""Noise statistics shared by the normalization, spectral kurtosis and hit-feature code."""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from .gpu import array_module

if TYPE_CHECKING:
    import cupy as cp
    import pandas as pd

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


def compute_sk(s1: np.ndarray | cp.ndarray, s2: np.ndarray | cp.ndarray,
               n: int | float | np.ndarray | cp.ndarray, n_acc: int | float,
               xp: ModuleType | None = None) -> np.ndarray | cp.ndarray:
    """Nita & Gary (2010) spectral kurtosis from sums ``(s1, s2)``, sample count ``n``, and ``n_acc``.

    Computes ``(n * n_acc + 1) / (n - 1) * (n * s2 / s1**2 - 1)`` and returns NaN where
    ``n <= 1`` or ``s1 == 0``. Works on both NumPy and CuPy arrays.
    """
    if xp is None:
        xp = array_module(s1)
    n_arr = xp.asarray(n, dtype=xp.float64)
    denom_n = xp.where(n_arr > 1.0, n_arr - 1.0, xp.nan)
    denom_s = xp.where(s1 != 0.0, s1 * s1, xp.nan)
    if xp is np:
        with np.errstate(divide='ignore', invalid='ignore'):
            return (n_arr * float(n_acc) + 1.0) / denom_n * (n_arr * s2 / denom_s - 1.0)
    return (n_arr * float(n_acc) + 1.0) / denom_n * (n_arr * s2 / denom_s - 1.0)


def resolve_sk_column(df: pd.DataFrame, prefer: str = 'hit_sk',
                      sk_col: str | None = 'auto',
                      require_finite: bool = False) -> str | None:
    """Resolve which spectral kurtosis column (``'hit_sk'`` or ``'ddsk'``) to use, or ``None``.

    Args:
        df (pd.DataFrame): Hit table to inspect.
        prefer (str): Preferred column when ``sk_col == 'auto'`` (``'hit_sk'`` or ``'ddsk'``).
        sk_col (str or None): ``'auto'`` to try preferred then fallback, an explicit column
            name, or ``None`` to disable SK lookup.
        require_finite (bool): If True, require at least one finite numeric value in the column.
    """
    if sk_col is None:
        return None
    if sk_col == 'auto':
        candidates = ('hit_sk', 'ddsk') if prefer == 'hit_sk' else ('ddsk', 'hit_sk')
    else:
        candidates = (sk_col,)
    for col in candidates:
        if col in df.columns:
            if not require_finite:
                return col
            import pandas as pd
            vals = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype='float64')
            if np.isfinite(vals).any():
                return col
    return None


def robust_stats(x: np.ndarray | cp.ndarray, noise: str) -> tuple:
    """Return (centre, spread) of x using 'std' (mean/std) or 'mad' (median/1.4826*MAD)."""
    xp = array_module(x)
    if noise == 'mad':
        med = xp.median(x)
        return med, MAD_TO_STD * xp.median(xp.abs(x - med))
    elif noise == 'std':
        return xp.mean(x), xp.std(x)
    raise ValueError(f"Unknown noise estimator '{noise}': use 'std' or 'mad'")
