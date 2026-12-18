""" Frequency-axis filters used in the search, as pure array functions

Each function takes and returns a NumPy or CuPy array (same backend in and out) and has
no other inputs, so it maps directly onto a block in another framework:

* boxcar_filter(data, width, axis, norm): moving boxcar along one axis.
* matched_filter_norm(boxcar_size, n_smear): the normalisation of the combined
  signal-width and smearing boxcar used on dedoppler planes
  (see hyperseti.dedoppler.apply_matched_filter, which runs it as one CUDA kernel).

apply_boxcar() is the older interface, kept for compatibility.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.ndimage import uniform_filter1d as _cpu_uniform_filter1d

from .gpu import is_cupy_array
from .log import get_logger

logger = get_logger('hyperseti.filter')

if TYPE_CHECKING:
    import cupy as cp

BOXCAR_NORMS = ('sum', 'mean', 'unit_noise')


def _uniform_filter1d(data: np.ndarray | cp.ndarray) -> Callable:
    """Return the uniform_filter1d function (cupyx or scipy) matching the backend of data."""
    if is_cupy_array(data):
        from cupyx.scipy.ndimage import uniform_filter1d
        return uniform_filter1d
    return _cpu_uniform_filter1d


def boxcar_filter(data: np.ndarray | cp.ndarray, width: int, axis: int = -1,
                  norm: str = 'unit_noise', mode: str = 'reflect') -> np.ndarray | cp.ndarray:
    """ Moving boxcar of ``width`` samples along ``axis``.

    Args:
        data (np.ndarray or cp.ndarray): input array (not modified).
        width (int): boxcar width in samples (1 returns the input unchanged).
        axis (int): axis to filter along.
        norm (str): 'sum' (moving sum), 'mean' (moving mean), or 'unit_noise' (moving sum
            divided by sqrt(width), so white noise keeps unit variance and a signal
            ``width`` samples wide gains sqrt(width) in S/N).
        mode (str): edge handling, as scipy.ndimage ('reflect', 'constant', 'nearest', ...).

    Returns:
        np.ndarray or cp.ndarray: filtered array, same backend and shape as data.

    Raises:
        ValueError: if norm is not one of BOXCAR_NORMS, or width < 1.
    """
    if norm not in BOXCAR_NORMS:
        raise ValueError(f"boxcar_filter: norm must be one of {BOXCAR_NORMS}, got {norm!r}")
    width = int(width)
    if width < 1:
        raise ValueError(f"boxcar_filter: width must be >= 1, got {width}")
    if width == 1:
        return data
    out = _uniform_filter1d(data)(data, size=width, axis=axis, mode=mode)
    if norm == 'sum':
        out = out * width
    elif norm == 'unit_noise':
        out = out * float(np.sqrt(width))
    return out


def boxcar_smear_sumsq(boxcar_size: int, n_smear: int | np.ndarray) -> np.ndarray:
    """Sum of squared weights of a B-channel boxcar convolved with an S-channel boxcar.

    The convolution of two unit boxcars of lengths a <= b is a trapezoid with ramps
    1, 2, ..., a-1 on each side and a plateau of height a and length b - a + 1, so
    sum(w^2) = 2 * sum_{i<a} i^2 + a^2 (b - a + 1). Dividing the filtered sum by
    sqrt(sum(w^2)) keeps white noise at unit variance, so S/N stays calibrated when
    boxcar trials and the smearing correction are combined. For S = 1 this is B, and
    for B = 1 it is S (the separate normalisations used before).

    Args:
        boxcar_size (int): signal-width boxcar B, in channels (values below 1 are treated as 1).
        n_smear (int or np.ndarray): smearing boxcar S, in channels; scalar or one value per
            drift trial.

    Returns:
        np.ndarray: sum of squared weights (float64), same shape as n_smear.
    """
    s = np.asarray(n_smear, dtype='float64')
    b = float(max(int(boxcar_size), 1))
    lo, hi = np.minimum(s, b), np.maximum(s, b)
    ramp = (lo - 1) * lo * (2 * lo - 1) / 3.0
    return ramp + lo * lo * (hi - lo + 1)


def matched_filter_norm(boxcar_size: int, n_smear: int | np.ndarray) -> np.ndarray:
    """ 1 / sqrt(sum of squared weights) of a boxcar_size boxcar convolved with an n_smear boxcar.

    Multiplying the convolved moving sum by this keeps white noise at unit variance.

    Args:
        boxcar_size (int): signal-width boxcar, in channels.
        n_smear (int or np.ndarray): smearing boxcar, in channels; scalar or one value per
            drift trial.

    Returns:
        np.ndarray: normalisation factor (float64), same shape as n_smear.
    """
    return 1.0 / np.sqrt(boxcar_smear_sumsq(boxcar_size, n_smear))


def apply_boxcar(data: np.ndarray | cp.ndarray, boxcar_size: int = 1, axis: int = 1,
                 mode: str = 'gaussian') -> np.ndarray | cp.ndarray:
    """ Apply moving boxcar filter (older interface to boxcar_filter).

    Unlike boxcar_filter, the edges are zero-padded, and for 'mean' and 'gaussian' each
    output sample is rescaled by the fraction of the window that lies inside the array,
    so edge samples are not biased low.

    Args:
        data (np.ndarray or cp.ndarray): Data to apply boxcar to.
        boxcar_size (int): Size of boxcar filter, in samples (<= 1 returns data unchanged).
        axis (int): Axis along which to filter.
        mode (str): 'sum', 'mean', or 'gaussian' (moving sum / sqrt(boxcar_size), as
            boxcar_filter norm 'unit_noise').

    Returns:
        np.ndarray or cp.ndarray: Data after boxcar filtering, same backend as the input.

    Raises:
        RuntimeError: if mode is not 'sum', 'mean' or 'gaussian'.
    """
    logger.debug(f"apply_boxcar: Running boxcar mode {mode} with size {boxcar_size}")
    if mode not in ('sum', 'mean', 'gaussian'):
        raise RuntimeError("Unknown mode. Only modes sum, mean or gaussian supported.")
    boxcar_size = int(boxcar_size)
    if boxcar_size <= 1 or data.ndim == 0 or data.shape[axis] == 0:
        return data

    t0 = time.time()
    if is_cupy_array(data):
        from .gpu import cp as xp
        from cupyx.scipy.ndimage import uniform_filter1d
    else:
        xp = np
        uniform_filter1d = _cpu_uniform_filter1d

    ax = axis % data.ndim
    n = data.shape[ax]
    out_dtype = data.dtype if xp.issubdtype(data.dtype, xp.floating) else xp.float32

    # Zero-padded constant boundary avoids reflecting edge samples and inflating edge noise by sqrt(2).
    data = uniform_filter1d(data, size=boxcar_size, axis=ax, mode='constant', cval=0.0)
    if mode == 'sum':
        data = data * boxcar_size
    else:
        # Exact fraction of the boxcar window that falls inside [0, n) at each channel
        frac = uniform_filter1d(
            xp.ones(n, dtype=xp.float32), size=boxcar_size, mode='constant', cval=0.0
        )
        frac = xp.maximum(frac, xp.float32(1e-12))
        if mode == 'gaussian':
            scale_1d = xp.sqrt(xp.float32(boxcar_size) / frac)
        else:  # 'mean'
            scale_1d = xp.float32(1.0) / frac
        shape = [1] * data.ndim
        shape[ax] = n
        data = data * scale_1d.astype(out_dtype, copy=False).reshape(shape)
    t1 = time.time()
    logger.debug(f"apply_boxcar: Filter time: {(t1-t0)*1e3:2.2f}ms")

    return data

