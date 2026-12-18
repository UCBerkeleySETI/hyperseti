""" Frequency-axis filters used in the search, as pure array functions

Each function takes and returns a NumPy or CuPy array (same backend in and out) and has
no other inputs, so it maps directly onto a block in another framework:

* boxcar_filter(data, width, axis, norm): moving boxcar along one axis.
* matched_filter_norm(boxcar_size, n_smear): the normalisation of the combined
  signal-width and smearing boxcar used on dedoppler planes
  (see hyperseti.dedoppler.apply_matched_filter, which runs it as one CUDA kernel).

apply_boxcar() is the older interface, kept for compatibility.
"""
import time
import numpy as np
from scipy.ndimage import uniform_filter1d as _cpu_uniform_filter1d

from .gpu import is_cupy_array
from .log import get_logger

logger = get_logger('hyperseti.filter')

BOXCAR_NORMS = ('sum', 'mean', 'unit_noise')


def _uniform_filter1d(data):
    if is_cupy_array(data):
        from cupyx.scipy.ndimage import uniform_filter1d
        return uniform_filter1d
    return _cpu_uniform_filter1d


def boxcar_filter(data, width: int, axis: int = -1, norm: str = 'unit_noise', mode: str = 'reflect'):
    """ Moving boxcar of `width` samples along `axis`.

    Args:
        data (np.ndarray or cp.ndarray): input array (not modified)
        width (int): boxcar width in samples (1 returns the input unchanged)
        axis (int): axis to filter along
        norm (str): 'sum' (moving sum), 'mean' (moving mean), or 'unit_noise' (moving sum
                    divided by sqrt(width), so white noise keeps unit variance and a signal
                    `width` samples wide gains sqrt(width) in S/N)
        mode (str): edge handling, as scipy.ndimage ('reflect', 'constant', 'nearest', ...)

    Returns:
        Filtered array, same backend and shape as data.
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


def boxcar_smear_sumsq(boxcar_size: int, n_smear) -> np.ndarray:
    """Sum of squared weights of a B-channel boxcar convolved with an S-channel boxcar.

    The convolution of two unit boxcars of lengths a <= b is a trapezoid with ramps
    1, 2, ..., a-1 on each side and a plateau of height a and length b - a + 1, so
    sum(w^2) = 2 * sum_{i<a} i^2 + a^2 (b - a + 1). Dividing the filtered sum by
    sqrt(sum(w^2)) keeps white noise at unit variance, so S/N stays calibrated when
    boxcar trials and the smearing correction are combined. For S = 1 this is B, and
    for B = 1 it is S (the separate normalisations used before).
    """
    s = np.asarray(n_smear, dtype='float64')
    b = float(max(int(boxcar_size), 1))
    lo, hi = np.minimum(s, b), np.maximum(s, b)
    ramp = (lo - 1) * lo * (2 * lo - 1) / 3.0
    return ramp + lo * lo * (hi - lo + 1)


def matched_filter_norm(boxcar_size: int, n_smear) -> np.ndarray:
    """ 1 / sqrt(sum of squared weights) of a boxcar_size boxcar convolved with an n_smear boxcar.

    Multiplying the convolved moving sum by this keeps white noise at unit variance.
    """
    return 1.0 / np.sqrt(boxcar_smear_sumsq(boxcar_size, n_smear))


def apply_boxcar(data, boxcar_size: int = 1, axis: int = 1, mode: str = 'gaussian'):
    """ Apply moving boxcar filter (older interface to boxcar_filter).

    Args:
        data (np.ndarray or cp.ndarray): Data to apply boxcar to
        boxcar_size (int): Size of boxcar filter
        axis (int): Axis along which to filter
        mode (str): 'sum', 'mean', or 'gaussian' (= boxcar_filter norm 'unit_noise')

    Returns:
        data (np.ndarray or cp.ndarray): Data after boxcar filtering.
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

