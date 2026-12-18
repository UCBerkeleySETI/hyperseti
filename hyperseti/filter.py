import time
import numpy as np
from scipy.ndimage import uniform_filter1d as _cpu_uniform_filter1d

from .gpu import is_cupy_array
from .log import get_logger

logger = get_logger('hyperseti.filter')


def apply_boxcar(data, boxcar_size: int=1, axis: int=1, mode: str='gaussian'):
    """ Apply moving boxcar filter and renormalise by sqrt(boxcar_size)

    Boxcar applies a moving MEAN to the data.
    Optionally apply sqrt(N) factor to keep stdev of gaussian noise constant.

    Args:
        data (np.ndarray or cp.ndarray): Data to apply boxcar to
        boxcar_size (int): Size of boxcar filter
        axis (int): Axis along which to filter
        mode (str): Choose one of 'sum', 'mean', 'gaussian'.
                    Where gaussian multiplies by sqrt(N) to maintain
                    stdev of Gaussian noise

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

