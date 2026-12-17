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
    t0 = time.time()
    if is_cupy_array(data):
        from cupyx.scipy.ndimage import uniform_filter1d
    else:
        uniform_filter1d = _cpu_uniform_filter1d

    # This keeps stdev noise the same instead of decreasing by sqrt(N)
    data = uniform_filter1d(data, size=boxcar_size, axis=axis)
    if mode == 'gaussian':
        data = data * float(np.sqrt(boxcar_size))
    elif mode == 'sum':
        data = data * boxcar_size
    t1 = time.time()
    logger.debug(f"apply_boxcar: Filter time: {(t1-t0)*1e3:2.2f}ms")

    return data

