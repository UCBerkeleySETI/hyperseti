from functools import wraps
from inspect import signature
from astropy.units import Unit, Quantity
import numpy as np
import pandas as pd
import copy
import time
from typing import Any, Callable

from .data_array import DataArray, from_metadata, split_metadata
from .dimension_scale import DimensionScale, TimeScale
from .gpu import HAS_CUPY, cp, require_cupy

current_gpu_id = 0

# Logging
from .log import get_logger
logger      = get_logger('hyperseti.utils')
time_logger = get_logger('hyperseti.timer')

def attach_gpu_device(new_id: int) -> None:
    """ On demand, switch to GPU ID new_id.

    Does nothing (apart from logging) if ``new_id`` is already the current device.

    Args:
        new_id (int): Integer ID of GPU to bind to

    Raises:
        ImportError: If CuPy is not available (from require_cupy).
        Exception: Whatever CuPy raises if the device cannot be selected; it is
            logged and re-raised.
    """
    global current_gpu_id
    cp = require_cupy("attach_gpu_device")
    try:
        if new_id == current_gpu_id:
            logger.info(f"attach_gpu_device: Already using GPU ({new_id})")
        else: #pragma: no cover
              # (can't run unit test on single-GPU systems)
            cp.cuda.Device(new_id).use()
            logger.info(f"attach_gpu_device: Using device ID ({new_id})")
            current_gpu_id = new_id
    except: #pragma: no cover
        cur_id = cp.cuda.Device().id
        logger.error("attach_gpu_device: attach_gpu_device: cp.cuda.Device({}).use() FAILED!".format(new_id))
        logger.warning("attach_gpu_device: Will continue to use current device ID ({})".format(cur_id))
        raise


def timeme(func: Callable[..., Any]) -> Callable[..., Any]:
    """ Timing decorator 

    Logs the wall-clock time of each call to the ``hyperseti.timer`` logger at INFO
    level. If CuPy is available, the null stream is synchronised before and after the
    call so that queued GPU work is included in the time.

    Usage::

        from hyperseti.log import get_logger
        get_logger('hyperseti.timer', 'info')

        @timeme
        def do_something(x):
            return x

    Args:
        func (callable): Function to time.

    Returns:
        callable: Wrapped function with the same signature and return value.
    """
    @wraps(func)    # keep the wrapped function's name, docstring and signature (for help() and autodoc)
    def wrapper(*arg, **kwargs) -> Any:
        """Call func, logging how long it took."""
        if HAS_CUPY:
            try:
                cp.cuda.Stream.null.synchronize()
            except Exception:
                pass
        t1 = time.perf_counter()
        res = func(*arg, **kwargs)
        if HAS_CUPY:
            try:
                cp.cuda.Stream.null.synchronize()
            except Exception:
                pass
        tt = time.perf_counter() - t1
        time_logger.info(f"Time taken: {func.__name__}, {tt:.3f} s")
        return res
    return wrapper