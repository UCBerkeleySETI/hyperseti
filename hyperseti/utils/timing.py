from __future__ import annotations

from functools import wraps
import time
from typing import Any, Callable

from .gpu import HAS_CUPY, cp, require_cupy

# Logging
from .log import get_logger
logger      = get_logger('hyperseti.utils')
time_logger = get_logger('hyperseti.timer')

def attach_gpu_device(new_id: int) -> None:
    """ On demand, switch to GPU ID new_id.

    Queries the active CUDA device and switches only when ``new_id`` differs from it.

    Args:
        new_id (int): Integer ID of GPU to bind to

    Raises:
        ImportError: If CuPy is not available (from require_cupy).
        Exception: Whatever CuPy raises if the device cannot be selected; it is
            logged and re-raised.
    """
    cupy = require_cupy("attach_gpu_device")
    try:
        cur_id = cupy.cuda.Device().id
        if new_id == cur_id:
            logger.debug(f"attach_gpu_device: Already using GPU ({new_id})")
        else:  # pragma: no cover
               # (can't run unit test on single-GPU systems)
            cupy.cuda.Device(new_id).use()
            logger.info(f"attach_gpu_device: Using device ID ({new_id})")
    except Exception:  # pragma: no cover
        logger.error(f"attach_gpu_device: cp.cuda.Device({new_id}).use() FAILED!")
        try:
            cur_id = cupy.cuda.Device().id
            logger.warning(f"attach_gpu_device: Will continue to use current device ID ({cur_id})")
        except Exception:
            pass
        raise


def timeme(func: Callable[..., Any]) -> Callable[..., Any]:
    """ Timing decorator 

    Logs the wall-clock time of each call to the ``hyperseti.timer`` logger at INFO
    level. If CuPy is available and timer logging is enabled, the null stream is
    synchronised before and after the call so that queued GPU work is included in the time.

    Usage::

        from hyperseti.utils.log import get_logger
        get_logger('hyperseti.timer', 'info')

        @timeme
        def do_something(x):
            return x

    Args:
        func (callable): Function to time.

    Returns:
        callable: Wrapped function with the same signature and return value.
    """
    import logbook

    @wraps(func)    # keep the wrapped function's name, docstring and signature (for help() and autodoc)
    def wrapper(*arg, **kwargs) -> Any:
        """Call func, logging how long it took."""
        if time_logger.level > logbook.INFO:
            return func(*arg, **kwargs)
        if HAS_CUPY:
            try:
                cp.cuda.Stream.null.synchronize()
            except cp.cuda.runtime.CUDARuntimeError:
                pass
        t1 = time.perf_counter()
        res = func(*arg, **kwargs)
        if HAS_CUPY:
            try:
                cp.cuda.Stream.null.synchronize()
            except cp.cuda.runtime.CUDARuntimeError:
                pass
        tt = time.perf_counter() - t1
        time_logger.info(f"Time taken: {func.__name__}, {tt:.3f} s")
        return res
    return wrapper