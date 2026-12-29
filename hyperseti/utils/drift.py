"""Drift paths: the one definition of which channel a drifting signal is in at each time step.

Used by the dedoppler, blanking, hit-feature, output and plotting code.
"""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u

if TYPE_CHECKING:
    import cupy as cp

    from ..core.data_array import DataArray


def drift_denominator(n_time: int) -> int:
    """Number of sample intervals a drift path spans: max(n_time - 1, 1).

    hyperseti defines a drift path by its total channel shift between the centres of the
    first and last time samples, which are (n_time - 1) * tsamp apart. The drift-rate grid
    step is therefore foff / ((n_time - 1) * tsamp), as in bliss and the Taylor-tree codes
    (which use their padded length). Every integer shift then ends on a distinct channel,
    and the reported drift rate is the slope of the path that was summed.

    Args:
        n_time (int): Number of time samples.

    Returns:
        int: Number of sample intervals, at least 1.
    """
    return max(int(n_time) - 1, 1)


def drift_offsets(shift: int | np.ndarray | cp.ndarray, t: int | np.ndarray | cp.ndarray,
                  n_time: int, xp: ModuleType = np) -> np.ndarray | cp.ndarray:
    """Channel offset of a drift path at timestep(s) t: round(shift * t / (n_time - 1)).

    Rounded half away from zero, so paths are symmetric in the sign of the shift. This is
    the single definition used by the dedoppler, blanking and hit-feature kernels.

    Args:
        shift (int or array): Total channel shift between first and last time samples.
        t (int or array): Timestep index(es); broadcast against ``shift``.
        n_time (int): Number of timesteps.
        xp (module): Array module (numpy or cupy).

    Returns:
        np.ndarray | cp.ndarray: int64 channel offset(s), from module ``xp``.
    """
    den = drift_denominator(n_time)
    shift = xp.asarray(shift, dtype='int64')
    t = xp.asarray(t, dtype='int64')
    return xp.sign(shift) * ((xp.abs(shift) * t + den // 2) // den)


def drift_to_shift(drift_rate: float | np.ndarray, n_time: int, tsamp_s: float,
                   foff_hz: float) -> np.ndarray:
    """Convert drift rate(s) in Hz/s to total channel shift(s) over the drift path.

    Args:
        drift_rate (float or array): Drift rate(s) in Hz/s.
        n_time (int): Number of time samples.
        tsamp_s (float): Time sample length in s.
        foff_hz (float): Channel width in Hz (signed).

    Returns:
        np.ndarray: int64 shift(s) in channels between the first and last time samples,
        rounded to the nearest integer (0-d for scalar input).
    """
    return np.round(np.asarray(drift_rate, dtype='float64') * drift_denominator(n_time) * tsamp_s / foff_hz
                    ).astype('int64')


def calc_delta_dd(data_array: DataArray) -> tuple[float, float]:
    """Compute minimum dedoppler drift delta (step size) for a given array.

    Args:
        data_array (DataArray): Data array with (time, beam_id, frequency) axes

    Returns:
        (float, float): ``(path_len, delta_dd)``. ``path_len`` is the time between the
        first and last sample centres, (N - 1) * tsamp, in s; ``delta_dd`` is the minimum
        step size in dedoppler space, foff / path_len, in Hz/s (signed like foff).
    """
    n_time = data_array.shape[data_array.dims.index('time')] if 'time' in data_array.dims else data_array.shape[0]
    path_len = drift_denominator(n_time) * data_array.time.step.to('s').value
    delta_dd = data_array.frequency.step.to('Hz').value / path_len
    return path_len, delta_dd


def calc_ndrift(data_array: DataArray, max_dd: u.Quantity | float) -> int:
    """Calculate the number of channels a drifting signal will cross.

    Args:
        data_array (DataArray): Data array with 'frequency' and 'time' dimensions
        max_dd (astropy.units.Quantity or float): Maximum drift rate (Hz/s)

    Returns:
        int: Number of frequency channels spanned at drift rate max_dd (rounded up)
        between the first and last time samples.
    """
    deltaf = data_array.frequency.step.to('Hz').value
    deltat = data_array.time.step.to('s').value
    max_dd = max_dd.to('Hz/s').value if isinstance(max_dd, u.Quantity) else max_dd
    n_int = drift_denominator(data_array.shape[0])
    return int(np.ceil(np.abs(deltat * n_int * max_dd / deltaf)))


def auto_min_fdistance(data_array: DataArray, max_dd: float, min_dd: float | None = None) -> int:
    """Default minimum channel spacing between hits: ceil(1.25 * channels spanned at max |drift|)."""
    dd_abs = max(abs(float(max_dd or 0.0)), abs(float(min_dd)) if min_dd is not None else 0.0)
    return int(np.ceil(1.25 * calc_ndrift(data_array, dd_abs)))
