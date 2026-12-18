import time
from copy import deepcopy
import numpy as np
from astropy import units as u

from .data_array import DataArray
from .dimension_scale import ArrayBasedDimensionScale
from .filter import apply_boxcar
from .gpu import cp, is_cupy_array, require_cupy
from .log import get_logger

logger = get_logger('hyperseti.dedoppler')


def calc_delta_dd(data_array: DataArray) -> tuple[float, float]:
    """Compute minimum dedoppler drift delta (step size) for a given array.

    Args:
        data_array (DataArray): Data array with (time, beam_id, frequency) axes

    Returns:
        obs_len  (float): Observation length in seconds
        delta_dd (float): Minimum step size in dedoppler space (Hz/s)
    """
    obs_len = data_array.time.elapsed.to('s').value
    delta_dd = data_array.frequency.step.to('Hz').value / obs_len
    return obs_len, delta_dd


def calc_ndrift(data_array: DataArray, max_dd: u.Quantity) -> int:
    """Calculate the number of channels a drifting signal will cross.

    Args:
        data_array (DataArray): Data array with 'frequency' and 'time' dimensions
        max_dd (astropy.units.Quantity or float): Maximum drift rate (Hz/s)

    Returns:
        min_fdistance (int): Number of frequency channels spanned at drift rate max_dd
    """
    deltaf = data_array.frequency.step.to('Hz').value
    deltat = data_array.time.step.to('s').value
    max_dd = max_dd.to('Hz/s').value if isinstance(max_dd, u.Quantity) else max_dd
    n_int = data_array.shape[0]
    return int(np.abs(deltat * n_int * max_dd / deltaf))


def apply_boxcar_drift(data_array: DataArray) -> DataArray:
    """Apply boxcar filter to compensate for doppler smearing."""
    cupy = require_cupy("apply_boxcar_drift")

    logger.debug("apply_boxcar_drift: Applying moving average based on drift rate.")
    attrs = data_array.attrs
    drates = cupy.asarray(np.asarray(data_array.drift_rate))
    df = float(data_array.frequency.step.to('Hz').value)
    dt = float(attrs['integration_time'].to('s').value) / attrs['n_integration']

    smearing_nchan = cupy.abs(dt * drates / df).astype('int32')
    boxcars = map(int, list(cupy.asnumpy(cupy.unique(smearing_nchan))))
    for boxcar_size in boxcars:
        idxs = cupy.where(smearing_nchan == boxcar_size)
        logger.debug(f"boxcar_size: {boxcar_size}, dedopp idxs: {idxs}")
        if boxcar_size > 1:
            data_array.data[idxs] = apply_boxcar(
                data_array.data[idxs], boxcar_size=boxcar_size, axis=2, mode='gaussian'
            )
    return data_array


def plan_stepped(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.ndarray:
    """Create dedoppler plan where step size doubles after N_time."""
    reverse = N_dopp_lower > N_dopp_upper
    lo, hi = (N_dopp_upper, N_dopp_lower) if reverse else (N_dopp_lower, N_dopp_upper)

    n_max = max(abs(lo), abs(hi))
    stages, step, curval = [], 1, 0
    while curval <= n_max:
        stages.append(np.arange(N_time, dtype='int64') * step + curval)
        curval += N_time * step
        step *= 2
    pos = np.concatenate(stages)
    grid = np.concatenate([-pos, pos])

    steps = grid[(grid >= lo) & (grid <= hi)]
    steps = np.unique(np.concatenate([steps, [lo, hi]])).astype('int32')
    if reverse:
        steps = steps[::-1]
    return steps


def plan_optimal(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.ndarray:
    """Basic dedoppler plan to check every possible integer drift trial."""
    if N_dopp_upper >= N_dopp_lower:
        return np.arange(N_dopp_lower, N_dopp_upper + 1, dtype='int32')
    return np.arange(N_dopp_upper, N_dopp_lower + 1, dtype='int32')[::-1]


def dedoppler(data_array: DataArray, max_dd: u.Quantity, min_dd: u.Quantity = None,
              boxcar_size: int = 1, kernel: str = 'dedoppler',
              apply_smearing_corr: bool = False, plan: str = 'stepped',
              mm=None, mm_sc=None, blank_mask=None, min_valid: int = None) -> DataArray:
    """Apply brute-force dedoppler kernel to data.

    Args:
        data_array (DataArray): DataArray with shape (N_timestep, N_beam, N_channel)
        max_dd (astropy.Quantity or float): Maximum doppler drift in Hz/s to search out to.
        min_dd (astropy.Quantity or float): Minimum doppler drift to search (default -|max_dd|).
        boxcar_size (int): Boxcar width applied along frequency before dedoppler.
        kernel (str): 'dedoppler', 'kurtosis', or 'ddsk'.
        apply_smearing_corr (bool): Apply smearing boxcar correction after dedoppler.
        plan (str): Dedoppler plan to use. One of 'optimal' or 'stepped'.
        blank_mask (cp.ndarray): Optional boolean mask (time, beam, freq) of blanked samples to skip.
        min_valid (int): Minimum valid samples along a path before normalizing S/N (default max(1, (T+1)//2)).
    """
    cupy = require_cupy("dedoppler")
    from .kernels.dedoppler import DedopplerMan
    from .kernels.smear_corr import SmearCorrMan

    plans = {'optimal': plan_optimal, 'stepped': plan_stepped}
    if plan not in plans:
        raise ValueError(f"Unknown dedoppler plan '{plan}': expected one of {tuple(plans)}")

    max_dd_val = float(max_dd.to('Hz/s').value) if isinstance(max_dd, u.Quantity) else float(max_dd)
    if min_dd is None:
        if max_dd_val < 0:
            raise ValueError(
                f"dedoppler: max_dd ({max_dd_val}) must be non-negative when min_dd is None "
                "(pass min_dd explicitly for asymmetric negative ranges)"
            )
        min_dd = -abs(max_dd_val)
    else:
        logger.debug(f"dedoppler: Minimum dedoppler rate supplied: {min_dd} Hz/s")

    N_time, N_beam, N_chan = data_array.data.shape
    _, delta_dd = calc_delta_dd(data_array)

    dd_sign = 1.0 if delta_dd >= 0 else -1.0
    abs_dd = abs(delta_dd)
    min_dd_val = float(min_dd.to('Hz/s').value) if isinstance(min_dd, u.Quantity) else float(min_dd)
    if min_dd_val > max_dd_val:
        raise ValueError(f"dedoppler: min_dd ({min_dd_val}) > max_dd ({max_dd_val})")

    hi_i = int(np.floor(max_dd_val / abs_dd + 1e-9))
    lo_i = int(np.ceil(min_dd_val / abs_dd - 1e-9))
    if lo_i > hi_i:
        raise ValueError(
            f"dedoppler: no drift trials lie inside [{min_dd_val}, {max_dd_val}] Hz/s "
            f"(|delta_dd|={abs_dd:.6g} Hz/s)"
        )
    N_dopp_upper = int(dd_sign * hi_i)
    N_dopp_lower = int(dd_sign * lo_i)

    dd_shifts = plans[plan](N_time, N_dopp_lower, N_dopp_upper)
    logger.debug(
        "dedoppler: delta_dd={}, N_dopp_upper={}, N_dopp_lower={}, dd_shifts={}".format(
            delta_dd, N_dopp_upper, N_dopp_lower, dd_shifts
        )
    )

    dd_shifts_gpu = cupy.asarray(dd_shifts)
    N_dopp = len(dd_shifts)

    ddman = mm if isinstance(mm, DedopplerMan) else DedopplerMan()
    ddman.init(N_time, N_beam, N_chan, N_dopp, kernel=kernel)

    if kernel == 'ddsk':
        dedopp_gpu, dedopp_sk_gpu = ddman.execute(
            data_array, dd_shifts_gpu, boxcar_size, blank_mask=blank_mask, min_valid=min_valid
        )
    else:
        dedopp_gpu = ddman.execute(
            data_array, dd_shifts_gpu, boxcar_size, blank_mask=blank_mask, min_valid=min_valid
        )

    output_dims = ('drift_rate', 'beam_id', 'frequency')
    output_units = data_array.units
    output_scales = {
        'drift_rate': ArrayBasedDimensionScale('drift_rate', dd_shifts * delta_dd, 'Hz/s'),
        'beam_id': data_array.beam_id,
        'frequency': data_array.frequency,
    }

    # Exclude large GPU preprocess arrays when copying metadata to dedoppler output
    output_attrs = {k: deepcopy(v) for k, v in data_array.attrs.items() if k != 'preprocess'}
    output_attrs['boxcar_size'] = boxcar_size
    output_attrs['n_integration'] = N_time
    output_attrs['integration_time'] = data_array.time.elapsed
    output_attrs['time_start'] = data_array.time.time_start

    slice_info = data_array.slice_info
    parent_shape = data_array.parent_shape
    dedopp_array = DataArray(
        dedopp_gpu, output_dims, output_scales, output_attrs,
        units=output_units, slice_info=slice_info, parent_shape=parent_shape,
    )

    if apply_smearing_corr:
        logger.debug("dedoppler: Applying smearing correction")
        scman = mm_sc if isinstance(mm_sc, SmearCorrMan) else SmearCorrMan()
        scman.init(*dedopp_array.shape)
        dedopp_array = scman.execute(dedopp_array)

    if kernel == 'ddsk':
        dedopp_sk_array = DataArray(
            dedopp_sk_gpu, output_dims, output_scales, output_attrs,
            units=output_units, slice_info=slice_info, parent_shape=parent_shape,
        )
        return dedopp_array, dedopp_sk_array
    return dedopp_array


def dedoppler_simple(data_array: DataArray, drift_rate: u.Quantity) -> DataArray:
    """Simple dedoppler algorithm for removing a given drift rate via zero-padded integer shifts."""
    deltaf = float(data_array.frequency.step.to('Hz').value)
    deltat = float(data_array.time.step.to('s').value)
    dr_val = float(drift_rate.to('Hz/s').value) if isinstance(drift_rate, u.Quantity) else float(drift_rate)
    n_t, _, n_f = data_array.data.shape
    n_drift = int(round(deltat * n_t * dr_val / deltaf))

    xp = cp if is_cupy_array(data_array.data) else np
    out = xp.zeros_like(data_array.data)
    for ii in range(n_t):
        n_roll = int(round((ii / n_t) * n_drift))
        shift = -(n_roll - n_drift // 2)
        if shift == 0:
            out[ii] = data_array.data[ii]
        elif abs(shift) < n_f:
            if shift > 0:
                out[ii, :, shift:] = data_array.data[ii, :, :n_f - shift]
            else:
                out[ii, :, :n_f + shift] = data_array.data[ii, :, -shift:]
    data_array.data = out
    return data_array
