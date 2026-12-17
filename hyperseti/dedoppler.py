import cupy as cp
import numpy as np
import time
import os
import sys
from copy import deepcopy

from astropy import units as u

from .kernels.dedoppler import DedopplerMan
from .kernels.smear_corr import SmearCorrMan

from .filter import apply_boxcar
from .data_array import from_metadata, DataArray
from .dimension_scale import DimensionScale, ArrayBasedDimensionScale

#logging
from .log import get_logger
logger = get_logger('hyperseti.dedoppler')

def calc_delta_dd(data_array: DataArray) -> (float, float):
    """ Compute minimum dedoppler drift delta (Step size) for a given array
    
    Args:
        data_array (DataArray): Data array with (time, beam_id, frequency) axes
    
    Returns:
        obs_len  (float): Observation length in seconds
        delta_dd (float): Minimum step size in dedoppler space
     """
    obs_len  = data_array.time.elapsed.to('s').value
    delta_dd = data_array.frequency.step.to('Hz').value / obs_len  # e.g. 2.79 Hz / 300 s = 0.0093 Hz/s
    return obs_len, delta_dd


def calc_ndrift(data_array: DataArray, max_dd: u.Quantity) -> int:
    """ Calculate the number of channels a drifting signal will cross 

    Args:
        data_array (DataArray): Data array with 'frequency' and 'time' dimensions)
        max_dd (astropy.units.Quantity): Maximum drift rate to consider (in Hz/s)

    Returns:
        min_fdistance (int): Number of frequency channels spanned by a signal with
                             drift rate equal to max_dd
    """
    deltaf = data_array.frequency.step.to('Hz').value
    deltat = data_array.time.step.to('s').value
    max_dd = max_dd.to('Hz/s').value if isinstance(max_dd, u.Quantity) else max_dd
    n_int  = data_array.shape[0]

    min_fdistance = int(np.abs(deltat * n_int * max_dd / deltaf))
    return min_fdistance


def apply_boxcar_drift(data_array: DataArray):
    """ Apply boxcar filter to compensate for doppler smearing
    
    An optimal boxcar is applied per row of drift rate. This retrieves
    a sensitivity increase of sqrt(boxcar_size) for a smeared signal.
    (Still down a sqrt(boxcar_size) compared to no smearing case).
    
    Args:
        data_array (DataArray): Array to apply boxcar filters to
    
    Returns:
         data_array (DataArray): Array with boxcar filters applied.
    """
    logger.debug(f"apply_boxcar_drift: Applying moving average based on drift rate.")
    metadata = data_array.metadata
    
    # Note: dedoppler array no longer has time dimensions, so need to read
    # metadata stores in attributes (integration_time and n_integration)
    drates = cp.asarray(data_array.drift_rate.data)
    df = data_array.frequency.step.to('Hz').value
    dt = metadata['integration_time'].to('s').value / metadata['n_integration']

    # Compute smearing (array of n_channels smeared for given driftrate)
    smearing_nchan = cp.abs(dt * drates / df).astype('int32')
    smearing_nchan_max = cp.asnumpy(cp.max(smearing_nchan))

    # Apply boxcar filter to compensate for smearing
    boxcars = map(int, list(cp.asnumpy(cp.unique(smearing_nchan))))
    for boxcar_size in boxcars:
        idxs = cp.where(smearing_nchan == boxcar_size)
        # 1. uniform_filter1d computes mean. We want sum, so *= boxcar_size
        # 2. we want noise to stay the same, so divide by sqrt(boxcar_size)
        # combined 1 and 2 give aa sqrt(2) factor
        logger.debug(f"boxcar_size: {boxcar_size}, dedopp idxs: {idxs}")
        if boxcar_size > 1:
            data_array.data[idxs] = uniform_filter1d(data_array.data[idxs], size=boxcar_size, axis=2) * np.sqrt(boxcar_size)
    return data_array


def plan_stepped(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.array:
    """ Create dedoppler plan where step size doubles after N_time
    
    This plan is good for large drift rate search ranges, as it requires
    log2(N) fewer trials.  

    The trials are drawn from a grid symmetric about zero: N_time trials with
    step 1, then N_time with step 2, then step 4, and so on. Only the trials
    within [N_dopp_lower, N_dopp_upper] are kept, and the two limits themselves
    are always included, so the plan covers the requested range and never
    searches beyond it.
    
    Args:
        N_time (int): Number of time integrations in data array
        N_dopp_lower (int): Minimum drift rate correction in # channels
        N_dopp_upper (int): Maximum drift rate correction in # channels
    
    Returns
        steps (np.array): Numpy array of dedoppler trials as integer steps,
                          ascending, or descending if N_dopp_lower > N_dopp_upper
    """
    reverse = N_dopp_lower > N_dopp_upper
    lo, hi = (N_dopp_upper, N_dopp_lower) if reverse else (N_dopp_lower, N_dopp_upper)

    # Build the positive half of the stepped grid until it reaches past the
    # largest |limit|; the last stage generally overshoots, so it is clipped below
    n_max = max(abs(lo), abs(hi))
    stages, step, curval = [], 1, 0
    while curval <= n_max:
        stages.append(np.arange(N_time, dtype='int64') * step + curval)
        curval += N_time * step
        step *= 2
    pos = np.concatenate(stages)
    grid = np.concatenate([-pos, pos])

    # Keep only in-range trials, plus the limits so the range edges are searched
    steps = grid[(grid >= lo) & (grid <= hi)]
    steps = np.unique(np.concatenate([steps, [lo, hi]])).astype('int32')
    if reverse:
        steps = steps[::-1]
    return steps


def plan_optimal(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.array:
    """ Basic dedoppler plan to check every possible drift correction 
    
    Args:
        N_time (int): Number of time integrations in data array
        N_dopp_lower (int): Minimum drift rate correction in # channels
        N_dopp_upper (int): Maximum drift rate correction in # channels
    
    Returns:
        dd_shifts (np.array): Array of dedoppler trials as integer steps
    """
    if N_dopp_upper > N_dopp_lower:
        dd_shifts      = np.arange(N_dopp_lower, N_dopp_upper + 1, dtype='int32')
    else:
        dd_shifts      = np.arange(N_dopp_upper, N_dopp_lower + 1, dtype='int32') [::-1]
    return dd_shifts


def dedoppler(data_array: DataArray, max_dd: u.Quantity, min_dd: u.Quantity=None, boxcar_size: int=1, 
              kernel: str='dedoppler', apply_smearing_corr: bool=False, plan: str='stepped',
              mm: DedopplerMan=None, mm_sc: SmearCorrMan=None) -> DataArray:
    """ Apply brute-force dedoppler kernel to data
    
    Args:
        data_array (DataArray): DataArray with shape (N_timestep, N_beam, N_channel)
        max_dd (astropy.Quantity): Maximum doppler drift in Hz/s to search out to.
        min_dd (astropy.Quantity): Minimum doppler drift to search. 
                                   If set to None (default), it will use -max_dd (not 0)!
        kernel (str): 'dedoppler' or 'kurtosis' or 'ddsk'
        plan (str): Dedoppler plan to use. One of 'full' or 'stepped'
    
    Dedoppler plans:
        'optimal':    Does every possible trial between min_dd and max_dd
        'stepped': Doubles trial after every N_time, based on data_array shape 
                   E.g. for N_time = 2 trials are [0, 1, 2, 4, 8, 16, ..]
    
    Returns:
        dedopp_array (DataArray): Array of dedoppler space data
        dedopp_sk_array (DataArray): If kernel='ddsk', a dedopp_sk DataArray is also returned
    """
   
    t0 = time.time()

    metadata = deepcopy(data_array.metadata)

    if min_dd is None:
        min_dd = np.abs(max_dd) * -1
    else:
        logger.debug(f"dedoppler: Minimum dedoppler rate supplied: {min_dd} Hz/s")
    
    # Compute minimum possible drift (delta_dd)
    N_time, N_beam, N_chan = data_array.data.shape
    obs_len, delta_dd = calc_delta_dd(data_array)
    
    # Compute dedoppler shift schedules
    # Round each limit inward (floor for max_dd, ceil for min_dd, in units of
    # |delta_dd|) so no trial lies outside [min_dd, max_dd], then apply the sign
    # of delta_dd. int() truncation is not enough: it rounds a positive min_dd
    # (or negative max_dd) outward. The 1e-9 guards against float round-off.
    dd_sign, abs_dd = np.sign(delta_dd), np.abs(delta_dd)
    max_dd_val = max_dd.to('Hz/s').value if isinstance(max_dd, u.Quantity) else max_dd
    min_dd_val = min_dd.to('Hz/s').value if isinstance(min_dd, u.Quantity) else min_dd
    N_dopp_upper   = int(dd_sign * np.floor(max_dd_val / abs_dd + 1e-9))
    N_dopp_lower   = int(dd_sign * np.ceil(min_dd_val / abs_dd - 1e-9))

    if max_dd == 0 and min_dd is None:
        dd_shifts = np.array([0], dtype='int32')
    else:
        plans = {'optimal': plan_optimal,
                 'stepped': plan_stepped}

        plan_func = plans.get(plan)
        dd_shifts = plan_func(N_time, N_dopp_lower, N_dopp_upper)
    
    # No sign correction is needed for a negative frequency step: delta_dd takes
    # the sign of the frequency step, so N_dopp_upper/lower (and the plan) already
    # flip sign, and drift_rate = dd_shifts * delta_dd matches the kernel, which
    # moves dd_shifts channels in channel-index order over the observation.

    logger.debug("dedoppler: delta_dd={}, N_dopp_upper={}, N_dopp_lower={}, dd_shifts={}"
                 .format(delta_dd, N_dopp_upper, N_dopp_lower, dd_shifts))

    dd_shifts_gpu  = cp.asarray(dd_shifts)
    N_dopp = len(dd_shifts)
    
    # Run dedoppler kernel
    if isinstance(mm, DedopplerMan):
        ddman = mm
    else:
        ddman = DedopplerMan()
    ddman.init(N_time, N_beam, N_chan, N_dopp, kernel=kernel)

    if kernel == 'ddsk':
        dedopp_gpu, dedopp_sk_gpu = ddman.execute(data_array, dd_shifts_gpu, boxcar_size)
    else:
        dedopp_gpu = ddman.execute(data_array, dd_shifts_gpu, boxcar_size)

    # Create output DataArray
    output_dims = ('drift_rate', 'beam_id', 'frequency')
    output_units = data_array.units

    output_scales = {
        'drift_rate': ArrayBasedDimensionScale('drift_rate', dd_shifts * delta_dd, 'Hz/s'),
        'beam_id': data_array.beam_id,
        'frequency': data_array.frequency
        }

    output_attrs = deepcopy(data_array.attrs)
    output_attrs['boxcar_size'] = boxcar_size
    output_attrs['n_integration'] = N_time
    output_attrs['integration_time'] = data_array.time.elapsed
    output_attrs['time_start'] = data_array.time.time_start     # astropy Time of first sample

    # need to pass on slice_info and parent_shape if they are set on the input array
    slice_info   = data_array.slice_info
    parent_shape = data_array.parent_shape
    dedopp_array = DataArray(dedopp_gpu, output_dims, output_scales, output_attrs,
                             units=output_units, slice_info=slice_info, parent_shape=parent_shape)

    #logger.debug("metadata={}".format(metadata))

    if apply_smearing_corr:
        # Note: do not apply smearing corr to DDSK
        logger.debug(f"dedoppler: Applying smearing correction")

        # Initialize SmearCorrManager
        if isinstance(mm_sc, SmearCorrMan):
            scman = mm_sc
        else:
            scman = SmearCorrMan()
        scman.init(*dedopp_array.shape)

        dedopp_array = scman.execute(dedopp_array)

    if kernel == 'ddsk':
        dedopp_sk_array = DataArray(dedopp_sk_gpu, output_dims, output_scales, output_attrs, 
                                    units=output_units, slice_info=slice_info, parent_shape=parent_shape)
        return dedopp_array, dedopp_sk_array
    else:
        return dedopp_array


def dedoppler_simple(data_array: DataArray, drift_rate: u.Quantity):
    """ Simple dedoppler algorithm for removing a given drift rate
    
    Args:
        data_array (DataArray): Data with (time, beam, frequency) axes
        drift_rate (Quantity | float): Drift rate to compensate for
    
    Returns:
        data_array (DataArray): Dedoppler'd data array
    """


    n_drift = calc_ndrift(data_array, drift_rate)
    n_t     = data_array.data.shape[0]
    
    for bb in range(data_array.data.shape[1]):
        for ii in range(1, n_t):
            n_roll = int((ii / n_t) * n_drift)
            data_array.data[ii, bb] = np.roll(data_array.data[ii, bb], n_roll - n_drift // 2)

    return data_array