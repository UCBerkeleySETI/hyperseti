import cupy as cp
import numpy as np
import time
import pandas as pd

from astropy import units as u

from .data_array import DataArray
from .kernels.blank_hits import BlankHitsMan

#logging
from .log import get_logger
logger = get_logger('hyperseti.blanking')

def blank_edges(data_array: DataArray, n_chan: int) -> DataArray:
    """ Blank n_chan at edge of data array 
    Args:
        data_array (DataArray): Data array to blank extrema in 
        n_chan (int): Number of channels to blank on left and right side
    
    Returns:
        data (DataArray): blanked data array
    """
    data_array.data[..., :n_chan] = 0
    data_array.data[..., data_array.data.shape[-1] - n_chan:] = 0
    return data_array


def remove_dc_spike(data_array: DataArray, n_chan: int=1, n_avg: int=4, nfpc: int=None) -> DataArray:
    """ Replace the DC spike at the centre of each coarse channel

    FFT-based fine channelisation (e.g. rawspec) leaves a spike in the centre bin of
    every coarse channel. The n_chan bins centred on it are replaced, separately for
    each timestep and beam, by the mean of the n_avg bins on either side.

    Args:
        data_array (DataArray): Data array (time, beam_id, frequency), raw (not normalized)
        n_chan (int): Number of bins to replace, centred on the DC bin (seticore2 uses 31)
        n_avg (int): Number of bins either side used to compute the replacement value
        nfpc (int): Fine channels per coarse channel. Default: from header / known
                    Breakthrough Listen channelisations (see coarse_channel.get_nfpc)

    Returns:
        data_array (DataArray): data array with DC bins replaced
    """
    from .coarse_channel import get_nfpc, gulp_channel_offset
    if nfpc is None:
        nfpc = get_nfpc(data_array)
    if nfpc is None:
        logger.warning("remove_dc_spike: fine channels per coarse channel unknown "
                       "(set 'nfpc' in the file header or pass nfpc); skipping")
        return data_array

    d = data_array.data
    n_total = d.shape[-1]
    offset = gulp_channel_offset(data_array)
    half = n_chan // 2
    first_dc = (offset // nfpc) * nfpc + nfpc // 2
    for dc_abs in range(first_dc, offset + n_total + half, nfpc):
        dc = dc_abs - offset                         # DC bin relative to this gulp
        lo, hi = dc - half, dc - half + n_chan       # bins to replace: [lo, hi)
        if hi <= 0 or lo >= n_total:
            continue
        nb_lo = d[..., max(lo - n_avg, 0):max(lo, 0)]
        nb_hi = d[..., min(hi, n_total):min(hi + n_avg, n_total)]
        n_nb = nb_lo.shape[-1] + nb_hi.shape[-1]
        if n_nb == 0:
            continue
        fill = (nb_lo.sum(axis=-1) + nb_hi.sum(axis=-1)) / n_nb
        d[..., max(lo, 0):min(hi, n_total)] = fill[..., None]
    return data_array


def blank_extrema(data_array: DataArray, threshold: float, do_neg: bool=False) -> DataArray:
    """ Blank really bright things 
    
    Args:
        data_array (DataArray): Data array to blank extrema in 
        threshold (float): Values above which to blank as 'extrema'
        do_neg (bool): Blank less than negative threshold
    Returns:
        data (DataArray): blanked data array
    """
    to_blank = data_array.data > threshold
    data_array.data[to_blank] = 0
    if do_neg:
        to_blank = data_array.data < -threshold
        data_array.data[to_blank] = 0
    return data_array


def blank_hit(data_array: DataArray, f0: u.Quantity, drate: u.Quantity, padding: int=4) -> DataArray:
    """ Blank a hit in an array by setting its value to zero
    
    Args:
        data (DataArray): Data array (time. beam_id, frequency)
        metadata (dict): Metadata with frequency, time info
        f0 (astropy.Quantity): Frequency at t=0
        drate (astropy.Quantity): Drift rate to blank
        padding (int): number of channels to blank either side. 
    
    Returns:
        data (DataArray): blanked data array
    
    TODO: Add check if drate * time_step > padding
    """
    n_time, n_pol, n_chans = data_array.data.shape

    if isinstance(drate, u.Quantity):
        drate = drate.to('Hz/s').value
 
    f_step  = data_array.frequency.step.to('Hz').value
    t_step  = data_array.time.step.to('s').value

    i0 = data_array.frequency.index(f0)
    i_step = t_step * drate / f_step

    i_off  = (i_step * cp.arange(n_time) + i0).astype('int64')
    
    min_padding = int(abs(i_step) + 1)  # i_step == frequency smearing
    padding += min_padding 
    i_time = cp.arange(n_time, dtype='int64')
    for p_off in range(padding):
        data_array.data[i_time, :, i_off] = 0
        data_array.data[i_time, :, i_off - p_off] = 0
        data_array.data[i_time, :, i_off + p_off] = 0
    return data_array


def blank_hits(data_array: DataArray, df_hits: pd.DataFrame, padding: int=4) -> DataArray:
    """ Blank all hits in a data_array 
    Calls blank_hit() iteratively
    Args:
        data_array (DataArray): data array to apply blanking to
        df_hits (pd.DataFrame): pandas dataframe of hits to blank
    
    Returns:
        data_array (DataArray): Blanked data array
    """
    for idx, row in df_hits.iterrows():
        f0, drate = float(row['f_start']), float(row['drift_rate'])
        box_width = int(row['boxcar_size'])
        data_array = blank_hit(data_array, f0, drate, padding=padding+box_width)
    return data_array

def blank_hits_gpu(data_array: DataArray, df_hits: pd.DataFrame, padding: int=4, mm: BlankHitsMan=None) -> DataArray:
    """ Blank all hits in a data_array 
    Calls blank_hit() iteratively
    Args:
        data_array (DataArray): data array to apply blanking to
        df_hits (pd.DataFrame): pandas dataframe of hits to blank
        padding (int): Extra padding around hit, in channels
        mm (BlankHitsMan): Pre-initialized kernel manager (optional)
    
    Returns:
        data_array (DataArray): Blanked data array

    Notes:
        Each hit is blanked only in the beam it was found in (df_hits['beam_idx']).
    """
    
    # Setup grid and block dimensions
    if df_hits is None:
        return data_array
    else:
        N_blank   = len(df_hits)
        N_threads = np.min((N_blank, 1024))
        N_grid    = N_blank // N_threads
        if N_blank % N_threads != 0:
            N_grid += 1
        logger.debug(f"blank_hits: Kernel shape (grid, block) {(N_grid, ), (N_threads,)}")

        # Kernel blanks in place on a dense float32 (T, B, F) buffer; no-op for such cupy data
        d_gpu = cp.ascontiguousarray(cp.asarray(data_array.data), dtype=cp.float32)
        N_time, N_beam, N_chan = d_gpu.shape

        cidxs_gpu = cp.asarray(df_hits['gulp_channel_idx'], dtype='int32')
        #boxcar_size_gpu = cp.asarray(df_hits['boxcar_size'], dtype='int32')
        N_pad_lower = cp.asarray(df_hits['extent_lower'], dtype='int32') - padding
        N_pad_upper = cp.asarray(df_hits['extent_upper'], dtype='int32') + padding

        #logger.debug(N_pad_lower)
        #logger.debug(N_pad_upper)

        # Convert drift rate (Hz/s) into total channel drift over N_time steps, the dedoppler
        # kernel's shift (can't use driftrate_idx in case they used 'stepped'). Rounding the
        # *total* shift keeps the blanked path on the hit; rounding channels per timestep
        # (as before) let fractional drift rates wander off the track.
        df, dt = data_array.frequency.step.to('Hz').value, data_array.time.step.to('s').value
        dd_shift_gpu = cp.asarray(np.round(df_hits['drift_rate'].to_numpy() * N_time * dt / df), dtype='int32')

        if isinstance(mm, BlankHitsMan):
            bm = mm
        else:
            bm = BlankHitsMan()
        bm.init(N_time, N_beam, N_chan, N_blank)
        # Beam each hit was found in (older hit tables without beam_idx -> beam 0)
        if 'beam_idx' in df_hits.columns:
            beam_gpu = cp.asarray(df_hits['beam_idx'], dtype='int32')
        else:
            beam_gpu = cp.zeros(N_blank, dtype='int32')
        bm.execute(d_gpu, cidxs_gpu, dd_shift_gpu, N_pad_lower, N_pad_upper, beam_gpu)

        data_array.data = d_gpu
        return data_array