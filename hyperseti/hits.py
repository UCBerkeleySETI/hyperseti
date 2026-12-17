from copy import deepcopy
import cupy as cp
import numpy as np
import time
import pandas as pd
import os

from astropy import units as u

from .kernels.peak_finder import peak_find, PeakFinderMan

from .data_array import DataArray
from .blanking import blank_hit, blank_hits

#logging
from .log import get_logger
logger = get_logger('hyperseti.hits')


def create_empty_hits_table(sk_col: bool=False):
    """ Create empty pandas dataframe for hit data

    Args:
        sk_col (bool): Include a dedoppler spectral kurtosis column (DDSK)

    Notes:
        Columns are:
            Driftrate (float64): Drift rate in Hz/s
            f_start (float64): Frequency in MHz at start time
            snr (float64): Signal to noise ratio for detection.
            driftrate_idx (int): Index of array corresponding to driftrate
            channel_idx (int): Index of frequency channel for f_start
            beam_idx (int): Index of beam in which found
            boxcar_size (int): Size of boxcar applied to data

    Returns:
        hits (pd.DataFrame): Data frame with columns as above.
    """
    # Create empty dataframe
    cols = {'drift_rate': pd.Series([], dtype='float64'),
                          'f_start': pd.Series([], dtype='float64'),
                          'snr': pd.Series([], dtype='float64'),
                          'driftrate_idx': pd.Series([], dtype='int'),
                          'channel_idx': pd.Series([], dtype='int'),
                          'beam_idx': pd.Series([], dtype='int'),
                          'boxcar_size': pd.Series([], dtype='int'),
                         }
    if sk_col:
        cols['ddsk'] = pd.Series([], dtype='float64')
    hits = pd.DataFrame(cols)
    return hits


def merge_hits(hitlist: pd.DataFrame):
    """ Group hits corresponding to different boxcar widths and return hit with max SNR

    Greedy merge in descending SNR order: the strongest remaining hit is kept, and
    every remaining hit in the same beam with
        |driftrate_idx diff| <= max(boxcar_a, boxcar_b) + 1  and
        |channel_idx diff|   <= max(boxcar_a, boxcar_b) + 1
    is dropped. Repeat until no hits remain.

    Args:
        hitlist (pd.DataFrame): List of hits

    Returns:
        hitlist (pd.DataFrame): Abridged list of hits after merging, sorted by
                                descending SNR (original index retained)
    """
    t0 = time.time()
    if len(hitlist) <= 1:
        return hitlist.sort_values('snr', ascending=False)

    snr  = hitlist['snr'].to_numpy()
    didx = hitlist['driftrate_idx'].to_numpy(dtype='int64')
    cidx = hitlist['channel_idx'].to_numpy(dtype='int64')
    box  = hitlist['boxcar_size'].to_numpy(dtype='int64')
    if 'beam_idx' in hitlist.columns:
        beam = hitlist['beam_idx'].to_numpy(dtype='int64')
    else:
        beam = np.zeros(len(hitlist), dtype='int64')

    # Sort by (beam, channel): each hit's possible neighbours then form one contiguous
    # slice, as two hits can only merge if |dchan| <= max(box) + 1 <= radius.
    order  = np.lexsort((cidx, beam))
    cidx_s, didx_s, box_s = cidx[order], didx[order], box[order]
    radius = int(box.max()) + 1
    # Combined sort key; beams are spaced far enough apart that windows never cross a beam
    beam_gap = int(cidx.max() - cidx.min()) + 2 * radius + 1
    key = beam[order] * beam_gap + (cidx_s - cidx.min())
    lo = np.searchsorted(key, key - radius, side='left')
    hi = np.searchsorted(key, key + radius, side='right')

    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))              # original row -> sorted position
    rank  = np.argsort(-snr, kind='stable')         # visit hits in descending SNR
    alive = np.ones(len(order), dtype=bool)         # indexed by sorted position
    keep  = []
    for i in rank:
        s = pos[i]
        if not alive[s]:
            continue
        keep.append(i)
        a, b = lo[s], hi[s]
        tol = np.maximum(box_s[a:b], box_s[s]) + 1
        matched = (np.abs(didx_s[a:b] - didx_s[s]) <= tol) & (np.abs(cidx_s[a:b] - cidx_s[s]) <= tol)
        alive[a:b] &= ~matched

    hits = hitlist.iloc[keep].copy()
    t1 = time.time()
    logger.debug(f"merge_hits: Merged {len(hitlist)} -> {len(hits)}, elapsed time: {(t1-t0)*1e3:2.2f}ms")

    return hits


def get_signal_extent(data, d0: int, p0: int, g0: int, threshold: float=10, max_extent: int=512):
    """ Find the extent (bandwidth) of a signal - simplified version

    Args:
        data (cp.ndarray): Data array (dedopp, beam_idx, channel)
        g0 (int): Gulp index (channel)
        d0 (int): Dedoppler index
        p0 (int): beam index (pol)
        threshold (float): S/N threshold to use for signal > threshold criterion
        max_extent (int): Maximum search extent in channels

    Returns:
        edge_l, edge_u (int, int): Lower and upper offsets before threshold
    """

    if data[d0, p0, g0] < threshold:
        raise RuntimeError("Signal < threshold. Check indexing is correct")

    N_chan = data.shape[2]

    # Search upper edge with bounds checking
    search_upper = min(g0 + max_extent, N_chan)
    upper_slice = data[d0, p0, g0:search_upper]
    above_thresh_u = upper_slice > threshold

    if isinstance(upper_slice, cp.ndarray):
        above_thresh_u = cp.asnumpy(above_thresh_u)

    # Find first False (below threshold)
    if not above_thresh_u.all():
        edge_u = np.argmin(above_thresh_u)
    else:
        edge_u = len(upper_slice)

    # Search lower edge with bounds checking
    search_lower = max(g0 - max_extent, 0)
    lower_slice = data[d0, p0, search_lower:g0+1]  # +1 to include g0
    above_thresh_l = lower_slice > threshold

    if isinstance(lower_slice, cp.ndarray):
        above_thresh_l = cp.asnumpy(above_thresh_l)

    # Find last False (below threshold) by searching backwards
    if not above_thresh_l.all():
        edge_l = len(lower_slice) - 1 - np.argmin(above_thresh_l[::-1])
        edge_l = search_lower + edge_l - g0
    else:
        edge_l = search_lower - g0

    return edge_l, edge_u


def get_signal_extents(dedopp_array: DataArray, hits: pd.DataFrame, threshold: int=10) -> (np.ndarray, np.ndarray):
    """ Find the extent (bandwidth) of hits

    Args:
        dedopp_array (DataArray): Data array (dedopp, beam_idx, channel)
        hits (pd.DataFrame)

    Returns:
        edges_l, edges_u (np.array, np.array): Lower and upper offsets before threshold
    """

    edges_l = np.zeros(len(hits), dtype='int32')
    edges_u = np.zeros(len(hits), dtype='int32')
    d_col = hits['driftrate_idx']
    p_col = hits['beam_idx']
    g_col = hits['gulp_channel_idx']

    for ii in range(len(hits)):
        logger.debug(d_col[ii], p_col[ii], g_col[ii], dedopp_array.data[d_col[ii], p_col[ii], g_col[ii]])
        e_l, e_u = get_signal_extent(dedopp_array.data, d_col[ii], p_col[ii], g_col[ii], threshold=threshold)
        edges_l[ii] = e_l
        edges_u[ii] = e_u

    return edges_l, edges_u


def _add_hit_extent_columns(hits: pd.DataFrame, dedopp_array: DataArray) -> pd.DataFrame:
    """ Add start/end time, duration, end frequency and coarse channel columns

    Columns added:
        t_start (float64): MJD of first sample
        t_end (float64): MJD at end of last sample
        duration (float64): Observation length spanned by the hit (s), N_time * tsamp
        f_end (float64): Frequency (MHz) at t_end, f_start + drift_rate * duration
        coarse_channel (int32): Coarse channel number (-1 if unknown)
        coarse_channel_idx (int32): Channel index within coarse channel (-1 if unknown)
    """
    from .coarse_channel import get_nfpc
    attrs = dedopp_array.attrs
    duration = attrs['integration_time'].to('s').value
    if 'time_start' in attrs:
        t0 = attrs['time_start'].mjd
        hits['t_start'] = t0
        hits['t_end'] = t0 + duration / 86400.0
    hits['duration'] = duration
    hits['f_end'] = hits['f_start'] + hits['drift_rate'] * duration / 1e6

    nfpc = get_nfpc(dedopp_array)
    if nfpc is not None:
        hits['coarse_channel'] = (hits['channel_idx'] // nfpc).astype('int32')
        hits['coarse_channel_idx'] = (hits['channel_idx'] % nfpc).astype('int32')
    else:
        hits['coarse_channel'] = np.int32(-1)
        hits['coarse_channel_idx'] = np.int32(-1)
    return hits


def hitsearch(dedopp_array: DataArray, threshold: int=10, min_fdistance: int=100,
              sk_data: DataArray=None, mm: PeakFinderMan=None, **kwargs) -> pd.DataFrame:
    """ Search for hits using custom relative maxima kernel

    Args:
        dedopp (np.array): Dedoppler search array of shape (N_trial, N_beam, N_chan)
        metadata (dict): Dictionary of metadata needed to convert from indexes to frequencies etc
        threshold (float): Threshold value (absolute) above which a peak can be considered
        min_fdistance (int): Minimum distance in pixels to nearest peak along frequency axis
        sk_data (DataArray): array of SK values

    Returns:
        results (pd.DataFrame): Pandas dataframe of results, with columns
                                    driftrate: Drift rate in hz/s
                                    f_start: Start frequency channel
                                    snr: signal to noise ratio
                                    driftrate_idx: Index in driftrate array
                                    channel_idx: Index in frequency array
    """
    metadata = deepcopy(dedopp_array.metadata)
    dedopp_data = dedopp_array.data

    drift_trials = np.asarray(dedopp_array.drift_rate.data)

    # Set kernel size to be 2^(N-1); min_fdistance can be 0 for short obs / small max_dd
    K = 2**(int(np.log2(max(min_fdistance, 1))))
    if isinstance(mm, PeakFinderMan):
        pf = mm
    else:
        pf = PeakFinderMan()
    pf.init(N_chan=dedopp_array.shape[2], N_time=dedopp_array.shape[0], K=K)

    t0 = time.time()
    dfs = []
    for beam_idx in range(dedopp_data.shape[1]):

        # Run peak find (beam is selected inside the kernel, no copy needed)
        intensity, fcoords, dcoords = pf.hitsearch(dedopp_data, beam_id=beam_idx, threshold=threshold, min_spacing=min_fdistance)
        #intensity, fcoords, dcoords = peak_find(imgdata, threshold=threshold, min_spacing=min_fdistance)
        #print(intensity, fcoords, dcoords)

        t1 = time.time()
        logger.debug(f"hitsearch: Peak find time: {(t1-t0)*1e3:2.2f}ms")
        t0 = time.time()
        # copy results over to CPU space
        intensity, fcoords, dcoords = cp.asnumpy(intensity), cp.asnumpy(fcoords), cp.asnumpy(dcoords)
        t1 = time.time()
        logger.debug(f"hitsearch: Peak find memcopy: {(t1-t0)*1e3:2.2f}ms")

        t0 = time.time()
        if len(fcoords) > 0:
            driftrate_peaks = drift_trials[dcoords]
            logger.debug(f"hitsearch: {metadata['frequency_start']}, {metadata['frequency_step']}, {fcoords}")
            frequency_peaks = metadata['frequency_start'] + metadata['frequency_step'] * fcoords

            results = {
                'drift_rate': driftrate_peaks,
                'f_start': frequency_peaks,
                'snr': intensity,
                'driftrate_idx': dcoords,
                'channel_idx': fcoords,
                'gulp_channel_idx': np.copy(fcoords),
                'beam_idx': np.ones_like(fcoords, dtype='int32') * beam_idx
            }

            # Check if we have a slice of data. If so, add slice start point
            # Note: currently assumes slice is only on frequency channel
            if dedopp_array.slice_info is not None:
                ts, bs, fs = metadata['slice_info']
                results['channel_idx'] += fs.start

            # add in spectral kurtosis if computed
            if sk_data is not None:
                if isinstance(sk_data, DataArray):
                    sk_data = sk_data.data
                sk_vals = sk_data[dcoords, beam_idx, fcoords]
                results['ddsk'] = cp.asnumpy(sk_vals)


            # Append numerical metadata keys
            for key, val in metadata.items():
                if isinstance(val, (int, float)):
                    results[key] = val

            # Convert into dataframe
            results = pd.DataFrame(results)

            # Time / frequency extent of the drifting signal, and coarse channel
            results = _add_hit_extent_columns(results, dedopp_array)

            # Compute and append extent (signal bandwidth)
            threshold_ex = np.max((5, threshold/2)) # Minimum 5-sigma, default is 3 dB below detection threshold (i.e. 1/2)
            edges_l, edges_u = get_signal_extents(dedopp_array, results, threshold=threshold_ex)
            results['extent_lower'] = edges_l
            results['extent_upper'] = edges_u
            results['signal_extent']  = (np.abs(edges_l) + np.abs(edges_u)) * np.abs(dedopp_array.frequency.step.to('Hz').value)

            dfs.append(results)

            t1 = time.time()
            logger.debug(f"hitsearch: Peak find to dataframe: {(t1-t0)*1e3:2.2f}ms")

    # Combine hits from all beams (previously returned after the first beam)
    if len(dfs) == 0:
        return None
    return pd.concat(dfs, ignore_index=True)
