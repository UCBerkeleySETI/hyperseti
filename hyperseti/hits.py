from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .data_array import DataArray
from .dedoppler import drift_denominator
from .gpu import cp, is_cupy_array, require_cupy, to_numpy
from .log import get_logger

logger = get_logger('hyperseti.hits')

if TYPE_CHECKING:
    from collections.abc import Callable

    from .kernels.peak_finder import PeakFinderMan
    from .kernels.signal_extent import SignalExtentMan


# merge_hits compares up to this many hits at once with their neighbours, up to this many pairs
MERGE_BLOCK = 256
MERGE_PAIRS = 1 << 18


def create_empty_hits_table(sk_col: bool = False) -> pd.DataFrame:
    """Create empty pandas DataFrame for hit data.

    Args:
        sk_col (bool): Also add a ``ddsk`` (spectral kurtosis) column.

    Returns:
        pd.DataFrame: Empty table with the core hit columns (``drift_rate``,
        ``f_start``, ``snr``, ``driftrate_idx``, ``channel_idx``, ``beam_idx``,
        ``boxcar_size``).
    """
    cols = {
        'drift_rate': pd.Series([], dtype='float64'),
        'f_start': pd.Series([], dtype='float64'),
        'snr': pd.Series([], dtype='float64'),
        'driftrate_idx': pd.Series([], dtype='int32'),
        'channel_idx': pd.Series([], dtype='int32'),
        'beam_idx': pd.Series([], dtype='int32'),
        'boxcar_size': pd.Series([], dtype='int32'),
    }
    if sk_col:
        cols['ddsk'] = pd.Series([], dtype='float64')
    return pd.DataFrame(cols)


def merge_hits(hitlist: pd.DataFrame, use_physical_drift: bool = False,
               delta_dd: float | None = None,
               track_duration: float | None = None,
               f_step_hz: float | None = None,
               track_overlap_min_boxcar: int = 16,
               rank_col: str = 'snr') -> pd.DataFrame:
    """Group hits corresponding to different boxcar widths and return hit with max SNR.

    Greedy merge in descending SNR order: the strongest remaining hit is kept, and
    every remaining hit in the same beam with::

        (|driftrate_idx diff| <= max(boxcar_a, boxcar_b) + 1  and
         |channel_idx diff|   <= max(boxcar_a, boxcar_b) + 1)
        or channel_idx_a == channel_idx_b

    is dropped. When ``track_duration`` and ``f_step_hz`` are given, weaker
    wide-boxcar hits (``boxcar_b >= track_overlap_min_boxcar``) whose linear
    time-frequency drift track passes within ``boxcar_a + boxcar_b + 1`` channels of
    the stronger hit's track are also dropped. This removes sidelobe duplicates
    created when a wide boxcar at a steep drift rate (often pinned at
    ``±max_drift``) sweeps across a bright signal. Weaker narrow hits are kept, so a
    narrowband signal that crosses strong wide RFI is not lost.

    Args:
        hitlist (pd.DataFrame): Hits with ``snr``, ``driftrate_idx``, ``channel_idx``
            and ``boxcar_size`` columns (``beam_idx`` optional; default beam 0).
        use_physical_drift (bool): Compare drift rates as ``round(drift_rate /
            |delta_dd|)`` instead of ``driftrate_idx``, so hits from dedoppler
            plans with different trial grids can be merged. Needs ``delta_dd`` and a
            ``drift_rate`` column; otherwise ``driftrate_idx`` is used.
        delta_dd (float): Drift-rate grid step in Hz/s, used with
            ``use_physical_drift``.
        track_duration (float): Time span of the drift track in seconds (typically
            ``t_step * drift_denominator(n_time)``). If given with ``f_step_hz``,
            enables time-frequency track-overlap suppression for wide-boxcar hits.
        f_step_hz (float): Channel frequency step in Hz (signed).
        track_overlap_min_boxcar (int): Minimum ``boxcar_size`` for a weaker hit to
            be eligible for track-overlap suppression (default 16).
        rank_col (str): Column that says which hit is stronger, ``'snr'`` or, for hits of
            different statistics, ``'sigma'``.

    Returns:
        pd.DataFrame: The kept hits, in descending order of ``rank_col`` (a copy).
    """
    t0 = time.time()
    if len(hitlist) <= 1:
        return hitlist.sort_values(rank_col, ascending=False)

    snr = hitlist[rank_col].to_numpy()
    if use_physical_drift and delta_dd is not None and delta_dd != 0 and 'drift_rate' in hitlist.columns:
        didx = np.round(hitlist['drift_rate'].to_numpy(dtype='float64') / abs(float(delta_dd))).astype('int64')
    else:
        didx = hitlist['driftrate_idx'].to_numpy(dtype='int64')
    cidx = hitlist['channel_idx'].to_numpy(dtype='int64')
    box = hitlist['boxcar_size'].to_numpy(dtype='int64')
    if 'beam_idx' in hitlist.columns:
        beam = hitlist['beam_idx'].to_numpy(dtype='int64')
    else:
        beam = np.zeros(len(hitlist), dtype='int64')

    use_track_overlap = (
        track_duration is not None
        and f_step_hz is not None
        and f_step_hz != 0
        and 'drift_rate' in hitlist.columns
        and int(box.max()) >= int(track_overlap_min_boxcar)
    )
    if use_track_overlap:
        shift = hitlist['drift_rate'].to_numpy(dtype='float64') * float(track_duration) / float(f_step_hz)
        c_end = cidx.astype('float64') + shift
        max_shift = int(np.ceil(np.max(np.abs(shift))))
    else:
        c_end = None
        max_shift = 0

    order = np.lexsort((cidx, beam))
    cidx_s, didx_s, box_s = cidx[order], didx[order], box[order]
    c_end_s = c_end[order] if use_track_overlap else None
    # Furthest apart two matching hits can start: the tolerance, plus (for tracks that
    # drift in opposite directions and meet at the end) both of their drifts
    radius = 2 * int(box.max()) + 1 + 2 * max_shift if use_track_overlap else int(box.max()) + 1
    beam_gap = int(cidx.max() - cidx.min()) + 2 * radius + 1
    key = beam[order] * beam_gap + (cidx_s - cidx.min())
    lo = np.searchsorted(key, key - radius, side='left')
    hi = np.searchsorted(key, key + radius, side='right')

    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    rank = rank[np.argsort(-snr, kind='stable')]    # positions in the sorted arrays, strongest hit first
    n_near = hi - lo
    alive = np.ones(len(order), dtype=bool)
    keep = []
    start = 0
    while start < len(rank):
        # Compare a block of hits with their neighbours at once: much faster than one hit at a time
        block = rank[start:start + MERGE_BLOCK]
        block = block[:max(1, int(np.searchsorted(np.cumsum(n_near[block]), MERGE_PAIRS, side='right')))]
        start += len(block)
        block = block[alive[block]]
        if len(block) == 0:
            continue
        # Pairs (i, j): hit block[i] and its neighbour j
        n = n_near[block]
        i = np.repeat(np.arange(len(block)), n)
        j = np.arange(len(i)) + np.repeat(lo[block] - (np.cumsum(n) - n), n)
        i, j = i[alive[j]], j[alive[j]]
        s = block[i]
        d0 = cidx_s[j] - cidx_s[s]
        tol = np.maximum(box_s[j], box_s[s]) + 1
        matched = ((np.abs(didx_s[j] - didx_s[s]) <= tol) & (np.abs(d0) <= tol)) | (d0 == 0)
        if use_track_overlap:
            d1 = c_end_s[j] - c_end_s[s]
            min_dist = np.where(d0 * d1 <= 0, 0.0, np.minimum(np.abs(d0), np.abs(d1)))
            overlap_tol = (box_s[j] + box_s[s]) + 1.0
            matched |= (box_s[j] >= int(track_overlap_min_boxcar)) & (min_dist <= overlap_tol)
        i, j = i[matched], j[matched]
        ends = np.searchsorted(i, np.arange(len(block) + 1)).tolist()
        for k, s in enumerate(block.tolist()):
            if alive[s]:                            # not dropped by a stronger hit of this block
                keep.append(order[s])
                alive[j[ends[k]:ends[k + 1]]] = False

    hits = hitlist.iloc[keep].copy()
    t1 = time.time()
    logger.debug(f"merge_hits: Merged {len(hitlist)} -> {len(hits)}, elapsed time: {(t1 - t0) * 1e3:2.2f}ms")
    return hits


def yielding_hits(hits: pd.DataFrame, shift: np.ndarray, width: np.ndarray, margin: float = 2.0,
                  sum_preference: float = 1.1) -> np.ndarray:
    """Hits that touch a stronger hit found with the other statistic (path sum or burst score).

    One signal usually exceeds both thresholds, on slightly different tracks, and a bright steady tone
    looks like a burst on every track that crosses it. The weaker hit of such a pair is not merged
    into the stronger one: it is left out of this blanking iteration, and the next one finds it again
    if it is still there once the stronger hit is blanked.

    Args:
        hits (pd.DataFrame): Hits of one search, with ``gulp_channel_idx``, ``beam_idx``, ``sigma``
            and ``is_burst``.
        shift (np.ndarray): Channels each hit drifts between the first and last time samples.
        width (np.ndarray): Width of each hit's filter in channels.
        margin (float): Tracks touch if their filters come this close, in channels.
        sum_preference (float): Factor applied to the sigma of path-sum hits before comparing. Both
            statistics give nearly the same sigma for bright steady tones.

    Returns:
        np.ndarray: Boolean mask of the hits to leave out.
    """
    start = hits['gulp_channel_idx'].to_numpy(dtype='float64')
    beam, burst = hits['beam_idx'].to_numpy(), hits['is_burst'].to_numpy(dtype=bool)
    strength = hits['sigma'].to_numpy() * np.where(burst, 1.0, sum_preference)
    out = np.zeros(len(hits), dtype=bool)
    if not burst.any() or len(hits) < 2:
        return out
    # Tracks are sorted by their middle, so only neighbours within the largest possible reach are compared
    mid = start + shift / 2
    order = np.argsort(mid, kind='stable')
    reach = np.abs(shift).max() + width.max() + margin
    lo = np.searchsorted(mid[order], mid - reach, side='left')
    hi = np.searchsorted(mid[order], mid + reach, side='right')
    for i in range(len(hits)):
        j = order[lo[i]:hi[i]]
        j = j[(beam[j] == beam[i]) & (burst[j] | burst[i]) & (strength[j] > strength[i])]
        d0 = start[j] - start[i]
        d1 = d0 + shift[j] - shift[i]
        gap = np.where(d0 * d1 <= 0, 0.0, np.minimum(np.abs(d0), np.abs(d1)))      # 0 if the tracks cross
        out[i] = bool((gap <= (width[j] + width[i]) / 2 + margin).any())
    return out


def get_signal_extent(data: np.ndarray | cp.ndarray, d0: int, p0: int, g0: int,
                      threshold: float = 10, max_extent: int = 512) -> tuple[int, int]:
    """Find the extent (bandwidth) of a signal in channels around (d0, p0, g0).

    Scans along frequency from the peak in each direction until the first channel
    not above ``threshold``.

    Args:
        data (np.ndarray | cp.ndarray): Dedoppler data, shape (drift, beam, frequency).
        d0 (int): Drift-trial index of the peak.
        p0 (int): Beam index of the peak.
        g0 (int): Channel index of the peak within ``data``.
        threshold (float): S/N level that defines the signal edge.
        max_extent (int): Maximum number of channels to scan on each side.

    Returns:
        (int, int): ``(edge_l, edge_u)``, channel offsets from ``g0`` of the first
        channel at or below threshold on each side (``edge_l`` <= 0, ``edge_u`` >= 0).
        If no such channel is found within ``max_extent`` (or the band edge), the
        offset of the scan limit is returned.

    Raises:
        RuntimeError: If the value at the peak is below ``threshold`` or NaN.
    """
    if not (data[d0, p0, g0] >= threshold):
        raise RuntimeError("Signal < threshold. Check indexing is correct")

    N_chan = data.shape[2]
    search_upper = min(g0 + max_extent, N_chan)
    upper_slice = data[d0, p0, g0:search_upper]
    above_thresh_u = to_numpy(upper_slice > threshold)

    if not above_thresh_u.all():
        edge_u = int(np.argmin(above_thresh_u))
    else:
        edge_u = len(upper_slice)

    search_lower = max(g0 - max_extent, 0)
    lower_slice = data[d0, p0, search_lower:g0 + 1]
    above_thresh_l = to_numpy(lower_slice > threshold)

    if not above_thresh_l.all():
        edge_l = len(lower_slice) - 1 - int(np.argmin(above_thresh_l[::-1]))
        edge_l = search_lower + edge_l - g0
    else:
        edge_l = search_lower - g0

    return edge_l, edge_u


def get_signal_extents(dedopp_array: DataArray, hits: pd.DataFrame,
                       threshold: float = 10, max_extent: int = 512,
                       mm: SignalExtentMan | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Find lower and upper channel extents for all hits in a single GPU pass (or CPU loop).

    The GPU kernel (``SignalExtentMan``) is used when the data are a CuPy array;
    otherwise ``get_signal_extent`` is called per hit. Both give the same result.

    Args:
        dedopp_array (DataArray): Dedoppler array, shape (drift, beam, frequency).
        hits (pd.DataFrame): Hits with ``driftrate_idx``, ``beam_idx`` and
            ``gulp_channel_idx`` columns.
        threshold (float): S/N level that defines the signal edge.
        max_extent (int): Maximum number of channels to scan on each side.
        mm (SignalExtentMan): Optional kernel manager to reuse; a new one is created
            if ``None``.

    Returns:
        (np.ndarray, np.ndarray): int32 ``(edge_l, edge_u)`` per hit, as in
        ``get_signal_extent``.

    Raises:
        RuntimeError: If any hit's peak value is below ``threshold`` or NaN.
    """
    n_hits = len(hits)
    if n_hits == 0:
        return np.zeros(0, dtype='int32'), np.zeros(0, dtype='int32')

    d_col = hits['driftrate_idx'].to_numpy(dtype='int32')
    p_col = hits['beam_idx'].to_numpy(dtype='int32')
    g_col = hits['gulp_channel_idx'].to_numpy(dtype='int32')
    data = dedopp_array.data

    if is_cupy_array(data):
        from .kernels.signal_extent import SignalExtentMan
        se = mm if isinstance(mm, SignalExtentMan) else SignalExtentMan()
        se.init(n_hits)
        return se.execute(data, d_col, p_col, g_col, threshold=threshold, max_extent=max_extent)

    edges_l = np.zeros(n_hits, dtype='int32')
    edges_u = np.zeros(n_hits, dtype='int32')
    for ii in range(n_hits):
        e_l, e_u = get_signal_extent(
            data, int(d_col[ii]), int(p_col[ii]), int(g_col[ii]),
            threshold=threshold, max_extent=max_extent,
        )
        edges_l[ii] = e_l
        edges_u[ii] = e_u
    return edges_l, edges_u


def _add_hit_extent_columns(hits: dict[str, np.ndarray | float | int], dedopp_array: DataArray) -> None:
    """Add start/end time, duration, end frequency and coarse channel columns to a table of columns."""
    from .coarse_channel import get_nfpc
    attrs = dedopp_array.attrs
    duration = float(attrs['integration_time'].to('s').value)
    if 'time_start' in attrs:
        t0 = attrs['time_start'].mjd
        hits['t_start'] = t0
        hits['t_end'] = t0 + duration / 86400.0
    hits['duration'] = duration
    # Frequency on the drift path at the centre of the last time sample
    n_int = int(attrs.get('n_integration', 1))
    path_len = duration * drift_denominator(n_int) / max(n_int, 1)
    hits['f_end'] = hits['f_start'] + hits['drift_rate'] * path_len / 1e6

    nfpc = get_nfpc(dedopp_array)
    if nfpc is not None:
        hits['coarse_channel'] = (hits['channel_idx'] // nfpc).astype('int32')
        hits['coarse_channel_idx'] = (hits['channel_idx'] % nfpc).astype('int32')
    else:
        hits['coarse_channel'] = np.int32(-1)
        hits['coarse_channel_idx'] = np.int32(-1)


def hitsearch(dedopp_array: DataArray, threshold: float = 10, min_fdistance: int = 100,
              sk_data: DataArray | cp.ndarray | None = None, mm: PeakFinderMan | None = None,
              mm_extent: SignalExtentMan | None = None,
              precomputed_max: tuple[cp.ndarray, cp.ndarray] | None = None,
              filter_spec: tuple[cp.ndarray, int] | None = None,
              refine_func: Callable[..., tuple[np.ndarray, ...]] | None = None,
              extent_func: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
              **kwargs) -> pd.DataFrame | None:
    """Search for hits using custom relative maxima kernel.

    Each beam is searched separately with ``PeakFinderMan.hitsearch``. The search
    block size is the largest power of two not above ``min_fdistance``. For each hit
    the table also gets observation times, ``f_end``, coarse-channel columns, numeric
    header values (``telescope_id``, ``machine_id``, ``nfpc``, ``boxcar_size``,
    ``n_integration``) copied from ``dedopp_array.attrs``, and signal extents
    measured at min(threshold, max(5, threshold / 2)).

    Args:
        dedopp_array (DataArray): Dedoppler array, shape (drift_rate, beam_id, frequency),
            on the GPU.
        threshold (float): S/N threshold for hits.
        min_fdistance (int): Minimum separation between hits, in channels.
        sk_data (DataArray | cp.ndarray): Optional spectral-kurtosis plane of the same
            shape; if given, a ``ddsk`` column is added with its value at each hit.
        mm (PeakFinderMan): Optional kernel manager to reuse; a new one is created if
            ``None``.
        mm_extent (SignalExtentMan): Optional extent kernel manager to reuse.
        precomputed_max (tuple[cp.ndarray, cp.ndarray] | None): Optional ``(maxval, maxidx)``
            of shape ``(N_beam, N_chan)`` from ``SmearCorrMan.reduce_max()``, skipping
            ``PeakFinderMan`` Stage 1.
        filter_spec (tuple[cp.ndarray, int] | None): Optional ``(n_smear_gpu, boxcar_size)``
            paired with ``precomputed_max`` so ``SignalExtentMan`` evaluates the matched
            filter on the fly on unfiltered ``dedopp_array``.
        refine_func (Callable | None): Optional function that completes the peaks of one beam
            found in ``precomputed_max``, called as ``refine_func(beam, snr, channel, trial)``.
            Returns NumPy arrays ``(snr, channel, trial, boxcar_size)``.
        extent_func (Callable | None): Function to use in place of ``SignalExtentMan``, called as
            ``extent_func(trial, beam, channel, width, threshold=, max_extent=)`` with one entry
            per hit. With this and ``precomputed_max``, the values of ``dedopp_array`` are not read.
        ``**kwargs``: Accepted for legacy compatibility (unexpected keys emit a warning).

    Returns:
        pd.DataFrame | None: One row per hit, or ``None`` if no hits were found in any
        beam.
    """
    extra = {k for k in kwargs if k != 'merge_boxcar_trials'}
    if extra:
        logger.warning(f"hitsearch: ignoring unrecognized keyword argument(s): {sorted(extra)}")
    cupy = require_cupy("hitsearch")
    from .kernels.peak_finder import PeakFinderMan
    from .kernels.signal_extent import SignalExtentMan

    dedopp_data = dedopp_array.data
    attrs = dedopp_array.attrs
    drift_trials = np.asarray(dedopp_array.drift_rate)
    f_start_mhz = float(dedopp_array.frequency.start.to('MHz').value)
    f_step_mhz = float(dedopp_array.frequency.step.to('Hz').value) / 1e6
    f_step_hz_abs = abs(float(dedopp_array.frequency.step.to('Hz').value))

    K = 2**(int(np.log2(max(min_fdistance, 1))))
    pf = mm if isinstance(mm, PeakFinderMan) else PeakFinderMan()
    pf.init(N_chan=dedopp_array.shape[2], N_time=dedopp_array.shape[0], K=K)

    n_smear_gpu = filter_spec[0] if filter_spec is not None else None
    boxcar_eff = int(filter_spec[1]) if filter_spec is not None else 1

    dfs = []
    for beam_idx in range(dedopp_data.shape[1]):
        t0 = time.time()
        if precomputed_max is not None:
            rankval_b = precomputed_max[2][beam_idx] if len(precomputed_max) > 2 else None
            intensity, fcoords, dcoords = pf.hitsearch_from_max(
                precomputed_max[0][beam_idx], precomputed_max[1][beam_idx],
                threshold=threshold, min_spacing=min_fdistance,
                rankval_gpu=rankval_b,
            )
        else:
            intensity, fcoords, dcoords = pf.hitsearch(
                dedopp_data, beam_id=beam_idx, threshold=threshold, min_spacing=min_fdistance,
            )
        t1 = time.time()
        logger.debug(f"hitsearch: Peak find time: {(t1 - t0) * 1e3:2.2f}ms")

        t0 = time.time()
        if len(fcoords) > 0:
            boxcars = np.full(len(fcoords), boxcar_eff, dtype='int64')
            if refine_func is not None:
                intensity, fcoords, dcoords, boxcars = refine_func(beam_idx, intensity, fcoords, dcoords)
            driftrate_peaks = drift_trials[dcoords]
            frequency_peaks = f_start_mhz + f_step_mhz * fcoords

            channel_idx = np.copy(fcoords)
            if dedopp_array.slice_info is not None:
                _, _, fs = dedopp_array.slice_info
                fs_start = 0 if fs.start is None else int(fs.start)
                fs_step = 1 if fs.step is None else int(fs.step)
                channel_idx = fs_start + fs_step * channel_idx

            # Transfer hit indices to GPU once and share across ddsk gather and SignalExtentMan
            n_hits_b = len(fcoords)
            dcoords_g = cupy.asarray(dcoords, dtype=cupy.int32)
            fcoords_g = cupy.asarray(fcoords, dtype=cupy.int32)
            bcoords_g = cupy.full(n_hits_b, beam_idx, dtype=cupy.int32)

            results = {
                'drift_rate': driftrate_peaks,
                'f_start': frequency_peaks,
                'snr': intensity,
                'driftrate_idx': dcoords,
                'channel_idx': channel_idx,
                'gulp_channel_idx': np.copy(fcoords),
                'beam_idx': np.full(n_hits_b, beam_idx, dtype='int32'),
            }

            if sk_data is not None:
                sk_arr = sk_data.data if isinstance(sk_data, DataArray) else sk_data
                sk_vals = sk_arr[dcoords_g, beam_idx, fcoords_g]
                results['ddsk'] = cupy.asnumpy(sk_vals)

            for key in ('telescope_id', 'machine_id', 'nfpc', 'boxcar_size', 'n_integration'):
                if key in attrs and isinstance(attrs[key], (int, float)) and not isinstance(attrs[key], bool):
                    results[key] = attrs[key]
            if filter_spec is not None or refine_func is not None:
                results['boxcar_size'] = boxcars

            _add_hit_extent_columns(results, dedopp_array)

            threshold_ex = min(float(threshold), max(5.0, float(threshold) / 2.0))
            if extent_func is not None:
                edges_l, edges_u = extent_func(
                    dcoords_g, bcoords_g, fcoords_g, boxcars, threshold=threshold_ex, max_extent=512,
                )
            else:
                se = mm_extent if isinstance(mm_extent, SignalExtentMan) else SignalExtentMan()
                se.init(n_hits_b)
                edges_l, edges_u = se.execute(
                    dedopp_data, dcoords_g, bcoords_g, fcoords_g,
                    threshold=threshold_ex, max_extent=512,
                    check_peak=False, n_smear_gpu=n_smear_gpu, boxcar_size=boxcar_eff,
                )
            results['extent_lower'] = edges_l
            results['extent_upper'] = edges_u
            results['signal_extent'] = (np.abs(edges_l) + np.abs(edges_u)) * f_step_hz_abs

            dfs.append(pd.DataFrame(results))
            t1 = time.time()
            logger.debug(f"hitsearch: Peak find to dataframe: {(t1 - t0) * 1e3:2.2f}ms")

    if len(dfs) == 0:
        return None
    return pd.concat(dfs, ignore_index=True)
