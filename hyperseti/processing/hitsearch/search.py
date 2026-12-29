"""Search of a dedoppler plane for peaks above the S/N threshold."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ...core.data_array import DataArray
from ...observation.coarse_channel import get_nfpc
from ...utils.drift import drift_denominator
from ...utils.gpu import require_cupy
from ...utils.log import get_logger

logger = get_logger('hyperseti.hits')

if TYPE_CHECKING:
    from collections.abc import Callable

    import cupy as cp

    from ...kernels.peak_finder import PeakFinderMan
    from ...kernels.signal_extent import SignalExtentMan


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


def _add_hit_extent_columns(hits: dict[str, np.ndarray | float | int], dedopp_array: DataArray) -> None:
    """Add start/end time, duration, end frequency and coarse channel columns to a table of columns."""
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
              **kwargs) -> pd.DataFrame:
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
        pd.DataFrame: One row per hit, or an empty ``DataFrame`` (from
        ``create_empty_hits_table``) if no hits were found in any beam.
    """
    if kwargs:
        logger.warning(f"hitsearch: ignoring unrecognized keyword argument(s): {sorted(kwargs)}")
    cupy = require_cupy("hitsearch")
    from ...kernels.peak_finder import PeakFinderMan
    from ...kernels.signal_extent import SignalExtentMan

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
        return create_empty_hits_table(sk_col=sk_data is not None)
    return pd.concat(dfs, ignore_index=True)
