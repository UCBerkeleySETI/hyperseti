from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .data_array import DataArray
from .gpu import HAS_CUPY, cp, is_cupy_array, require_cupy, to_numpy
from .log import get_logger

logger = get_logger('hyperseti.hits')

if TYPE_CHECKING:
    from .kernels.peak_finder import PeakFinderMan

_SIGNAL_EXTENT_KERNEL = None
_EXTENT_BLOCK = 256


def _get_signal_extent_kernel():
    """Compile (once) and return the CUDA kernel used by ``get_signal_extents``."""
    global _SIGNAL_EXTENT_KERNEL
    if _SIGNAL_EXTENT_KERNEL is None:
        cupy = require_cupy("get_signal_extents")
        _SIGNAL_EXTENT_KERNEL = cupy.RawKernel(r'''
        extern "C" __global__
        void signalExtentKernel(const float* __restrict__ data,
                                const int* __restrict__ didx,
                                const int* __restrict__ bidx,
                                const int* __restrict__ gidx,
                                int* __restrict__ edge_l,
                                int* __restrict__ edge_u,
                                const int D, const int B, const int F,
                                const float threshold, const int max_extent,
                                const int N)
        {
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= N) return;

            const int d0 = didx[tid];
            const int p0 = bidx[tid];
            const int g0 = gidx[tid];
            const long long row = ((long long)d0 * B + p0) * F;

            const int stop_u = min(g0 + max_extent, F);
            int eu = stop_u - g0;
            for (int f = g0; f < stop_u; f++) {
                if (!(data[row + f] > threshold)) {
                    eu = f - g0;
                    break;
                }
            }

            const int start_l = max(g0 - max_extent, 0);
            int el = start_l - g0;
            for (int f = g0; f >= start_l; f--) {
                if (!(data[row + f] > threshold)) {
                    el = f - g0;
                    break;
                }
            }

            edge_l[tid] = el;
            edge_u[tid] = eu;
        }
        ''', 'signalExtentKernel')
    return _SIGNAL_EXTENT_KERNEL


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
        'driftrate_idx': pd.Series([], dtype='int'),
        'channel_idx': pd.Series([], dtype='int'),
        'beam_idx': pd.Series([], dtype='int'),
        'boxcar_size': pd.Series([], dtype='int'),
    }
    if sk_col:
        cols['ddsk'] = pd.Series([], dtype='float64')
    return pd.DataFrame(cols)


def merge_hits(hitlist: pd.DataFrame, use_physical_drift: bool = False,
               delta_dd: float | None = None) -> pd.DataFrame:
    """Group hits corresponding to different boxcar widths and return hit with max SNR.

    Greedy merge in descending SNR order: the strongest remaining hit is kept, and
    every remaining hit in the same beam with::

        |driftrate_idx diff| <= max(boxcar_a, boxcar_b) + 1  and
        |channel_idx diff|   <= max(boxcar_a, boxcar_b) + 1

    is dropped. Repeat until no hits remain.

    Args:
        hitlist (pd.DataFrame): Hits with ``snr``, ``driftrate_idx``, ``channel_idx``
            and ``boxcar_size`` columns (``beam_idx`` optional; default beam 0).
        use_physical_drift (bool): Compare drift rates as ``round(drift_rate /
            |delta_dd|)`` instead of ``driftrate_idx``, so hits from dedoppler
            plans with different trial grids can be merged. Needs ``delta_dd`` and a
            ``drift_rate`` column; otherwise ``driftrate_idx`` is used.
        delta_dd (float): Drift-rate grid step in Hz/s, used with
            ``use_physical_drift``.

    Returns:
        pd.DataFrame: The kept hits, in descending SNR order (a copy).
    """
    t0 = time.time()
    if len(hitlist) <= 1:
        return hitlist.sort_values('snr', ascending=False)

    snr = hitlist['snr'].to_numpy()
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

    order = np.lexsort((cidx, beam))
    cidx_s, didx_s, box_s = cidx[order], didx[order], box[order]
    radius = int(box.max()) + 1
    beam_gap = int(cidx.max() - cidx.min()) + 2 * radius + 1
    key = beam[order] * beam_gap + (cidx_s - cidx.min())
    lo = np.searchsorted(key, key - radius, side='left')
    hi = np.searchsorted(key, key + radius, side='right')

    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))
    rank = np.argsort(-snr, kind='stable')
    alive = np.ones(len(order), dtype=bool)
    keep = []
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
    logger.debug(f"merge_hits: Merged {len(hitlist)} -> {len(hits)}, elapsed time: {(t1 - t0) * 1e3:2.2f}ms")
    return hits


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
        RuntimeError: If the value at the peak is below ``threshold``.
    """
    if data[d0, p0, g0] < threshold:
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
                       threshold: float = 10, max_extent: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Find lower and upper channel extents for all hits in a single GPU pass (or CPU loop).

    The GPU kernel is used when the data are a CuPy array; otherwise
    ``get_signal_extent`` is called per hit. Both give the same result.

    Args:
        dedopp_array (DataArray): Dedoppler array, shape (drift, beam, frequency).
        hits (pd.DataFrame): Hits with ``driftrate_idx``, ``beam_idx`` and
            ``gulp_channel_idx`` columns.
        threshold (float): S/N level that defines the signal edge.
        max_extent (int): Maximum number of channels to scan on each side.

    Returns:
        (np.ndarray, np.ndarray): int32 ``(edge_l, edge_u)`` per hit, as in
        ``get_signal_extent``.

    Raises:
        RuntimeError: If any hit's peak value is below ``threshold``.
    """
    n_hits = len(hits)
    if n_hits == 0:
        return np.zeros(0, dtype='int32'), np.zeros(0, dtype='int32')

    d_col = hits['driftrate_idx'].to_numpy(dtype='int32')
    p_col = hits['beam_idx'].to_numpy(dtype='int32')
    g_col = hits['gulp_channel_idx'].to_numpy(dtype='int32')
    data = dedopp_array.data

    if is_cupy_array(data) and HAS_CUPY:
        d_gpu = cp.ascontiguousarray(data, dtype=cp.float32)
        D, B, F = d_gpu.shape
        didx_g = cp.asarray(d_col, dtype=cp.int32)
        bidx_g = cp.asarray(p_col, dtype=cp.int32)
        gidx_g = cp.asarray(g_col, dtype=cp.int32)
        if bool((d_gpu[didx_g, bidx_g, gidx_g] < threshold).any()):
            raise RuntimeError("Signal < threshold. Check indexing is correct")
        edge_l_g = cp.empty(n_hits, dtype=cp.int32)
        edge_u_g = cp.empty(n_hits, dtype=cp.int32)
        grid = (n_hits + _EXTENT_BLOCK - 1) // _EXTENT_BLOCK
        kern = _get_signal_extent_kernel()
        kern(
            (grid,), (_EXTENT_BLOCK,),
            (d_gpu, didx_g, bidx_g, gidx_g, edge_l_g, edge_u_g,
             np.int32(D), np.int32(B), np.int32(F),
             np.float32(threshold), np.int32(max_extent), np.int32(n_hits)),
        )
        return cp.asnumpy(edge_l_g), cp.asnumpy(edge_u_g)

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


def _add_hit_extent_columns(hits: pd.DataFrame, dedopp_array: DataArray) -> pd.DataFrame:
    """Add start/end time, duration, end frequency and coarse channel columns."""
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
    path_len = duration * max(n_int - 1, 1) / max(n_int, 1)
    hits['f_end'] = hits['f_start'] + hits['drift_rate'] * path_len / 1e6

    nfpc = get_nfpc(dedopp_array)
    if nfpc is not None:
        hits['coarse_channel'] = (hits['channel_idx'] // nfpc).astype('int32')
        hits['coarse_channel_idx'] = (hits['channel_idx'] % nfpc).astype('int32')
    else:
        hits['coarse_channel'] = np.int32(-1)
        hits['coarse_channel_idx'] = np.int32(-1)
    return hits


def hitsearch(dedopp_array: DataArray, threshold: float = 10, min_fdistance: int = 100,
              sk_data: DataArray | cp.ndarray | None = None, mm: PeakFinderMan | None = None,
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
        ``**kwargs``: Accepted and ignored.

    Returns:
        pd.DataFrame | None: One row per hit, or ``None`` if no hits were found in any
        beam.
    """
    cupy = require_cupy("hitsearch")
    from .kernels.peak_finder import PeakFinderMan

    dedopp_data = dedopp_array.data
    attrs = dedopp_array.attrs
    drift_trials = np.asarray(dedopp_array.drift_rate)
    f_start_mhz = float(dedopp_array.frequency.start.to('MHz').value)
    f_step_mhz = float(dedopp_array.frequency.step.to('MHz').value)

    K = 2**(int(np.log2(max(min_fdistance, 1))))
    pf = mm if isinstance(mm, PeakFinderMan) else PeakFinderMan()
    pf.init(N_chan=dedopp_array.shape[2], N_time=dedopp_array.shape[0], K=K)

    t0 = time.time()
    dfs = []
    for beam_idx in range(dedopp_data.shape[1]):
        intensity, fcoords, dcoords = pf.hitsearch(
            dedopp_data, beam_id=beam_idx, threshold=threshold, min_spacing=min_fdistance,
        )
        t1 = time.time()
        logger.debug(f"hitsearch: Peak find time: {(t1 - t0) * 1e3:2.2f}ms")

        t0 = time.time()
        if len(fcoords) > 0:
            driftrate_peaks = drift_trials[dcoords]
            frequency_peaks = f_start_mhz + f_step_mhz * fcoords

            channel_idx = np.copy(fcoords)
            if dedopp_array.slice_info is not None:
                _, _, fs = dedopp_array.slice_info
                fs_start = 0 if fs.start is None else int(fs.start)
                fs_step = 1 if fs.step is None else int(fs.step)
                channel_idx = fs_start + fs_step * channel_idx

            results = {
                'drift_rate': driftrate_peaks,
                'f_start': frequency_peaks,
                'snr': intensity,
                'driftrate_idx': dcoords,
                'channel_idx': channel_idx,
                'gulp_channel_idx': np.copy(fcoords),
                'beam_idx': np.ones_like(fcoords, dtype='int32') * beam_idx,
            }

            if sk_data is not None:
                sk_arr = sk_data.data if isinstance(sk_data, DataArray) else sk_data
                sk_vals = sk_arr[dcoords, beam_idx, fcoords]
                results['ddsk'] = cupy.asnumpy(sk_vals)

            for key in ('telescope_id', 'machine_id', 'nfpc', 'boxcar_size', 'n_integration'):
                if key in attrs and isinstance(attrs[key], (int, float)) and not isinstance(attrs[key], bool):
                    results[key] = attrs[key]

            results = pd.DataFrame(results)
            results = _add_hit_extent_columns(results, dedopp_array)

            threshold_ex = min(float(threshold), max(5.0, float(threshold) / 2.0))
            edges_l, edges_u = get_signal_extents(dedopp_array, results, threshold=threshold_ex)
            results['extent_lower'] = edges_l
            results['extent_upper'] = edges_u
            results['signal_extent'] = (
                (np.abs(edges_l) + np.abs(edges_u)) * abs(float(dedopp_array.frequency.step.to('Hz').value))
            )

            dfs.append(results)
            t1 = time.time()
            logger.debug(f"hitsearch: Peak find to dataframe: {(t1 - t0) * 1e3:2.2f}ms")

    if len(dfs) == 0:
        return None
    return pd.concat(dfs, ignore_index=True)
