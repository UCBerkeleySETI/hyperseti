"""Gulps: how a band is split into overlapping pieces, and which gulp owns each hit."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ..config import max_search_width, none_if_auto
from ..core.data_array import DataArray
from ..utils.drift import calc_ndrift, drift_to_shift
from ..utils.gpu import to_numpy
from ..utils.log import get_logger

logger = get_logger('hyperseti.pipeline')


class Gulp(NamedTuple):
    """One frequency gulp: channels [start, stop) are searched, and hits whose drift-path
    midpoint lies in [own_lo, own_hi) are kept (absolute channel indexes)."""
    start: int
    stop: int
    own_lo: float
    own_hi: float


def auto_overlap(data_array: DataArray, config: dict) -> int:
    """Gulp overlap (channels) so every signal within the drift range lies wholly in one gulp.

    Hits are owned by the gulp holding the midpoint of their drift path, which must sit at
    least half a drift span (plus the widest filter and some margin) from the gulp edge, so
    the overlap is twice that: 2 * (ndrift / 2 + max_boxcar + n_smear + 16), rounded up to a
    multiple of 64.

    Args:
        data_array (DataArray): Data (or one gulp of it), used for the channel width,
            time step and number of time samples.
        config (dict): Pipeline config; reads ``dedoppler.max_dd``, ``dedoppler.min_dd``,
            ``dedoppler.apply_smearing_corr`` and the boxcar settings.

    Returns:
        int: Overlap in channels.
    """
    dd_conf = config.get('dedoppler', {})
    max_dd = abs(float(dd_conf.get('max_dd', 0.0) or 0.0))
    min_dd = none_if_auto(dd_conf.get('min_dd'))
    dd_abs = max(max_dd, abs(float(min_dd)) if min_dd is not None else 0.0)
    ndrift = calc_ndrift(data_array, dd_abs)
    df = abs(float(data_array.frequency.step.to('Hz').value))
    dt = float(data_array.time.step.to('s').value)
    n_smear = int(np.ceil(dd_abs * dt / df)) if dd_conf.get('apply_smearing_corr', False) else 0
    half = int(np.ceil(ndrift / 2)) + max_search_width(config) + n_smear + 16
    return int(-(-2 * half // 64) * 64)


def plan_gulps(n_chan: int, gulp_size: int, n_overlap: int = 0, nfpc: int | None = None) -> list[Gulp]:
    """Split n_chan channels into gulps of gulp_size channels.

    Gulps never straddle a coarse-channel edge (bandpass removal needs the coarse-channel
    shape), so when nfpc is known each coarse channel is planned on its own; a gulp_size of
    nfpc or more is rounded down to whole coarse channels and needs no overlap. Inside a
    coarse channel, consecutive gulps overlap by at least n_overlap channels and every gulp
    is full size (the last one is shifted back), so kernels are never re-initialised. The
    ownership boundary between two gulps is the middle of their overlap; the first and last
    gulps of each coarse channel own everything beyond their outer edges.

    Args:
        n_chan (int): Total number of channels.
        gulp_size (int): Channels per gulp.
        n_overlap (int): Minimum overlap in channels between consecutive gulps inside a
            coarse channel (negative values are treated as 0).
        nfpc (int): Fine channels per coarse channel. ``None`` (or invalid) means the
            whole band is treated as one coarse channel.

    Returns:
        list[Gulp]: Gulps in channel order.

    Raises:
        ValueError: If ``n_overlap >= gulp_size`` when gulps are smaller than a coarse
            channel.
    """
    gulp_size = int(gulp_size)
    if nfpc is None or nfpc <= 0 or nfpc > n_chan:
        nfpc = n_chan
    if gulp_size >= nfpc:
        n_cc = max(gulp_size // nfpc, 1)
        size = n_cc * nfpc
        gulps = []
        for start in range(0, n_chan, size):
            stop = min(start + size, n_chan)
            gulps.append(Gulp(start, stop, -np.inf, np.inf))
        return gulps

    n_overlap = int(max(n_overlap, 0))
    if n_overlap >= gulp_size:
        raise ValueError(f"plan_gulps: n_overlap ({n_overlap}) must be smaller than gulp_size ({gulp_size})")
    stride = gulp_size - n_overlap
    gulps = []
    for c0 in range(0, n_chan, nfpc):
        c1 = min(c0 + nfpc, n_chan)
        width = c1 - c0
        if width <= gulp_size:
            gulps.append(Gulp(c0, c1, -np.inf, np.inf))
            continue
        starts = sorted(set(list(range(c0, c1 - gulp_size, stride)) + [c1 - gulp_size]))
        for ii, st in enumerate(starts):
            own_lo = -np.inf if ii == 0 else (st + starts[ii - 1] + gulp_size) / 2.0
            own_hi = np.inf if ii == len(starts) - 1 else (starts[ii + 1] + st + gulp_size) / 2.0
            gulps.append(Gulp(st, st + gulp_size, own_lo, own_hi))
    return gulps


def _owned(hits: pd.DataFrame, gulp: Gulp, n_time: int, tsamp: float, foff_hz: float,
           channel_offset: int = 0) -> np.ndarray:
    """Boolean mask of hits whose drift-path midpoint lies in the gulp's ownership range."""
    if len(hits) == 0 or (np.isinf(gulp.own_lo) and np.isinf(gulp.own_hi)):
        return np.ones(len(hits), dtype=bool)
    shift = drift_to_shift(hits['drift_rate'].to_numpy(), n_time, tsamp, foff_hz)
    mid = hits['channel_idx'].to_numpy(dtype='float64') - float(channel_offset) + shift / 2.0
    return (mid >= gulp.own_lo) & (mid < gulp.own_hi)


def _annotate_gulp_hits(hits: pd.DataFrame, d_arr: DataArray, gulp_idx: int, gulp_size: int) -> pd.DataFrame:
    """Add per-gulp normalisation columns used to re-normalise cutouts (HitBrowser)."""
    hits['gulp_idx'] = gulp_idx
    hits['gulp_size'] = gulp_size
    hits['hits_in_gulp'] = len(hits)
    if 'preprocess' not in d_arr.attrs:
        return hits
    pp_attrs = d_arr.attrs['preprocess']
    hits['bandpass'] = pp_attrs.get('bandpass', 'poly')
    ff_beams = pp_attrs.get('flagged_fraction_per_beam')
    for beam_idx in range(d_arr.shape[1]):
        hits[f'b{beam_idx}_gulp_mean'] = to_numpy(pp_attrs['mean'][beam_idx])
        hits[f'b{beam_idx}_gulp_std'] = to_numpy(pp_attrs['std'][beam_idx])
        hits[f'b{beam_idx}_gulp_flag_frac'] = (
            ff_beams[beam_idx] if ff_beams is not None else pp_attrs.get('flagged_fraction', 0.0)
        )
    if pp_attrs.get('n_poly', 0) >= 1:
        n_poly = pp_attrs['n_poly']
        hits['n_poly'] = n_poly
        for beam_idx in range(d_arr.shape[1]):
            for pp in range(int(n_poly + 1)):
                hits[f'b{beam_idx}_gulp_poly_c{pp}'] = to_numpy(pp_attrs['poly_coeffs'][beam_idx, pp])
    if pp_attrs.get('bandpass') in ('moving_average', 'moving_median') and pp_attrs.get('bandpass_window'):
        hits['bandpass_window'] = int(pp_attrs['bandpass_window'])
        for beam_idx in range(d_arr.shape[1]):
            hits[f'b{beam_idx}_bp_centre'] = float(pp_attrs['bp_centre'][beam_idx])
            hits[f'b{beam_idx}_bp_spread'] = float(pp_attrs['bp_spread'][beam_idx])
    return hits


def _read_gulp(ds: DataArray, gulp: Gulp) -> DataArray:
    """Read one gulp into host memory as contiguous float32 (runs in the prefetch thread)."""
    d_arr = ds.sel({'frequency': slice(gulp.start, gulp.stop)}, space='cpu')
    d_arr.data = np.ascontiguousarray(d_arr.data, dtype=np.float32)
    return d_arr


def _adjust_auto_gulp_size(gulp_size: int, nfpc: int | None, n_chan: int, n_overlap: int) -> int:
    """Nudge an auto-selected gulp_size up slightly so k gulps cover nfpc without a sliver tail.

    When gulp_size = min(nfpc // 4, 2**18), any non-zero overlap leaves a small remainder
    that forces a near-duplicate (k + 1)-th gulp per coarse channel (e.g. 5 instead of 4
    for nfpc = 2**20). Rounding up to ceil((nfpc + (k - 1) * n_overlap) / k) (aligned to
    64 channels, capped at +15% and < nfpc) eliminates the redundant gulp safely across
    telescope channelisations.
    """
    if nfpc is None or not (0 < nfpc <= n_chan) or not (0 < n_overlap < gulp_size < nfpc):
        return gulp_size
    k_gulps = max(1, (nfpc + gulp_size - 1) // gulp_size)
    if k_gulps * gulp_size - (k_gulps - 1) * n_overlap >= nfpc:
        return gulp_size
    needed = (nfpc + (k_gulps - 1) * n_overlap + k_gulps - 1) // k_gulps
    adj = int(-(-needed // 64) * 64)
    if adj < nfpc and adj <= int(gulp_size * 1.15):
        logger.info(
            f"find_et: adjusted auto gulp_size {gulp_size} -> {adj} "
            f"so {k_gulps} gulps cover nfpc={nfpc} with overlap={n_overlap}"
        )
        return adj
    return gulp_size
