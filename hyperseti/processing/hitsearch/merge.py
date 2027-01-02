"""Merging of duplicate hits: the same signal found at several drifts, boxcars or gulps."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ...utils.log import get_logger

logger = get_logger('hyperseti.hits')


# merge_hits compares up to this many hits at once with their neighbours, up to this many pairs
MERGE_BLOCK = 256
MERGE_PAIRS = 1 << 18


def merge_hits(hitlist: pd.DataFrame, use_physical_drift: bool = False,
               delta_dd: float | None = None,
               track_duration: float | None = None,
               f_step_hz: float | None = None,
               track_overlap_min_boxcar: int = 16) -> pd.DataFrame:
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
