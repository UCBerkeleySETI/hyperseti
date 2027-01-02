"""Checking cadence events against the data of the scans that should not contain them."""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import pandas as pd

from ..utils.drift import drift_denominator
from ..utils.log import get_logger
from .base import EventSearch, find_events, get_event_search
from .scan import Scan

logger = get_logger('hyperseti.cadence')

# Channels on either side of a track that set the local background and noise
_BACKGROUND_CHANNELS = 700


class _BlockReader:
    """Reads channel ranges of one scan, keeping the last few blocks in memory.

    Compressed HDF5 data is stored in chunks of up to a coarse channel, so reading each
    event's few thousand channels separately would decompress the same chunk many times.
    """

    def __init__(self, filename: str, n_keep: int = 2) -> None:
        """Open filename; blocks hold at most 2^20 channels and 2^28 samples per beam."""
        from ..io import load_data
        self.ds = load_data(filename)
        self.n_time, self.n_beam, self.n_chan = self.ds.shape
        self.f0_hz = float(self.ds.frequency.start.to('Hz').value)
        self.foff_hz = float(self.ds.frequency.step.to('Hz').value)
        self.tsamp = float(self.ds.time.step.to('s').value)
        self.block = 2 ** int(np.clip(np.log2(2 ** 28 / max(self.n_time, 1)), 14, 20))
        self.n_keep = n_keep
        self._blocks = OrderedDict()

    def close(self) -> None:
        """Close the file."""
        self._blocks.clear()
        self.ds.close()

    def read(self, lo: int, hi: int, beam: int) -> np.ndarray:
        """Data of channels lo to hi - 1 in one beam, as a (time, channel) float array."""
        parts = []
        for b in range(lo // self.block, (hi - 1) // self.block + 1):
            if (b, beam) not in self._blocks:
                while len(self._blocks) >= self.n_keep:
                    self._blocks.popitem(last=False)
                sel = {'frequency': slice(b * self.block, min((b + 1) * self.block, self.n_chan)),
                       'beam_id': slice(beam, beam + 1)}
                self._blocks[b, beam] = self.ds.sel(sel, space='cpu').data[:, 0]
            start = b * self.block
            parts.append(self._blocks[b, beam][:, max(lo - start, 0):hi - start])
        return np.concatenate(parts, axis=1).astype('float64')


def track_strength(reader: _BlockReader, f_mid_hz: float, drift: float, beam: int = 0,
                   search_channels: int = 3) -> float:
    """ Strength of a signal along a drift path, as the median over time of its S/N per time step

    The median, times sqrt(N_time), is close to the usual S/N for a steady signal. Unlike a
    sum, it hardly changes when a bright signal crosses the path, because that affects only a
    few time steps. Nearby paths, up to search_channels away and one drift step steeper or
    shallower, are also tried, and the highest value is returned.

    Args:
        reader (_BlockReader): the scan's data.
        f_mid_hz (float): frequency at the middle of the scan (Hz).
        drift (float): drift rate (Hz/s).
        beam (int): beam index.
        search_channels (int): largest offset to try (channels).

    Returns:
        float: the strength, or NaN if the path leaves the band or the data has no noise.
    """
    n_time = reader.n_time
    t = (np.arange(n_time) - 0.5 * (n_time - 1)) * reader.tsamp
    step = abs(reader.foff_hz) / (drift_denominator(n_time) * reader.tsamp)
    # (drift trial, time) channel of the path
    path = (f_mid_hz - reader.f0_hz + np.outer(drift + step * np.arange(-1, 2), t)) / reader.foff_hz
    chan = np.round(path).astype('int64')
    lo, hi = int(chan.min()) - search_channels, int(chan.max()) + search_channels + 1
    if lo < 0 or hi > reader.n_chan:
        return np.nan
    lo_bg, hi_bg = max(lo - _BACKGROUND_CHANNELS, 0), min(hi + _BACKGROUND_CHANNELS, reader.n_chan)
    d = reader.read(lo_bg, hi_bg, beam)
    d -= np.median(d, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(d))
    if not noise > 0:
        return np.nan
    offsets = np.arange(-search_channels, search_channels + 1)
    # (drift trial, time, offset) samples along each path
    along = d[np.arange(n_time)[None, :, None], chan[:, :, None] - lo_bg + offsets]
    return float(np.median(along, axis=1).max() / noise * np.sqrt(n_time))


def _path_at(t_hits: np.ndarray, f_hits: np.ndarray, d_hits: np.ndarray, t: float) -> tuple[float, float]:
    """(frequency, drift rate) at time t of the path through an event's hits.

    Between two hits the path is a cubic that matches both frequencies and drift rates.
    Outside them it continues at the drift rate of the nearest hit.
    """
    k = int(np.searchsorted(t_hits, t))
    if k == 0 or k == len(t_hits):
        k = min(k, len(t_hits) - 1)
        return f_hits[k] + d_hits[k] * (t - t_hits[k]), d_hits[k]
    from scipy.interpolate import CubicHermiteSpline
    path = CubicHermiteSpline(t_hits[k - 1:k + 1], f_hits[k - 1:k + 1], d_hits[k - 1:k + 1])
    return float(path(t)), float(path(t, 1))


def check_events(events: pd.DataFrame, scans: list[Scan], min_strength: float = 5.0, max_ratio: float = 0.5,
                 search_channels: int = 3, other_beams: bool = False,
                 data_dir: str | os.PathLike | None = None) -> pd.DataFrame:
    """ Measure each event along its own path in the scans that should not contain it

    This finds interference that has no hit in the OFF scans, because it is below the search
    threshold there or hidden by stronger signals. It works on the events of any method.

    An event passes if its strength (see track_strength) in every reference is below
    min_strength, or below max_ratio times its median strength in the ON scans. References
    are the OFF scans and, with other_beams, the other beams of the ON scans.

    An event whose path runs within search_channels of steady interference fails, even if it
    drifts alongside that interference and is otherwise different.

    Args:
        events (pd.DataFrame): events table, as returned by find_events.
        scans (list of Scan): the scans it was made from. Their data files are read.
        min_strength (float): strength that counts as a detection in a reference.
        max_ratio (float): fraction of the event's ON strength allowed in a reference, for a
            bright source that leaks into it.
        search_channels (int): largest offset from the path to search (channels).
        other_beams (bool): also check the other beams of the ON scans.
        data_dir (str or PathLike): directory to look for the data files in, if they have moved.

    Returns:
        pd.DataFrame: a copy of events with the added columns on_strength (in that row's ON
        scan), ref_strength (the highest in any reference), ref_scan_idx and ref_beam_idx
        (where that was; -1 if no reference covers the path), and data_check_pass.
    """
    out = events.copy()
    n_rows = len(out)
    on_strength = np.full(n_rows, np.nan)
    event_id = out['event_id'].to_numpy(dtype='int64')
    scan_idx = out['scan_idx'].to_numpy(dtype='int64')
    beam_idx = out['beam_idx'].to_numpy(dtype='int64') if 'beam_idx' in out.columns else np.zeros(n_rows, dtype='int64')
    drift = out['drift_rate'].to_numpy(dtype='float64')
    t0 = scans[0].tstart if scans else 0.0
    t_mid = np.array([(s.tstart - t0) * 86400.0 + 0.5 * drift_denominator(s.n_time) * s.tsamp for s in scans])
    half = np.array([0.5 * drift_denominator(s.n_time) * s.tsamp for s in scans])
    f_mid = out['f_start'].to_numpy(dtype='float64') * 1e6
    if n_rows:
        f_mid = f_mid + drift * half[scan_idx]

    ids, code = np.unique(event_id, return_inverse=True)
    rows_of = [np.flatnonzero(code == n) for n in range(len(ids))]
    rows_of = [r[np.argsort(scan_idx[r], kind='mergesort')] for r in rows_of]
    order = np.argsort([f_mid[r[0]] for r in rows_of]) if rows_of else []   # so blocks are read once
    best = np.full(len(ids), np.nan)
    best_scan = np.full(len(ids), -1, dtype='int64')
    best_beam = np.full(len(ids), -1, dtype='int64')

    for k, scan in enumerate(scans):
        if n_rows == 0 or (scan.is_on and not other_beams and not (scan_idx == k).any()):
            continue
        reader = _BlockReader(scan.resolve_path(data_dir))
        try:
            jobs = []      # (beam, event, row of its hit in this scan or None)
            for n in order:
                r = rows_of[n]
                beam = int(beam_idx[r[0]])
                in_scan = r[scan_idx[r] == k]
                if scan.is_on:
                    jobs += [(beam, n, i) for i in in_scan]
                    if other_beams:
                        jobs += [(b, n, None) for b in range(reader.n_beam) if b != beam]
                else:
                    jobs.append((beam, n, None))
            for beam, n, i in sorted(jobs, key=lambda job: job[0]):    # stable: still in frequency order
                if i is not None:
                    on_strength[i] = track_strength(reader, f_mid[i], drift[i], beam, search_channels)
                    continue
                r = rows_of[n]
                f, d = _path_at(t_mid[scan_idx[r]], f_mid[r], drift[r], t_mid[k])
                # Half a drift step of error moves the path by half a channel for each scan length away
                gap = np.abs(t_mid[scan_idx[r]] - t_mid[k]).min() / (2.0 * half[k]) if half[k] > 0 else 0.0
                s = track_strength(reader, f, d, beam, search_channels + int(0.5 * gap))
                if s > best[n] or (np.isnan(best[n]) and not np.isnan(s)):
                    best[n], best_scan[n], best_beam[n] = s, k, beam
        finally:
            reader.close()

    limit = np.full(len(ids), float(min_strength))
    for n, r in enumerate(rows_of):
        seen = on_strength[r][np.isfinite(on_strength[r])]
        if len(seen):
            limit[n] = max(limit[n], max_ratio * float(np.median(seen)))
    passed = ~(best >= limit)      # NaN, where no reference covers the path, passes
    out['on_strength'] = on_strength
    out['ref_strength'] = best[code]
    out['ref_scan_idx'] = best_scan[code]
    out['ref_beam_idx'] = best_beam[code]
    out['data_check_pass'] = passed[code]
    return out


def _renumber(events: pd.DataFrame) -> pd.DataFrame:
    """Events with event_id counting from 0, in the same order."""
    events = events.reset_index(drop=True)
    events['event_id'] = np.unique(events['event_id'].to_numpy(dtype='int64'), return_inverse=True)[1]
    return events


def search_events(scans: list[Scan], method: str | EventSearch = 'seticore', method_kwargs: dict | None = None,
                  data_check: bool | dict | None = None,
                  data_dir: str | os.PathLike | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ Find events in the hit tables, then optionally check them against the data

    Args:
        scans (list of Scan): scans in time order.
        method (str or EventSearch): event search method (see find_events).
        method_kwargs (dict): constructor arguments for the method.
        data_check (bool, dict or None): True or False turns check_events() on or off, and a
            dict turns it on with those arguments. None is the method's own default: on for
            'track', off for the others. If the data files cannot be found, None skips the
            check with a warning; True or a dict raises an error.
        data_dir (str or PathLike): directory to look for the data files in, if they have moved.

    Returns:
        (pd.DataFrame, pd.DataFrame): the events, and those the data check rejected (empty if
        it is off). Each table's event_id counts from 0.

    Raises:
        FileNotFoundError: If data_check is True or a dict, and a data file is missing.
    """
    search = get_event_search(method, **(method_kwargs or {}))
    events = find_events(scans, method=search)
    if data_check is None:
        data_check = search.data_check_default
        missing = [s.filename for s in scans if not os.path.exists(s.resolve_path(data_dir))]
        if data_check and len(events) and missing:
            logger.warning(f"Data check skipped: {missing[0]!r} not found. Many of the {search.name!r} method's events "
                           "may be interference; pass data_dir if the data files have moved")
            data_check = False
    if data_check is False:
        return events, events.iloc[:0].copy()
    options = dict(data_check) if isinstance(data_check, dict) else {}
    options.setdefault('data_dir', data_dir)
    if getattr(search, 'beam_leakage', None) is not None:
        options.setdefault('other_beams', True)      # the method compares beams, so check them too
    checked = check_events(events, scans, **options)
    passed = checked['data_check_pass'].to_numpy(dtype=bool)
    good, rejected = _renumber(checked[passed]), _renumber(checked[~passed])
    logger.info(f"Data check: {good['event_id'].nunique()} events passed, {rejected['event_id'].nunique()} rejected "
                "because the signal is also in the reference data")
    return good, rejected
