"""The seticore event search."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.log import get_logger
from .base import EventSearch, register_event_search
from .combs import _CollapsedCombs
from .scan import Scan

logger = get_logger('hyperseti.cadence')


class _ScanChannelIndex:
    """Pre-extracted channel and drift-interval index for a prepared scan (or beam)."""

    def __init__(self, row_pos: np.ndarray, i0: np.ndarray, i1: np.ndarray,
                 f_start: np.ndarray, drift_rate: np.ndarray) -> None:
        """Store per-hit arrays (sorted by i0) and build the interval-overlap index.

        Args:
            row_pos (np.ndarray): row positions of the hits in the prepared hit table.
            i0 (np.ndarray): start channels on the reference grid, sorted ascending.
            i1 (np.ndarray): end channels on the reference grid.
            f_start (np.ndarray): start frequencies (MHz).
            drift_rate (np.ndarray): drift rates (Hz/s).
        """
        self.row_pos = row_pos
        self.i0 = i0
        self.i1 = i1
        self.f_start = f_start
        self.drift_rate = drift_rate

        if len(i0):
            i_lo = np.minimum(i0, i1)
            i_hi = np.maximum(i0, i1)
            order = np.argsort(i_lo, kind='mergesort')
            self.lo_by_lo = i_lo[order]
            self.hi_by_lo = i_hi[order]
            self.prefix_max_hi = np.maximum.accumulate(self.hi_by_lo)
        else:
            empty_i64 = np.empty(0, dtype='int64')
            self.lo_by_lo = empty_i64
            self.hi_by_lo = empty_i64
            self.prefix_max_hi = empty_i64

    @classmethod
    def from_prepared(cls, h: pd.DataFrame, mask: np.ndarray | None = None) -> _ScanChannelIndex:
        """Build an index from a prepared hit table (with _i0, _i1 columns, sorted by _i0).

        Args:
            h (pd.DataFrame): prepared hit table from SeticoreEventSearch._prepare.
            mask (np.ndarray): optional boolean row selection (e.g. one beam).

        Returns:
            _ScanChannelIndex: index over the selected rows.
        """
        n = len(h)
        if n == 0:
            empty_i64 = np.empty(0, dtype='int64')
            empty_f64 = np.empty(0, dtype='float64')
            return cls(empty_i64, empty_i64, empty_i64, empty_f64, empty_f64)

        row_pos = np.arange(n, dtype='int64')
        i0 = h['_i0'].to_numpy(dtype='int64')
        i1 = h['_i1'].to_numpy(dtype='int64')
        f_start = h['f_start'].to_numpy(dtype='float64')
        drift_rate = h['drift_rate'].to_numpy(dtype='float64')
        if mask is not None:
            row_pos = row_pos[mask]
            i0 = i0[mask]
            i1 = i1[mask]
            f_start = f_start[mask]
            drift_rate = drift_rate[mask]
        return cls(row_pos, i0, i1, f_start, drift_rate)

    def slice_i0(self, lo: int, hi: int) -> tuple[int, int]:
        """Return [a, b) index range in `i0` where `lo <= i0 <= hi`.

        Args:
            lo (int): lowest start channel (inclusive).
            hi (int): highest start channel (inclusive).

        Returns:
            (int, int): a and b, so that ``i0[a:b]`` holds the matching hits.
        """
        a = int(np.searchsorted(self.i0, lo, 'left'))
        b = int(np.searchsorted(self.i0, hi, 'right'))
        return a, b

    def count_overlap(self, q_lo: int, q_hi: int) -> int:
        """Count hits whose drift interval [min(i0, i1), max(i0, i1)] overlaps [q_lo, q_hi].

        Args:
            q_lo (int): lowest channel of the query range (inclusive).
            q_hi (int): highest channel of the query range (inclusive).

        Returns:
            int: number of overlapping hits.
        """
        right = int(np.searchsorted(self.lo_by_lo, q_hi, 'right'))
        if right == 0:
            return 0
        left = int(np.searchsorted(self.prefix_max_hi[:right], q_lo, 'left'))
        if left >= right:
            return 0
        return int(np.count_nonzero(self.hi_by_lo[left:right] >= q_lo))


@register_event_search
class SeticoreEventSearch(EventSearch):
    """ seticore / seticore2 event search (find_events.cpp)

    For each hit in the first ON scan (zero-drift hits removed):
      1. In every ON scan (matching ``beam_idx`` when present), extrapolate the hit's
         drift path to that scan's start time; there must be exactly one hit starting
         within +/- wiggle_on channels (and optionally within max_drift_diff).
      2. Take the channel range covered by those ON hits' drift paths.
      3. Every scan (matching ``beam_idx`` when present) must have the right number of
         hits whose drift interval [min(i0, i1), max(i0, i1)] overlaps that range
         +/- wiggle_off channels: one for ON scans, none for OFF scans. The teeth of a
         comb that comb blanking collapsed to one OFF hit count as OFF hits too.

    Differences from seticore2: hits are matched on a common frequency grid (so scans
    need not share fch1); the expected channel uses the drift rate rather than rounded
    drift steps; the range check in step 3 is [low - wiggle_off, high + wiggle_off]
    (seticore2 has high - wiggle_off, an apparent typo) and checks full drift-interval
    overlap; multi-beam observations isolate matches and OFF vetoes per beam_idx; and
    a range with two or more hits counts as two or more (seticore2 can miss a second hit
    beyond the range).

    Args:
        wiggle_on (int): channel tolerance for matching ON hits (seticore: 10)
        wiggle_off (int): channel padding for the ON/OFF count check (seticore: 50)
        snr_on (float): minimum SNR for ON hits (None: use all hits given)
        snr_off (float): minimum SNR for an OFF hit to veto an event (None: all)
        remove_zero_drift (bool): drop zero-drift hits from ON scans (seticore: True)
        drift_tol (float): drift-rate uncertainty (Hz/s). The ON matching window grows by
                           |t_scan - t_first| * drift_tol / |foff| channels, which allows for
                           drift-rate measurement error and changing drift (e.g. spacecraft).
                           0 (default) reproduces seticore's fixed window.
        max_drift_diff (float): optional maximum |drift_rate - drift_first| (Hz/s) allowed
                                across matched ON hits (None: do not constrain drift rate).
    """
    name = 'seticore'

    def __init__(self, wiggle_on: int = 10, wiggle_off: int = 50, snr_on: float | None = None,
                 snr_off: float | None = None, remove_zero_drift: bool = True, drift_tol: float = 0.0,
                 max_drift_diff: float | None = None) -> None:
        """Store the search parameters (see the class docstring)."""
        self.drift_tol = drift_tol
        self.wiggle_on = wiggle_on
        self.wiggle_off = wiggle_off
        self.snr_on = snr_on
        self.snr_off = snr_off
        self.remove_zero_drift = remove_zero_drift
        self.max_drift_diff = max_drift_diff

    def _prepare(self, scans: list[Scan]) -> list[pd.DataFrame]:
        """ Filter hits, and put start/end channel on the first scan's frequency grid """
        ref = scans[0]
        prepared = []
        for s in scans:
            h = s.hits if s.hits is not None else pd.DataFrame(columns=['f_start', 'drift_rate', 'snr'])
            h = h.reset_index(drop=True)
            snr_min = self.snr_on if s.is_on else self.snr_off
            if snr_min is not None and len(h):
                h = h[h['snr'] >= snr_min]
            if s.is_on and self.remove_zero_drift and len(h):
                h = h[h['drift_rate'] != 0]
            h = h.copy()
            if len(h) == 0:
                h['_i0'] = np.empty(0, dtype='int64')
                h['_i1'] = np.empty(0, dtype='int64')
                prepared.append(h)
                continue
            f_start = h['f_start'].to_numpy(dtype='float64')
            drift_rate = h['drift_rate'].to_numpy(dtype='float64')
            dt_span = max(s.n_time - 1, 0) * s.tsamp if s.n_time > 0 else s.duration
            f_end_calc = f_start + drift_rate * dt_span / 1e6
            if 'f_end' in h.columns:
                f_end_col = pd.to_numeric(h['f_end'], errors='coerce').to_numpy(dtype='float64')
                f_end = np.where(np.isfinite(f_end_col), f_end_col, f_end_calc)
            else:
                f_end = f_end_calc
            h['_i0'] = np.round((f_start - ref.fch1) / ref.foff).astype('int64')
            h['_i1'] = np.round((f_end - ref.fch1) / ref.foff).astype('int64')
            h = h.sort_values('_i0', kind='mergesort').reset_index(drop=True)
            prepared.append(h)
        return prepared

    @staticmethod
    def _build_scan_index(h: pd.DataFrame, use_beams: bool):
        """Build either a per-beam mapping or a single _ScanChannelIndex for scan hits `h`."""
        if use_beams and 'beam_idx' in h.columns:
            if len(h) == 0:
                return True, {}
            beams = h['beam_idx'].to_numpy(dtype='int64')
            unique_beams = np.unique(beams)
            return True, {
                int(b): _ScanChannelIndex.from_prepared(h, mask=(beams == b))
                for b in unique_beams
            }
        return False, _ScanChannelIndex.from_prepared(h)

    @staticmethod
    def _get_index(scan_entry, beam):
        """The _ScanChannelIndex for beam (or the scan's only index); None if the beam has no hits."""
        has_beam, idx_obj = scan_entry
        if not has_beam:
            return idx_obj
        return idx_obj.get(beam)

    @classmethod
    def _empty_events(cls, hits0: pd.DataFrame | None = None) -> pd.DataFrame:
        """Empty events table with event columns plus hits0's public columns."""
        hit_cols = []
        if hits0 is not None:
            hit_cols = [c for c in hits0.columns if not str(c).startswith('_')]
        if not hit_cols:
            hit_cols = ['f_start', 'drift_rate', 'snr']
        events = cls.empty_events(extra_columns=hit_cols)
        if hits0 is not None:
            for c in hits0.columns.intersection(hit_cols).difference(list(cls._FLOAT_COLUMNS)):
                events[c] = events[c].astype(hits0[c].dtype)
        return events

    def find_events(self, scans: list[Scan]) -> pd.DataFrame:
        """ Find events with the seticore algorithm (see the class docstring)

        Args:
            scans (list of Scan): scans in time order.

        Returns:
            pd.DataFrame: one row per (event, ON scan): event_id, scan_idx, filename,
            then the matched hit's columns, sorted by event_id and scan_idx. Empty
            (with those columns) if there are no scans, no ON scan, or no events.
        """
        if not scans:
            return self._empty_events()
        on_scan_indices = [i for i, s in enumerate(scans) if s.is_on]
        if not on_scan_indices:
            return self._empty_events()
        first_on = on_scan_indices[0]
        hits = self._prepare(scans)
        if len(hits[first_on]) == 0:
            logger.info("SeticoreEventSearch: 0 events from 0 candidate ON hits")
            return self._empty_events(hits[first_on])

        ref = scans[0]
        ref_on = scans[first_on]
        use_beams = any('beam_idx' in hits[i].columns for i in on_scan_indices)
        scan_indices = [self._build_scan_index(h, use_beams) for h in hits]
        off_hits = [h for h, s in zip(hits, scans) if not s.is_on]
        off_combs = {
            beam: [_CollapsedCombs(h[h['beam_idx'] == beam] if use_beams and 'beam_idx' in h.columns else h)
                   for h in off_hits]
            for beam in (hits[first_on]['beam_idx'].unique() if 'beam_idx' in hits[first_on].columns
                         else [0 if use_beams else None])
        }
        dt_s = [(s.tstart - ref_on.tstart) * 86400.0 for s in scans]
        denom_hz = abs(ref.foff * 1e6)
        wiggles = [
            self.wiggle_on + int(np.ceil(abs(dt) * self.drift_tol / denom_hz))
            for dt in dt_s
        ]

        f0_arr = hits[first_on]['f_start'].to_numpy(dtype='float64')
        dr0_arr = hits[first_on]['drift_rate'].to_numpy(dtype='float64')
        beam0_arr = (
            hits[first_on]['beam_idx'].to_numpy(dtype='int64')
            if (use_beams and 'beam_idx' in hits[first_on].columns)
            else None
        )

        by_scan = {i: ([], []) for i in on_scan_indices}
        n_events = 0
        n_scans = len(scans)

        for pos0 in range(len(hits[first_on])):
            f0 = float(f0_arr[pos0])
            dr0 = float(dr0_arr[pos0])
            if beam0_arr is not None:
                beam0 = int(beam0_arr[pos0])
            elif use_beams:
                beam0 = 0
            else:
                beam0 = None

            matched = {}
            looks_ok = True
            lo = np.iinfo('int64').max
            hi = np.iinfo('int64').min
            for i in on_scan_indices:
                idx = self._get_index(scan_indices[i], beam0)
                if idx is None or len(idx.i0) == 0:
                    looks_ok = False
                    break
                f_exp = f0 + dr0 * dt_s[i] / 1e6
                i_exp = int(np.round((f_exp - ref.fch1) / ref.foff))
                w = wiggles[i]
                a, b = idx.slice_i0(i_exp - w, i_exp + w)
                if b - a != 1:
                    looks_ok = False
                    break
                if self.max_drift_diff is not None and abs(float(idx.drift_rate[a]) - dr0) > self.max_drift_diff:
                    looks_ok = False
                    break
                matched[i] = int(idx.row_pos[a])
                c0 = int(idx.i0[a])
                c1 = int(idx.i1[a])
                lo = min(lo, c0, c1)
                hi = max(hi, c0, c1)
            if not looks_ok:
                continue

            # ON scans must have exactly one hit overlapping the range, OFF scans none
            q_lo = lo - self.wiggle_off
            q_hi = hi + self.wiggle_off
            good = True
            for i in range(n_scans):
                idx = self._get_index(scan_indices[i], beam0)
                n_hit = 0 if idx is None else idx.count_overlap(q_lo, q_hi)
                if n_hit != (1 if scans[i].is_on else 0):
                    good = False
                    break
            if not good:
                continue
            if any(combs.any_tooth_overlaps(q_lo, q_hi, ref.foff * 1e6)
                   for combs in off_combs.get(beam0, ())):
                continue

            for i, row_pos in matched.items():
                eids, positions = by_scan[i]
                eids.append(n_events)
                positions.append(row_pos)
            n_events += 1

        logger.info(f"SeticoreEventSearch: {n_events} events from {len(hits[first_on])} candidate ON hits")
        if n_events == 0:
            return self._empty_events(hits[first_on])

        parts = []
        for i, (eids, positions) in by_scan.items():
            if not positions:
                continue
            df_i = hits[i].iloc[positions].drop(columns=['_i0', '_i1'], errors='ignore').copy()
            df_i.insert(0, 'filename', scans[i].filename)
            df_i.insert(0, 'scan_idx', np.int64(i))
            df_i.insert(0, 'event_id', np.asarray(eids, dtype='int64'))
            parts.append(df_i)

        events = pd.concat(parts, ignore_index=True)
        return events.sort_values(['event_id', 'scan_idx'], kind='mergesort').reset_index(drop=True)
