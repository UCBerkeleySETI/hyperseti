""" Cadence (ON-OFF) event search

A cadence is a list of scans alternating between a target (ON) and other positions
(OFF), e.g. ABACAD. An *event* is a signal seen in every ON scan, along a consistent
drift path, and in no OFF scan.

Event search methods are pluggable. A method is a subclass of EventSearch that
implements find_events(scans) and is registered with @register_event_search:

    @register_event_search
    class MyEventSearch(EventSearch):
        name = 'mine'
        def __init__(self, my_param=1.0):
            self.my_param = my_param
        def find_events(self, scans):
            ...   # return a DataFrame as described in EventSearch.find_events
            return events

and is then selected by name: find_et_cadence(..., method='mine', method_kwargs={...}).

Bundled methods:
    'seticore': the seticore / seticore2 algorithm (find_events.cpp), see SeticoreEventSearch.
    'hdbscan': HDBSCAN track, comb, and property clustering with midpoint-frequency
               matching, see HDBSCANEventSearch.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

from .log import get_logger
logger = get_logger('hyperseti.cadence')

_CLUSTER_EXPORTS = {'midpoint_frequency_diff', 'find_frequency_combs', 'prefilter_candidates'}


def __getattr__(name: str):
    """Lazy re-export of clustering utilities so importing cadence stays light."""
    if name in _CLUSTER_EXPORTS:
        from . import cadence_cluster
        return getattr(cadence_cluster, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from .data_array import DataArray
    from .hit_browser import HitBrowser

EVENT_SEARCH_METHODS = {}


@dataclass
class Scan:
    """ One scan in a cadence: its hit table and the metadata needed to compare scans """
    hits: pd.DataFrame
    tstart: float            # MJD of first sample
    tsamp: float             # s
    n_time: int
    fch1: float              # MHz, frequency of channel 0
    foff: float              # MHz
    n_chan: int
    is_on: bool
    source: str = ''
    filename: str = ''

    @property
    def duration(self) -> float:
        """Scan length, n_time * tsamp (s)."""
        return self.n_time * self.tsamp

    def resolve_path(self, data_dir: str | os.PathLike | None = None) -> str:
        """Return path to this scan's data file, looking in ``data_dir`` by basename if moved."""
        path = self.filename
        if data_dir is not None:
            candidate = os.path.join(os.fspath(data_dir), os.path.basename(path))
            if os.path.exists(candidate):
                path = candidate
        return path

    @classmethod
    def from_data_array(cls, hits: pd.DataFrame, data_array: DataArray, is_on: bool) -> Scan:
        """Build a Scan from a hit table and the (time, beam_id, frequency) data it came from.

        Args:
            hits (pd.DataFrame): hit table for this scan.
            data_array (DataArray): the scan's data; only its metadata is read (start
                time, time step, shape, frequency scale, attrs['source'], filename).
            is_on (bool): True for an ON (target) scan.

        Returns:
            Scan: the scan, with frequencies in MHz and tsamp in s.
        """
        ds = data_array
        return cls(hits=hits, tstart=ds.time.time_start.mjd, tsamp=ds.time.step.to('s').value,
                   n_time=ds.shape[0], fch1=ds.frequency.start.to('MHz').value,
                   foff=ds.frequency.step.to('MHz').value, n_chan=ds.shape[2], is_on=is_on,
                   source=str(ds.attrs.get('source', '')),
                   filename=ds._filename or ds.attrs.get('name', ''))


class EventSearch(ABC):
    """ Abstract base class for cadence event search methods

    Contract for subclasses:
        name (str): registry name (class attribute), used by find_et_cadence(method=...)
        find_events(scans) -> DataFrame: pure function of the scans' hit tables and
            metadata; it must not read data files, so methods run anywhere a hit table does.
    The returned DataFrame has one row per (event, ON scan) and at least the columns in
    EVENT_COLUMNS, plus the matched hit's columns; it is empty (with those columns) when
    there are no events. empty_events() builds that.
    """
    name = None
    EVENT_COLUMNS = ('event_id', 'scan_idx', 'filename')
    _FLOAT_COLUMNS = frozenset({'f_start', 'f_end', 'drift_rate', 'snr', 'ddsk', 'hit_sk', 'blk_sk',
                                't_mid', 'f_mid'})

    @abstractmethod
    def find_events(self, scans: list[Scan]) -> pd.DataFrame:
        """ Find events in a cadence

        Args:
            scans (list of Scan): scans in time order

        Returns:
            events (pd.DataFrame): one row per (event, ON scan), with columns
                event_id, scan_idx, filename, plus the matched hit's columns.
                Empty DataFrame if no events.
        """

    @classmethod
    def empty_events(cls, extra_columns: Sequence[str] = ()) -> pd.DataFrame:
        """ Empty events table with the required columns

        Args:
            extra_columns (sequence of str): columns to add after EVENT_COLUMNS.

        Returns:
            pd.DataFrame: empty table with appropriate dtypes ('filename' object,
            float columns float64, integer index/count columns int64).
        """
        cols = {}
        for c in tuple(cls.EVENT_COLUMNS) + tuple(extra_columns):
            if c == 'filename':
                dtype = 'object'
            elif c in cls._FLOAT_COLUMNS:
                dtype = 'float64'
            else:
                dtype = 'int64'
            cols[c] = pd.Series([], dtype=dtype)
        return pd.DataFrame(cols)


def register_event_search(cls: type[EventSearch]) -> type[EventSearch]:
    """ Class decorator: register an EventSearch subclass under cls.name

    A class registered under an existing name replaces the earlier one.

    Args:
        cls (type): EventSearch subclass with a ``name`` class attribute.

    Returns:
        type: cls, unchanged.

    Raises:
        ValueError: If cls.name is empty or None.
    """
    if not cls.name:
        raise ValueError("EventSearch subclasses need a name")
    EVENT_SEARCH_METHODS[cls.name] = cls
    return cls


def get_event_search(method: str | EventSearch = 'seticore', **kwargs) -> EventSearch:
    """ Return an EventSearch instance, by name or as-is

    Args:
        method (str or EventSearch): registered method name (see EVENT_SEARCH_METHODS),
            or an EventSearch instance, which is returned unchanged.
        **kwargs: constructor arguments for a method given by name (ignored for an
            instance).

    Returns:
        EventSearch: the event search instance.

    Raises:
        ValueError: If method is a name that is not registered.
    """
    if isinstance(method, EventSearch):
        return method
    if method not in EVENT_SEARCH_METHODS:
        raise ValueError(f"Unknown event search method '{method}'. Registered: {sorted(EVENT_SEARCH_METHODS)}")
    return EVENT_SEARCH_METHODS[method](**kwargs)


def parse_cadence(pattern: str | Sequence[bool], n_scans: int) -> list[bool]:
    """ ON/OFF flags from a pattern string ('ABACAD': ON = first letter) or list of bools

    Args:
        pattern (str or sequence of bool): pattern string, one letter per scan (scans
            with the first letter are ON), or one truthy (ON) / falsy (OFF) value per scan.
        n_scans (int): number of scans the pattern must describe.

    Returns:
        list of bool: True for each ON scan.

    Raises:
        ValueError: If the pattern does not have n_scans entries.
    """
    if isinstance(pattern, str):
        if len(pattern) != n_scans:
            raise ValueError(f"Cadence pattern '{pattern}' has {len(pattern)} entries for {n_scans} scans")
        return [c == pattern[0] for c in pattern]
    flags = [bool(x) for x in pattern]
    if len(flags) != n_scans:
        raise ValueError(f"Cadence pattern has {len(flags)} entries for {n_scans} scans")
    return flags


def check_cadence(scans: list[Scan], rtol: float = 1e-6) -> None:
    """ Check scans share a frequency setup and time resolution (as seticore requires)

    Differing n_time, several ON source names, or an OFF scan with the ON source name
    only log warnings.

    Args:
        scans (list of Scan): scans in time order (an empty list passes).
        rtol (float): relative tolerance for comparing foff and tsamp.

    Raises:
        ValueError: If a scan's foff or tsamp differs from the first scan's.
    """
    if not scans:
        return
    s0 = scans[0]
    for s in scans[1:]:
        for key in ('foff', 'tsamp'):
            # atol=0: foff is ~1e-6 MHz, so np.isclose's default atol (1e-8) would swamp rtol
            if not np.isclose(getattr(s, key), getattr(s0, key), rtol=rtol, atol=0):
                raise ValueError(f"Scan {s.filename}: {key}={getattr(s, key)} differs from {getattr(s0, key)}")
        if s.n_time != s0.n_time:
            logger.warning(f"Scan {s.filename}: n_time={s.n_time} differs from {s0.n_time}")
    on_sources = {s.source for s in scans if s.is_on and s.source}
    if len(on_sources) > 1:
        logger.warning(f"ON scans have different source names: {on_sources}")
    for s in scans:
        if not s.is_on and s.source and s.source in on_sources:
            logger.warning(f"OFF scan {s.filename} has the ON source name '{s.source}'")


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


class _CollapsedCombs:
    """Tooth positions of the frequency combs in a scan's (or beam's) hit table.

    ``hitsearch.comb_blanking`` keeps one hit per comb, so the other teeth are missing from
    the hit table. They are rebuilt here from the comb_* columns as f_start + k * spacing,
    for the whole numbers k that cover comb_f_min to comb_f_max. Dense packs without a
    regular spacing (NaN ``comb_spacing_hz``) cannot be rebuilt and are left out.
    """

    COLUMNS = ('comb_n_teeth', 'comb_spacing_hz', 'comb_f_min', 'comb_f_max')

    def __init__(self, hits: pd.DataFrame) -> None:
        """Collect the regularly spaced combs in hits.

        Args:
            hits (pd.DataFrame): hit table; without comb_* columns there are no combs.
        """
        if all(c in hits.columns for c in self.COLUMNS):
            is_comb = (hits['comb_n_teeth'] > 1) & (hits['comb_spacing_hz'] > 0)
            hits = hits[is_comb]
        else:
            hits = hits.iloc[:0]
        self.rows = hits
        if len(hits) == 0:
            return
        f_start = hits['f_start'].to_numpy(dtype='float64')
        self.spacing_hz = hits['comb_spacing_hz'].to_numpy(dtype='float64')
        # Tooth numbers of the lowest and highest teeth, relative to the hit that was kept
        self.k_min = np.round((hits['comb_f_min'].to_numpy(dtype='float64') - f_start) * 1e6 / self.spacing_hz)
        self.k_max = np.round((hits['comb_f_max'].to_numpy(dtype='float64') - f_start) * 1e6 / self.spacing_hz)

    def __len__(self) -> int:
        """Number of combs."""
        return len(self.rows)

    def any_tooth_overlaps(self, q_lo: int, q_hi: int, foff_hz: float) -> bool:
        """True if the drift interval of any comb tooth overlaps channels [q_lo, q_hi].

        Args:
            q_lo (int): lowest channel of the query range (inclusive).
            q_hi (int): highest channel of the query range (inclusive).
            foff_hz (float): channel width (Hz); negative if frequency falls with channel.

        Returns:
            bool: True if a tooth overlaps the range.
        """
        if len(self) == 0:
            return False
        i0 = self.rows['_i0'].to_numpy(dtype='float64')
        i1 = self.rows['_i1'].to_numpy(dtype='float64')
        spacing_ch = self.spacing_hz / abs(foff_hz)
        # Number the teeth by rising channel, which is falling frequency if foff < 0
        first, last = (self.k_min, self.k_max) if foff_hz > 0 else (-self.k_max, -self.k_min)
        first = np.maximum(first, np.ceil((q_lo - np.maximum(i0, i1)) / spacing_ch))
        last = np.minimum(last, np.floor((q_hi - np.minimum(i0, i1)) / spacing_ch))
        return bool((first <= last).any())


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


@register_event_search
class HDBSCANEventSearch(EventSearch):
    """ HDBSCAN cadence RFI filter and event search with midpoint-frequency comparison

    Combines three stages:
      1. Track clustering (HDBSCAN) using exact midpoint-frequency comparison between
         scans, drift-rate similarity, and signal properties (ddsk/hit_sk and optional
         extra columns) to separate ON-only tracks from ON+OFF RFI tracks.
      2. Frequency comb detection across track summaries using pairwise midpoint
         frequency offsets (e.g. a drifting 100 Hz comb), vetoing combs with OFF hits
         while preserving ON-only multi-tone signals unless max_on_only_comb_size is set.
      3. Non-local signal property clustering (HDBSCAN) in (drift_rate, SK, ...) space
         to veto ON tracks sharing an RFI signature with OFF-contaminated tracks.

    Args:
        snr_on (float): Minimum SNR for ON hits (None: use all hits)
        snr_off (float): Minimum SNR for OFF hits (None: use all hits)
        remove_zero_drift (bool): Mark hits with |drift_rate| <= zero_drift_tol as RFI
        zero_drift_tol (float): Zero-drift threshold in Hz/s (default 0.0)
        freq_tol_hz (float): Midpoint frequency scale at dt=0 in Hz (default 10 * |foff|)
        drift_tol (float): Drift-rate tolerance in Hz/s (default max(2 * |foff| / dur, 1e-3))
        accel_tol (float): Drift-rate acceleration allowance in Hz/s^2 (default 0.0)
        ddsk_tol (float): Transformed SK scale log1p(sk) for track clustering (default 0.75)
        sk_col (str or None): SK column ('auto', 'ddsk', 'hit_sk', or None)
        extra_features (dict): Extra columns {col: scale} or {col: (scale, transform_fn)}
        min_cluster_size (int): HDBSCAN min_cluster_size for track clustering (default 2)
        min_samples (int): HDBSCAN min_samples for track clustering (default 2)
        cluster_selection_epsilon (float): HDBSCAN cluster_selection_epsilon (default 1.0)
        max_distance (float): Maximum pairwise normalized step inside a track cluster (2.0)
        min_on_scans (int): Minimum ON scans required for an event (default: all ON scans)
        max_hits_per_on_scan (int): Optional cap on hits per ON scan in a track
        detect_combs (bool): Enable frequency comb detection (default True)
        comb_min_spacing_hz (float): Minimum comb spacing in Hz (default 20.0)
        comb_max_spacing_hz (float): Maximum comb spacing in Hz (default 1e5)
        comb_tol_hz (float): Comb lattice frequency tolerance in Hz (default max(2*|foff|, 5))
        comb_drift_tol (float): Comb drift tolerance in Hz/s (default: drift_tol)
        comb_ddsk_tol (float): Optional transformed SK tolerance for comb linking (default: ddsk_tol)
        comb_min_size (int): Minimum distinct teeth in a comb (default 3)
        comb_max_gap (int): Maximum missing-tooth gap allowed (default 3)
        comb_max_chance (float): Largest probability that a signal lies on such a comb by accident
            (default 0.01), given how many tracks nearby share its drift rate. None accepts every
            comb with comb_min_size teeth.
        comb_spacings_hz (sequence): Optional known comb spacings (Hz) to check explicitly
        max_on_only_comb_size (int): Optional size threshold to veto even ON-only combs
        enable_property_clustering (bool): Enable non-local property clustering (default True)
        property_min_cluster_size (int): HDBSCAN min_cluster_size for properties (default 3)
        property_min_off_tracks (int): Minimum OFF-contaminated tracks to veto a property cluster (2)
        property_epsilon (float): HDBSCAN cluster_selection_epsilon for properties (default 1.0)
        property_max_distance (float): Max Euclidean step inside a property cluster (default 2.0)
        property_features (sequence or dict): Explicit columns/scales for property clustering
        prefilter (bool): Fast O(N log N) pre-HDBSCAN filter to prune zero-drift hits,
            incomplete ON candidates, and obvious OFF matches before running HDBSCAN (True)
        pre_off_distance (float): Normalized distance within which an ON hit with a direct
            OFF match is vetoed by the pre-filter (default: cluster_selection_epsilon when
            min_samples <= 2, else 0.5 * cluster_selection_epsilon)
    """
    name = 'hdbscan'

    def __init__(self, snr_on: float | None = None, snr_off: float | None = None,
                 remove_zero_drift: bool = True, zero_drift_tol: float = 0.0,
                 freq_tol_hz: float | None = None, drift_tol: float | None = None, accel_tol: float = 0.0,
                 ddsk_tol: float = 0.75, sk_col: str | None = 'auto', extra_features: dict | None = None,
                 min_cluster_size: int = 2, min_samples: int = 2,
                 cluster_selection_epsilon: float = 1.0, max_distance: float = 2.0,
                 min_on_scans: int | None = None, max_hits_per_on_scan: int | None = None,
                 detect_combs: bool = True, comb_min_spacing_hz: float = 20.0,
                 comb_max_spacing_hz: float = 1e5, comb_tol_hz: float | None = None,
                 comb_drift_tol: float | None = None, comb_ddsk_tol: float | None = None,
                 comb_min_size: int = 3, comb_max_gap: int = 3, comb_max_chance: float | None = 0.01,
                 comb_spacings_hz: Sequence[float] | None = None,
                 max_on_only_comb_size: int | None = None,
                 enable_property_clustering: bool = True, property_min_cluster_size: int = 3,
                 property_min_off_tracks: int = 2, property_epsilon: float = 1.0,
                 property_max_distance: float = 2.0,
                 property_features: Sequence[str] | dict | None = None,
                 prefilter: bool = True, pre_off_distance: float | None = None) -> None:
        """Store the search parameters (see the class docstring); None means a data-derived default."""
        self.snr_on = snr_on
        self.snr_off = snr_off
        self.remove_zero_drift = remove_zero_drift
        self.zero_drift_tol = zero_drift_tol
        self.freq_tol_hz = freq_tol_hz
        self.drift_tol = drift_tol
        self.accel_tol = accel_tol
        self.ddsk_tol = ddsk_tol
        self.sk_col = sk_col
        self.extra_features = extra_features
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.max_distance = max_distance
        self.min_on_scans = min_on_scans
        self.max_hits_per_on_scan = max_hits_per_on_scan
        self.detect_combs = detect_combs
        self.comb_min_spacing_hz = comb_min_spacing_hz
        self.comb_max_spacing_hz = comb_max_spacing_hz
        self.comb_tol_hz = comb_tol_hz
        self.comb_drift_tol = comb_drift_tol
        self.comb_ddsk_tol = comb_ddsk_tol
        self.comb_min_size = comb_min_size
        self.comb_max_gap = comb_max_gap
        self.comb_max_chance = comb_max_chance
        self.comb_spacings_hz = comb_spacings_hz
        self.max_on_only_comb_size = max_on_only_comb_size
        self.enable_property_clustering = enable_property_clustering
        self.property_min_cluster_size = property_min_cluster_size
        self.property_min_off_tracks = property_min_off_tracks
        self.property_epsilon = property_epsilon
        self.property_max_distance = property_max_distance
        self.property_features = property_features
        self.prefilter = prefilter
        self.pre_off_distance = pre_off_distance
        self.last_prefilter_stats_ = None

    @staticmethod
    def _empty_labeled_table() -> pd.DataFrame:
        """Empty table with the columns label_hits() returns."""
        return pd.DataFrame(columns=[
            'scan_idx', 'filename', 'is_on', 'f_start', 'drift_rate', 'snr',
            't_mid', 'f_mid', 'prefilter_pass', 'cluster_id', 'track_id', 'comb_id',
            'comb_spacing_hz', 'comb_size', 'property_cluster_id',
            'is_rfi', 'rfi_reason', 'is_event', 'event_id',
        ])

    def label_hits(self, scans: list[Scan]) -> pd.DataFrame:
        """ Label every hit in scans with track, comb, property-cluster, RFI, and event info

        Multi-beam cadences (hits with more than one ``beam_idx`` value) are labelled one
        beam at a time, and the cluster, track, comb, property-cluster and event IDs are
        offset so they stay unique across beams. Pre-filter counts are stored in
        ``self.last_prefilter_stats_``.

        Args:
            scans (list of Scan): scans in time order.

        Returns:
            pd.DataFrame: one row per hit, with the hit's columns plus scan_idx, filename,
            is_on, t_mid, f_mid, prefilter_pass, cluster_id, track_id, comb_id,
            comb_spacing_hz, comb_size, property_cluster_id, is_rfi, rfi_reason,
            is_event and event_id (IDs are -1 where not assigned).
        """
        if not scans:
            return self._label_hits_single_beam(scans)

        has_beam = any(
            s.hits is not None and len(s.hits) > 0 and 'beam_idx' in s.hits.columns
            for s in scans
        )
        if not has_beam:
            return self._label_hits_single_beam(scans)

        beam_vals = sorted({
            int(b)
            for s in scans
            if s.hits is not None and len(s.hits) > 0 and 'beam_idx' in s.hits.columns
            for b in s.hits['beam_idx'].dropna().unique()
        })
        if len(beam_vals) <= 1:
            return self._label_hits_single_beam(scans)

        id_cols = ('cluster_id', 'track_id', 'comb_id', 'property_cluster_id', 'event_id')
        offsets = {c: 0 for c in id_cols}
        stats_sum = {
            'n_total': 0, 'n_on': 0, 'n_zero_drift': 0,
            'n_incomplete_on': 0, 'n_pre_off_veto': 0,
            'n_cand_on': 0, 'n_to_hdbscan': 0,
        }
        beam_parts = []
        for b in beam_vals:
            b_scans = []
            for s in scans:
                if s.hits is not None and 'beam_idx' in s.hits.columns:
                    h_b = s.hits[s.hits['beam_idx'] == b].reset_index(drop=True)
                else:
                    h_b = pd.DataFrame(columns=s.hits.columns) if s.hits is not None else None
                b_scans.append(replace(s, hits=h_b))
            df_b = self._label_hits_single_beam(b_scans)
            if self.last_prefilter_stats_ is not None:
                for k in stats_sum:
                    stats_sum[k] += int(self.last_prefilter_stats_.get(k, 0))
            if len(df_b) > 0:
                for c in id_cols:
                    vals = df_b[c].to_numpy(dtype='int64', copy=True)
                    nonneg = vals >= 0
                    if nonneg.any():
                        n_ids = int(vals[nonneg].max()) + 1
                        vals[nonneg] += offsets[c]
                        df_b[c] = vals
                        offsets[c] += n_ids
                beam_parts.append(df_b)

        self.last_prefilter_stats_ = stats_sum
        if not beam_parts:
            return self._empty_labeled_table()
        return pd.concat(beam_parts, ignore_index=True)

    @staticmethod
    def _empty_stats(n_total: int = 0, n_on: int = 0, n_to_hdbscan: int = 0) -> dict[str, int]:
        return {
            'n_total': int(n_total), 'n_on': int(n_on),
            'n_zero_drift': 0, 'n_incomplete_on': 0, 'n_pre_off_veto': 0,
            'n_cand_on': int(n_on), 'n_to_hdbscan': int(n_to_hdbscan),
        }

    @staticmethod
    def _finalize_labeled_df(df: pd.DataFrame, *, prefilter_pass: np.ndarray,
                             cluster_id: np.ndarray, track_id: np.ndarray,
                             comb_id: np.ndarray, comb_spacing: np.ndarray,
                             comb_size: np.ndarray, prop_id: np.ndarray,
                             is_rfi: np.ndarray, rfi_reason: np.ndarray,
                             is_event: np.ndarray, event_id: np.ndarray) -> pd.DataFrame:
        out = df.drop(columns=['_t_mid_s'])
        out['prefilter_pass'] = prefilter_pass
        out['cluster_id'] = cluster_id
        out['track_id'] = track_id
        out['comb_id'] = comb_id
        if 'comb_spacing_hz' in out.columns:
            # From comb blanking: keep it for hits that are not in a comb of tracks
            comb_spacing = np.where(comb_id >= 0, comb_spacing, out['comb_spacing_hz'].to_numpy(dtype='float64'))
        out['comb_spacing_hz'] = comb_spacing
        out['comb_size'] = comb_size
        out['property_cluster_id'] = prop_id
        out['is_rfi'] = is_rfi
        out['rfi_reason'] = rfi_reason
        out['is_event'] = is_event
        out['event_id'] = event_id
        return out

    @staticmethod
    def _rfi_labels(n_hits: int, reasons: Sequence[tuple[np.ndarray, str]]) -> tuple[np.ndarray, np.ndarray]:
        """(is_rfi, rfi_reason) per hit from (mask, reason) pairs; the first mask that is True wins."""
        is_rfi = np.zeros(n_hits, dtype=bool)
        rfi_reason = np.full(n_hits, '', dtype=object)
        for mask, reason in reasons:
            rfi_reason[mask & ~is_rfi] = reason
            is_rfi |= mask
        return is_rfi, rfi_reason

    @staticmethod
    def _match_off_combs(df: pd.DataFrame, f_ref_mhz: float, freq_tol_hz: float, drift_tol: float,
                         accel_tol: float, max_distance: float) -> np.ndarray:
        """Mask of ON hits that lie on a tooth of a comb collapsed to one OFF hit.

        Uses the frequency and drift-rate terms of the track distance only: the other
        properties of the missing teeth (S/N, spectral kurtosis) are not in the hit table.
        """
        from .cadence_cluster import _kinematic_distance_sq
        is_on = df['is_on'].to_numpy(dtype=bool)
        matched = np.zeros(len(df), dtype=bool)
        combs = _CollapsedCombs(df[~is_on])
        if len(combs) == 0 or not is_on.any():
            return matched

        on = df[is_on]
        f_on = (on['f_mid'].to_numpy(dtype='float64') - f_ref_mhz) * 1e6
        t_on = on['_t_mid_s'].to_numpy(dtype='float64')
        d_on = on['drift_rate'].to_numpy(dtype='float64')
        on_matched = np.zeros(len(on), dtype=bool)
        f_comb = (combs.rows['f_mid'].to_numpy(dtype='float64') - f_ref_mhz) * 1e6
        t_comb = combs.rows['_t_mid_s'].to_numpy(dtype='float64')
        d_comb = combs.rows['drift_rate'].to_numpy(dtype='float64')
        for f, t, d, spacing, k_min, k_max in zip(f_comb, t_comb, d_comb, combs.spacing_hz,
                                                  combs.k_min, combs.k_max):
            # Offset from the kept tooth at the time midpoint gives the nearest tooth number
            df_mid = (f_on - f) - 0.5 * (d + d_on) * (t_on - t)
            k = np.clip(np.round(df_mid / spacing), k_min, k_max)
            d2 = _kinematic_distance_sq(f + k * spacing, t, d, f_on, t_on, d_on,
                                        freq_tol_hz, drift_tol, accel_tol)
            on_matched |= d2 <= max_distance ** 2
        matched[is_on] = on_matched
        return matched

    @staticmethod
    def _track_medians(track_id_act: np.ndarray, vals_act: np.ndarray) -> np.ndarray:
        """Per-track median of finite values, sorted by ascending track_id."""
        return pd.Series(vals_act, dtype='float64').groupby(track_id_act, sort=True).median().to_numpy(dtype='float64')

    def _property_matrix(self, df: pd.DataFrame, tracks: pd.DataFrame, hit_track_id: np.ndarray,
                         active_idx: np.ndarray, sk_col_name: str | None, extra_names: list[str],
                         extra_scales: list[float], drift_tol: float) -> np.ndarray | None:
        """Scaled (track, property) matrix for property clustering; None if there are too few properties.

        Args:
            df (pd.DataFrame): all hits.
            tracks (pd.DataFrame): track summaries from summarize_tracks.
            hit_track_id (np.ndarray): track ID of each hit in active_idx.
            active_idx (np.ndarray): row positions in df of the hits that make up tracks.
            sk_col_name (str or None): spectral kurtosis column in use.
            extra_names (list of str): extra feature columns, in the order of tracks' extra_0, ...
            extra_scales (list of float): scale of each extra feature.
            drift_tol (float): drift-rate scale (Hz/s).

        Returns:
            np.ndarray or None: one row per track, one column per property.
        """
        from .cadence_cluster import _extract_extra_features, _transform_sk
        prop_cols = []
        if self.property_features is not None:
            if isinstance(self.property_features, dict):
                _, p_arrays, p_scales = _extract_extra_features(df, self.property_features)
                for arr, sc in zip(p_arrays, p_scales):
                    p_tr = self._track_medians(hit_track_id, arr[active_idx])
                    prop_cols.append(p_tr / sc)
            else:
                extra_map = {name: (idx_e, extra_scales[idx_e]) for idx_e, name in enumerate(extra_names)}
                for col in self.property_features:
                    if col == 'drift_rate':
                        prop_cols.append(tracks['drift_rate'].to_numpy(dtype='float64') / max(drift_tol, 1e-12))
                    elif col == sk_col_name:
                        sc = float(self.ddsk_tol) if self.ddsk_tol else 0.75
                        prop_cols.append(tracks['sk_val'].to_numpy(dtype='float64') / sc)
                    elif col in ('ddsk', 'hit_sk') and col in df.columns:
                        arr = _transform_sk(df[col])
                        p_tr = self._track_medians(hit_track_id, arr[active_idx])
                        sc = float(self.ddsk_tol) if self.ddsk_tol else 0.75
                        prop_cols.append(p_tr / sc)
                    elif col in extra_map:
                        idx_e, sc = extra_map[col]
                        prop_cols.append(tracks[f'extra_{idx_e}'].to_numpy(dtype='float64') / sc)
                    elif col in df.columns:
                        raw = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype='float64')
                        p_tr = self._track_medians(hit_track_id, raw[active_idx])
                        fin = np.isfinite(p_tr)
                        if fin.any():
                            med = float(np.median(p_tr[fin]))
                            mad = float(np.median(np.abs(p_tr[fin] - med))) * 1.4826
                            sc = mad if mad > 0 else (float(np.std(p_tr[fin])) or 1.0)
                            prop_cols.append(p_tr / sc)
            min_cols = 1
        else:
            prop_cols.append(tracks['drift_rate'].to_numpy(dtype='float64') / max(drift_tol, 1e-12))
            if sk_col_name is not None and self.ddsk_tol is not None:
                prop_cols.append(tracks['sk_val'].to_numpy(dtype='float64') / float(self.ddsk_tol))
            for idx_e, sc in enumerate(extra_scales):
                prop_cols.append(tracks[f'extra_{idx_e}'].to_numpy(dtype='float64') / sc)
            min_cols = 2   # the drift rate alone does not tell signals apart
        return np.column_stack(prop_cols) if len(prop_cols) >= min_cols else None

    def _label_hits_single_beam(self, scans: list[Scan]) -> pd.DataFrame:
        """ Label hits for a single beam (or beamless cadence). """
        from .cadence_cluster import (
            find_frequency_combs,
            cluster_tracks_hdbscan,
            summarize_tracks,
            cluster_track_properties_hdbscan,
            prefilter_candidates,
            fast_group_off_tracks,
            _resolve_sk_column,
            _transform_sk,
            _extract_extra_features,
        )

        if not scans:
            self.last_prefilter_stats_ = self._empty_stats()
            return self._empty_labeled_table()

        t0_mjd = min(s.tstart for s in scans)
        foff_hz = abs(float(scans[0].foff)) * 1e6
        durations = [s.duration for s in scans if s.duration > 0]
        median_dur = float(np.median(durations)) if durations else 1.0

        freq_tol_hz = (10.0 * foff_hz) if self.freq_tol_hz is None else float(self.freq_tol_hz)
        drift_tol = (
            max(2.0 * foff_hz / max(median_dur, 1e-6), 1e-3)
            if self.drift_tol is None else float(self.drift_tol)
        )
        accel_tol = float(self.accel_tol)
        comb_tol_hz = max(2.0 * foff_hz, 5.0) if self.comb_tol_hz is None else float(self.comb_tol_hz)
        comb_drift_tol = drift_tol if self.comb_drift_tol is None else float(self.comb_drift_tol)
        comb_ddsk_tol = self.ddsk_tol if self.comb_ddsk_tol is None else self.comb_ddsk_tol

        parts = []
        for idx, s in enumerate(scans):
            h = s.hits if s.hits is not None else pd.DataFrame(columns=['f_start', 'drift_rate', 'snr'])
            h = h.copy()
            snr_min = self.snr_on if s.is_on else self.snr_off
            if snr_min is not None and len(h):
                h = h[h['snr'] >= snr_min].copy()
            if len(h) == 0:
                continue
            h['scan_idx'] = idx
            h['filename'] = s.filename
            h['is_on'] = bool(s.is_on)
            h['t_mid'] = s.tstart + 0.5 * s.duration / 86400.0
            h['_t_mid_s'] = (s.tstart - t0_mjd) * 86400.0 + 0.5 * s.duration
            h['f_mid'] = h['f_start'].to_numpy(dtype='float64') + 0.5 * h['drift_rate'].to_numpy(dtype='float64') * s.duration / 1e6
            parts.append(h)

        if not parts:
            self.last_prefilter_stats_ = self._empty_stats()
            return self._empty_labeled_table()

        df = pd.concat(parts, ignore_index=True)
        n_hits = len(df)

        f_mid_all = df['f_mid'].to_numpy(dtype='float64')
        f_ref_mhz = float(np.median(f_mid_all))
        f_mid_hz = (f_mid_all - f_ref_mhz) * 1e6
        t_mid_s = df['_t_mid_s'].to_numpy(dtype='float64')
        drift_arr = df['drift_rate'].to_numpy(dtype='float64')
        is_on_arr = df['is_on'].to_numpy(dtype=bool)
        scan_idx_arr = df['scan_idx'].to_numpy(dtype='int64')

        sk_col_name = _resolve_sk_column(df, self.sk_col)
        sk_transformed = _transform_sk(df[sk_col_name]) if sk_col_name is not None else None
        extra_names, extra_arrays, extra_scales = _extract_extra_features(df, self.extra_features)

        track_feat_arrays, track_feat_scales = [], []
        if sk_transformed is not None and self.ddsk_tol is not None:
            track_feat_arrays.append(sk_transformed)
            track_feat_scales.append(float(self.ddsk_tol))
        track_feat_arrays.extend(extra_arrays)
        track_feat_scales.extend(extra_scales)

        n_on_scans_total = sum(1 for s in scans if s.is_on)
        req_on = n_on_scans_total if self.min_on_scans is None else int(self.min_on_scans)
        if self.remove_zero_drift:
            hit_zero_drift = np.abs(drift_arr) <= float(self.zero_drift_tol)
        else:
            hit_zero_drift = np.zeros(n_hits, dtype=bool)

        if self.pre_off_distance is not None:
            pre_off_dist = float(self.pre_off_distance)
        elif int(self.min_samples) <= 2:
            pre_off_dist = float(self.cluster_selection_epsilon)
        else:
            pre_off_dist = 0.5 * float(self.cluster_selection_epsilon)

        comb_off_match = self._match_off_combs(df, f_ref_mhz, freq_tol_hz, drift_tol, accel_tol,
                                               max_distance=max(pre_off_dist, 0.0))

        # Pre-HDBSCAN candidate pruning + Stage 1: HDBSCAN track clustering across scans
        if self.prefilter:
            pf = prefilter_candidates(
                f_mid_hz, t_mid_s, drift_arr, scan_idx_arr, is_on_arr,
                freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                feature_arrays=track_feat_arrays, feature_scales=track_feat_scales,
                req_on=max(req_on, 1),
                remove_zero_drift=self.remove_zero_drift,
                zero_drift_tol=self.zero_drift_tol,
                max_distance=self.max_distance,
                pre_off_distance=pre_off_dist,
            )
            self.last_prefilter_stats_ = pf['stats']
            logger.info(
                f"HDBSCANEventSearch.prefilter: {pf['stats']['n_total']} -> "
                f"{pf['stats']['n_to_hdbscan']} hits to HDBSCAN "
                f"(zero_drift={pf['stats']['n_zero_drift']}, "
                f"incomplete_on={pf['stats']['n_incomplete_on']}, "
                f"pre_off={pf['stats']['n_pre_off_veto']})"
            )
            prefilter_pass = pf['hdbscan_mask']
            pre_off_match = pf['pre_off_match'] | comb_off_match

            cluster_id = np.full(n_hits, -1, dtype='int64')
            track_id = np.full(n_hits, -1, dtype='int64')
            hdb_idx = np.flatnonzero(prefilter_pass)

            if len(hdb_idx) > 0:
                c_sub, t_sub = cluster_tracks_hdbscan(
                    f_mid_hz[hdb_idx], t_mid_s[hdb_idx], drift_arr[hdb_idx],
                    freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                    feature_arrays=[a[hdb_idx] for a in track_feat_arrays],
                    feature_scales=track_feat_scales,
                    min_cluster_size=self.min_cluster_size, min_samples=self.min_samples,
                    cluster_selection_epsilon=self.cluster_selection_epsilon,
                    max_distance=self.max_distance,
                )
                cluster_id[hdb_idx] = c_sub
                track_id[hdb_idx] = t_sub
                next_tid = int(t_sub.max()) + 1

                hdb_tracks = summarize_tracks(
                    t_sub, c_sub, scan_idx_arr[hdb_idx], is_on_arr[hdb_idx],
                    f_mid_hz[hdb_idx], t_mid_s[hdb_idx], drift_arr[hdb_idx],
                )
                surv_mask = (~hdb_tracks['has_off']) & (hdb_tracks['n_on_scans'] >= max(req_on, 1))
                if req_on >= 2:
                    surv_mask &= (hdb_tracks['cluster_id'] >= 0)
                surv_tids = hdb_tracks.loc[surv_mask, 'track_id'].to_numpy(dtype='int64')
            else:
                hdb_tracks = None
                next_tid = 0
                surv_tids = np.empty(0, dtype='int64')

            # Fast exit if no ON track survived Stage 1 (skip Stage 2 combs & Stage 3 property HDBSCAN)
            if len(surv_tids) == 0 or req_on < 1:
                untouched = track_id < 0
                if untouched.any():
                    track_id[untouched] = np.arange(next_tid, next_tid + int(untouched.sum()), dtype='int64')
                    total_tracks = next_tid + int(untouched.sum())
                else:
                    total_tracks = next_tid
                tr_has_off = np.zeros(total_tracks, dtype=bool)
                if hdb_tracks is not None and len(hdb_tracks) > 0:
                    tr_has_off[hdb_tracks['track_id'].to_numpy(dtype='int64')] = hdb_tracks['has_off'].to_numpy(dtype=bool)

                tr_has_off[track_id[comb_off_match]] = True
                is_rfi, rfi_reason = self._rfi_labels(n_hits, (
                    (~is_on_arr, 'off_scan'),
                    (hit_zero_drift, 'zero_drift'),
                    (pre_off_match | tr_has_off[track_id], 'off_match'),
                ))
                return self._finalize_labeled_df(
                    df, prefilter_pass=prefilter_pass, cluster_id=cluster_id, track_id=track_id,
                    comb_id=np.full(n_hits, -1, dtype='int64'),
                    comb_spacing=np.full(n_hits, np.nan, dtype='float64'),
                    comb_size=np.zeros(n_hits, dtype='int64'),
                    prop_id=np.full(n_hits, -1, dtype='int64'),
                    is_rfi=is_rfi, rfi_reason=rfi_reason,
                    is_event=np.zeros(n_hits, dtype=bool),
                    event_id=np.full(n_hits, -1, dtype='int64'),
                )

            # Group drift-relevant OFF hits outside prefilter_pass only if Stage 2 or Stage 3 will use them
            if self.detect_combs or self.enable_property_clustering:
                surv_drifts = hdb_tracks.loc[surv_mask, 'drift_rate'].to_numpy(dtype='float64')
                no_drift_prop = (
                    self.enable_property_clustering
                    and self.property_features is not None
                    and 'drift_rate' not in self.property_features
                )
                cadence_span_s = float(np.max(t_mid_s) - np.min(t_mid_s))
                if no_drift_prop:
                    drift_margin = None
                else:
                    prop_reach = (2.5 * float(self.property_max_distance) if self.property_max_distance is not None else 5.0) * drift_tol
                    drift_margin = max(comb_drift_tol + accel_tol * cadence_span_s, prop_reach)

                rem_off_idx = np.flatnonzero((~is_on_arr) & (~prefilter_pass))
                kept_off_idx, off_tids = fast_group_off_tracks(
                    rem_off_idx, f_mid_hz, t_mid_s, drift_arr,
                    freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                    feature_arrays=track_feat_arrays, feature_scales=track_feat_scales,
                    max_distance=self.max_distance, start_track_id=next_tid,
                    anchor_drifts=None if drift_margin is None else surv_drifts,
                    drift_margin=drift_margin,
                )
                if len(kept_off_idx) > 0:
                    track_id[kept_off_idx] = off_tids
                    next_tid = int(off_tids.max()) + 1
                active_idx = np.concatenate([hdb_idx, kept_off_idx]) if len(kept_off_idx) > 0 else hdb_idx
            else:
                active_idx = hdb_idx

            untouched = track_id < 0
            if untouched.any():
                track_id[untouched] = np.arange(next_tid, next_tid + int(untouched.sum()), dtype='int64')
                total_tracks = next_tid + int(untouched.sum())
            else:
                total_tracks = next_tid
        else:
            prefilter_pass = np.ones(n_hits, dtype=bool)
            pre_off_match = comb_off_match
            self.last_prefilter_stats_ = self._empty_stats(n_hits, int(is_on_arr.sum()), n_hits)
            cluster_id, track_id = cluster_tracks_hdbscan(
                f_mid_hz, t_mid_s, drift_arr,
                freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                feature_arrays=track_feat_arrays, feature_scales=track_feat_scales,
                min_cluster_size=self.min_cluster_size, min_samples=self.min_samples,
                cluster_selection_epsilon=self.cluster_selection_epsilon,
                max_distance=self.max_distance,
            )
            active_idx = np.arange(n_hits, dtype='int64')
            total_tracks = int(track_id.max()) + 1
            surv_tids = None

        tracks = summarize_tracks(
            track_id[active_idx], cluster_id[active_idx], scan_idx_arr[active_idx],
            is_on_arr[active_idx], f_mid_hz[active_idx], t_mid_s[active_idx],
            drift_arr[active_idx],
            sk_transformed=sk_transformed[active_idx] if sk_transformed is not None else None,
            extra_arrays=[a[active_idx] for a in extra_arrays],
        )
        n_tracks = len(tracks)
        active_tids = tracks['track_id'].to_numpy(dtype='int64')

        # Stage 2: Frequency comb detection on active track summaries
        if self.detect_combs:
            comb_res = find_frequency_combs(
                tracks['f_mid_hz'].to_numpy(dtype='float64'),
                tracks['t_mid_s'].to_numpy(dtype='float64'),
                tracks['drift_rate'].to_numpy(dtype='float64'),
                tracks['has_off'].to_numpy(dtype=bool),
                sk_val=tracks['sk_val'].to_numpy(dtype='float64') if sk_col_name is not None else None,
                min_spacing_hz=self.comb_min_spacing_hz,
                max_spacing_hz=self.comb_max_spacing_hz,
                tol_hz=comb_tol_hz,
                drift_tol=comb_drift_tol,
                accel_tol=accel_tol,
                ddsk_tol=comb_ddsk_tol,
                min_size=self.comb_min_size,
                max_gap=self.comb_max_gap,
                max_chance=self.comb_max_chance,
                known_spacings_hz=self.comb_spacings_hz,
            )
            act_comb_id = comb_res['comb_id']
            act_comb_spacing = comb_res['comb_spacing_hz']
            act_comb_size = comb_res['comb_size']
            act_comb_has_off = comb_res['comb_has_off']
        else:
            act_comb_id = np.full(n_tracks, -1, dtype='int64')
            act_comb_spacing = np.full(n_tracks, np.nan, dtype='float64')
            act_comb_size = np.zeros(n_tracks, dtype='int64')
            act_comb_has_off = np.zeros(n_tracks, dtype=bool)

        # Stage 3: Non-local signal property clustering on active tracks
        act_prop_id = np.full(n_tracks, -1, dtype='int64')
        act_prop_rfi = np.zeros(n_tracks, dtype=bool)
        if self.enable_property_clustering and n_tracks > 0:
            prop_matrix = self._property_matrix(df, tracks, track_id[active_idx], active_idx, sk_col_name,
                                                extra_names, extra_scales, drift_tol)
            if prop_matrix is not None:
                anchor_mask = None if surv_tids is None else np.isin(active_tids, surv_tids)
                act_prop_id = cluster_track_properties_hdbscan(
                    prop_matrix,
                    min_cluster_size=self.property_min_cluster_size,
                    epsilon=self.property_epsilon,
                    max_distance=self.property_max_distance,
                    anchor_mask=anchor_mask,
                )
                act_has_off = tracks['has_off'].to_numpy(dtype=bool)
                for pcid in np.unique(act_prop_id):
                    if pcid < 0:
                        continue
                    mask_p = act_prop_id == pcid
                    if int(act_has_off[mask_p].sum()) >= int(self.property_min_off_tracks):
                        act_prop_rfi[mask_p] = True

        # Scatter active-track properties into full track arrays of length total_tracks
        tr_has_off = np.zeros(total_tracks, dtype=bool)
        tr_comb_id = np.full(total_tracks, -1, dtype='int64')
        tr_comb_spacing = np.full(total_tracks, np.nan, dtype='float64')
        tr_comb_size = np.zeros(total_tracks, dtype='int64')
        tr_comb_has_off = np.zeros(total_tracks, dtype=bool)
        tr_prop_id = np.full(total_tracks, -1, dtype='int64')
        prop_rfi_track = np.zeros(total_tracks, dtype=bool)
        tr_cluster_id = np.full(total_tracks, -1, dtype='int64')
        tr_f_mid_hz = np.zeros(total_tracks, dtype='float64')

        tr_has_off[active_tids] = tracks['has_off'].to_numpy(dtype=bool)
        tr_has_off[track_id[comb_off_match]] = True
        tr_comb_id[active_tids] = act_comb_id
        tr_comb_spacing[active_tids] = act_comb_spacing
        tr_comb_size[active_tids] = act_comb_size
        tr_comb_has_off[active_tids] = act_comb_has_off
        tr_prop_id[active_tids] = act_prop_id
        prop_rfi_track[active_tids] = act_prop_rfi
        tr_cluster_id[active_tids] = tracks['cluster_id'].to_numpy(dtype='int64')
        tr_f_mid_hz[active_tids] = tracks['f_mid_hz'].to_numpy(dtype='float64')

        # Track-level RFI masks
        tr_comb_rfi = tr_comb_has_off.copy()
        if self.max_on_only_comb_size is not None:
            tr_comb_rfi |= (tr_comb_id >= 0) & (tr_comb_size >= int(self.max_on_only_comb_size))

        tr_too_many_on = np.zeros(total_tracks, dtype=bool)
        if self.max_hits_per_on_scan is not None and is_on_arr.any():
            on_counts = pd.DataFrame({
                'track_id': track_id[is_on_arr],
                'scan_idx': scan_idx_arr[is_on_arr],
            }).groupby(['track_id', 'scan_idx']).size()
            bad_tids = on_counts[on_counts > int(self.max_hits_per_on_scan)].index.get_level_values(0).unique()
            tr_too_many_on[bad_tids.to_numpy(dtype='int64')] = True

        # Map track attributes to hit rows
        hit_comb_id = tr_comb_id[track_id]
        hit_comb_spacing = tr_comb_spacing[track_id]
        hit_comb_size = tr_comb_size[track_id]
        hit_prop_id = tr_prop_id[track_id]
        hit_off_match = tr_has_off[track_id] | pre_off_match
        hit_comb_rfi = tr_comb_rfi[track_id]
        hit_prop_rfi = prop_rfi_track[track_id]
        hit_too_many_on = tr_too_many_on[track_id]

        is_rfi, rfi_reason = self._rfi_labels(n_hits, (
            (~is_on_arr, 'off_scan'),
            (hit_zero_drift, 'zero_drift'),
            (hit_off_match, 'off_match'),
            (hit_comb_rfi, 'comb_rfi'),
            (hit_prop_rfi, 'property_rfi'),
            (hit_too_many_on, 'too_many_on_hits'),
        ))

        # Event selection among non-RFI ON hits
        is_event = np.zeros(n_hits, dtype=bool)
        event_id = np.full(n_hits, -1, dtype='int64')

        if req_on >= 1 and (~is_rfi).any():
            clean_on = (~is_rfi) & is_on_arr
            clean_df = pd.DataFrame({
                'track_id': track_id[clean_on],
                'scan_idx': scan_idx_arr[clean_on],
            })
            on_scan_counts = clean_df.groupby('track_id')['scan_idx'].nunique()
            qual_tids = on_scan_counts[on_scan_counts >= req_on].index.to_numpy(dtype='int64')
            if req_on >= 2:
                qual_tids = qual_tids[tr_cluster_id[qual_tids] >= 0]

            if len(qual_tids) > 0:
                f_order = np.argsort(tr_f_mid_hz[qual_tids], kind='mergesort')
                qual_tids = qual_tids[f_order]
                tid_to_eid = np.full(total_tracks, -1, dtype='int64')
                tid_to_eid[qual_tids] = np.arange(len(qual_tids), dtype='int64')
                hit_eid = tid_to_eid[track_id]
                ev_mask = clean_on & (hit_eid >= 0)
                is_event[ev_mask] = True
                event_id[ev_mask] = hit_eid[ev_mask]

        return self._finalize_labeled_df(
            df, prefilter_pass=prefilter_pass, cluster_id=cluster_id, track_id=track_id,
            comb_id=hit_comb_id, comb_spacing=hit_comb_spacing, comb_size=hit_comb_size,
            prop_id=hit_prop_id, is_rfi=is_rfi, rfi_reason=rfi_reason,
            is_event=is_event, event_id=event_id,
        )

    def find_events(self, scans: list[Scan]) -> pd.DataFrame:
        """ Find events: the highest-S/N event hit per (event, ON scan) from label_hits()

        Args:
            scans (list of Scan): scans in time order.

        Returns:
            pd.DataFrame: one row per (event, ON scan): event_id, scan_idx, filename,
            the hit's columns, then the diagnostic columns t_mid, f_mid, cluster_id,
            comb_id, comb_spacing_hz, comb_size, property_cluster_id. Empty (with
            event_id, scan_idx, filename, f_start, drift_rate, snr) if no events.
        """
        labeled = self.label_hits(scans)
        ev_hits = labeled[labeled['is_event']].copy()
        if len(ev_hits) == 0:
            logger.info("HDBSCANEventSearch: 0 events")
            return self.empty_events(extra_columns=('f_start', 'drift_rate', 'snr'))

        ev_hits = (
            ev_hits.sort_values('snr', ascending=False, kind='mergesort')
            .drop_duplicates(subset=['event_id', 'scan_idx'], keep='first')
            .sort_values(['event_id', 'scan_idx'], kind='mergesort')
            .reset_index(drop=True)
        )
        diag_cols = [
            't_mid', 'f_mid', 'cluster_id', 'comb_id',
            'comb_spacing_hz', 'comb_size', 'property_cluster_id',
        ]
        head_cols = ['event_id', 'scan_idx', 'filename']
        exclude = set(head_cols) | set(diag_cols) | {
            'is_on', 'prefilter_pass', 'track_id', 'is_rfi', 'rfi_reason', 'is_event',
        }
        mid_cols = [c for c in ev_hits.columns if c not in exclude]
        ev_hits = ev_hits[head_cols + mid_cols + diag_cols]
        logger.info(f"HDBSCANEventSearch: {ev_hits['event_id'].nunique()} events from {len(labeled)} hits")
        return ev_hits


def find_events(scans: list[Scan], method: str | EventSearch = 'seticore', **kwargs) -> pd.DataFrame:
    """ Run an event search method on a list of Scans

    Args:
        scans (list of Scan): scans in time order (checked with check_cadence).
        method (str or EventSearch): registered method name ('seticore', 'hdbscan', ...)
            or an EventSearch instance.
        **kwargs: constructor arguments for the method (see get_event_search).

    Returns:
        pd.DataFrame: events table (see EventSearch.find_events).

    Raises:
        ValueError: If the scans are inconsistent (check_cadence) or the method is unknown.
    """
    check_cadence(scans)
    return get_event_search(method, **kwargs).find_events(scans)


class CadenceResult:
    """Result container returned by ``find_et_cadence()``.

    Supports tuple unpacking ``events, scans = find_et_cadence(...)`` for full
    backward compatibility, while also providing convenient inspection, re-analysis,
    plotting, and database export methods.
    """

    def __init__(self, events: pd.DataFrame, scans: list[Scan],
                 pattern: str | Sequence[bool] = 'ABACAD',
                 method: str | EventSearch = 'seticore', config: dict | None = None) -> None:
        """Hold a cadence search result.

        Args:
            events (pd.DataFrame): events table from find_events.
            scans (list of Scan): scans in time order.
            pattern (str or sequence of bool): cadence pattern used.
            method (str or EventSearch): event search method used.
            config (dict): pipeline config the scans were searched with (stored with
                the hit tables by to_db, and passed to HitBrowser by browse_scan).
        """
        self.events = events
        self.scans = scans
        self.pattern = pattern
        self.method = method
        self.config = config

    def __iter__(self):
        """Yield events then scans, so ``events, scans = result`` works."""
        yield self.events
        yield self.scans

    def __len__(self) -> int:
        """Number of distinct events (rows if there is no event_id column)."""
        if self.events is None or len(self.events) == 0:
            return 0
        if 'event_id' in self.events.columns:
            return int(self.events['event_id'].nunique())
        return len(self.events)

    def __repr__(self) -> str:
        return f"<CadenceResult: {len(self.scans)} scans, {len(self)} event(s) ({self.method})>"

    def _repr_html_(self) -> str:
        import html
        header = (
            f"<div><strong>CadenceResult</strong>: {len(self.scans)} scans | "
            f"<strong>{len(self)}</strong> event(s) (<code>{html.escape(str(self.method))}</code>)</div>"
        )
        return header + self.summary()._repr_html_()

    def summary(self) -> pd.DataFrame:
        """Return a per-scan summary DataFrame (role, source, elapsed time, hit count, max S/N)."""
        if not self.scans:
            return pd.DataFrame(columns=['scan_idx', 'role', 'source', 't_rel_s', 'n_hits', 'max_snr', 'filename'])
        t0 = self.scans[0].tstart
        rows = []
        for idx, s in enumerate(self.scans):
            n_hits = len(s.hits) if s.hits is not None else 0
            max_snr = float(s.hits['snr'].max()) if (n_hits > 0 and 'snr' in s.hits.columns) else np.nan
            rows.append({
                'scan_idx': idx,
                'role': 'ON' if s.is_on else 'OFF',
                'source': s.source,
                't_rel_s': round((s.tstart - t0) * 86400.0, 1),
                'n_hits': n_hits,
                'max_snr': max_snr,
                'filename': os.path.basename(s.filename) if s.filename else '',
            })
        return pd.DataFrame(rows)

    def find_events(self, method: str | EventSearch = 'seticore', **kwargs) -> pd.DataFrame:
        """Re-run event search on the already-extracted scans (CPU-only).

        Replaces ``self.events`` and ``self.method``.

        Args:
            method (str or EventSearch): event search method (see find_events).
            **kwargs: constructor arguments for the method.

        Returns:
            pd.DataFrame: the new events table.
        """
        self.events = find_events(self.scans, method=method, **kwargs)
        self.method = method
        return self.events

    def label_hits(self, **kwargs) -> pd.DataFrame:
        """Run ``HDBSCANEventSearch(**kwargs).label_hits(self.scans)`` (CPU-only).

        Args:
            **kwargs: HDBSCANEventSearch constructor arguments.

        Returns:
            pd.DataFrame: per-hit labels (see HDBSCANEventSearch.label_hits).
        """
        check_cadence(self.scans)
        return HDBSCANEventSearch(**kwargs).label_hits(self.scans)

    def view_event(self, event_id: int = 0, **kwargs) -> tuple[Figure, np.ndarray]:
        """Plot stacked ON/OFF waterfalls for ``event_id`` via ``plot_event``.

        Args:
            event_id (int): event to plot.
            **kwargs: passed to hyperseti.plotting.plot_event (e.g. padding, data_dir).

        Returns:
            (Figure, np.ndarray): figure and array of axes, one per scan.
        """
        from .plotting import plot_event
        return plot_event(self.events, self.scans, event_id=event_id, **kwargs)

    def plot_hits(self, **kwargs) -> tuple[Figure, Axes]:
        """Scatter plot of all hits across all scans colored by ON/OFF role.

        Args:
            **kwargs: ``ax`` (axes to draw on), ``figsize`` (for a new figure; default
                (9, 4)); the rest are passed to hyperseti.plotting.plot_hits.

        Returns:
            (Figure, Axes): the figure and axes.
        """
        import matplotlib.pyplot as plt
        from .plotting import plot_hits
        ax = kwargs.pop('ax', None)
        figsize = kwargs.pop('figsize', (9, 4))
        parts = []
        for idx, s in enumerate(self.scans):
            if s.hits is not None and len(s.hits):
                h = s.hits.copy()
                h['scan_idx'] = idx
                h['role'] = 'ON' if s.is_on else 'OFF'
                parts.append(h)
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=figsize)
        if not parts:
            ax.text(0.5, 0.5, "No hits in cadence", transform=ax.transAxes, ha='center', va='center')
            return fig, ax
        all_hits = pd.concat(parts, ignore_index=True)
        on_df = all_hits[all_hits['role'] == 'ON']
        off_df = all_hits[all_hits['role'] == 'OFF']
        color_by = kwargs.pop('color_by', None)
        off_kw = {'color': 'tab:gray', 'alpha': 0.6, **kwargs, 'color_by': color_by, 'label': 'OFF'}
        on_kw = {'color': 'tab:red', 'alpha': 0.85, **kwargs, 'color_by': color_by, 'label': 'ON'}
        if color_by is not None:
            off_kw.pop('color', None)
            on_kw.pop('color', None)
        if len(off_df):
            plot_hits(off_df, ax=ax, **off_kw)
        if len(on_df):
            plot_hits(on_df, ax=ax, **on_kw)
        ax.legend(loc='best')
        ax.set_title(f"Cadence hits ({len(on_df)} ON, {len(off_df)} OFF)")
        return fig, ax

    def browse_scan(self, scan_idx: int, data_dir: str | os.PathLike | None = None) -> HitBrowser:
        """Open a ``HitBrowser`` for scan ``scan_idx``.

        Args:
            scan_idx (int): index of the scan in ``self.scans``.
            data_dir (str or PathLike): directory to look for the scan's file in if it
                has moved (by basename). None: use the stored filename.

        Returns:
            HitBrowser: browser over the scan's data and a copy of its hit table.
        """
        from .hit_browser import HitBrowser
        from .io.load_data import load_data
        scan = self.scans[int(scan_idx)]
        ds = load_data(scan.resolve_path(data_dir))
        hits_df = scan.hits.copy() if scan.hits is not None else pd.DataFrame()
        return HitBrowser(ds, hits_df, config=self.config)

    def to_db(self, filename: str | os.PathLike, mode: str = 'a', overwrite: bool = False) -> None:
        """Persist all scans' hit tables into a ``HitDatabase``.

        Each scan is stored as one observation named by its file basename (or
        ``scan_NN`` if it has no filename), with ``self.config``.

        Args:
            filename (str or PathLike): hit database path (.hitdb).
            mode (str): HitDatabase open mode, e.g. 'a' (append) or 'w' (overwrite file).
            overwrite (bool): replace observations already in the database.

        Raises:
            ValueError: If two scans have the same file basename.
        """
        from .io.hit_db import HitDatabase
        from .survey import _check_unique_names, _obs_id
        _check_unique_names([s.filename for s in self.scans if s.filename], _obs_id, 'observation')
        with HitDatabase(filename, mode=mode) as db:
            for idx, s in enumerate(self.scans):
                obs_id = os.path.basename(s.filename) if s.filename else f"scan_{idx:02d}"
                hits_df = s.hits if s.hits is not None else pd.DataFrame()
                db.add_obs(
                    obs_id, hits_df,
                    input_filename=s.filename or None,
                    config=self.config,
                    overwrite=overwrite,
                )


def find_et_cadence(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                    pattern: str | Sequence[bool] = 'ABACAD', off_threshold: float | None = None,
                    method: str | EventSearch = 'seticore', method_kwargs: dict | None = None,
                    db_out: str | None = None, overwrite_obs: bool = True,
                    **find_et_kwargs) -> CadenceResult:
    """Run ``find_et`` on every scan of a cadence, then search for events.

    Args:
        filenames (list of str or PathLike): Data files in time order.
        pipeline_config (dict, str, or None): Config dict, preset name, YAML path, or ``None``
            (defaults to ``default_config('cadence')``).
        pattern (str or list): Cadence pattern, e.g. ``'ABACAD'`` (ON = first letter), or bools.
        off_threshold (float): Hitsearch threshold for OFF scans. A lower threshold than
            the ON scans' makes the OFF veto stricter (seticore2 uses 5). Default: same as ON.
        method (str or EventSearch): Event search method (``'seticore'`` or ``'hdbscan'``).
        method_kwargs (dict): Arguments for the event search method.
        db_out (str, optional): Optional ``.hitdb`` path to persist all scans' hit tables. Other
            observations already in the database are kept.
        overwrite_obs (bool): Replace a scan already in ``db_out``.
        **find_et_kwargs: Passed to ``find_et`` (``gulp_size``, ``gpu_id``, ``verbose``, ...). Config
            overrides (``threshold``, ``max_dd``, ``set_values``, ...) apply to every scan, except
            that ``off_threshold`` sets the threshold of OFF scans.

    Returns:
        CadenceResult: Supports both ``events, scans = find_et_cadence(...)`` unpacking
        and rich methods (``.summary()``, ``.view_event()``, ``.find_events()``, ``.to_db()``).

    Raises:
        FileExistsError: If ``overwrite_obs`` is False and ``db_out`` already holds a scan.
        TypeError: If ``method_kwargs`` has an argument the event search method does not take.
        ValueError: If ``filename_out`` is given with more than one file, the pattern does not
            match the number of files (parse_cadence), ``method`` is unknown, the config is
            invalid, or two scans have the same basename (with ``db_out``).
    """
    from .config import on_off_configs
    from .pipeline import find_et
    from .survey import _check_existing_obs, _check_unique_names, _obs_id

    if find_et_kwargs.get('filename_out') is not None and len(filenames) > 1:
        raise ValueError(
            "find_et_cadence: passing a single filename_out would overwrite the same file on every scan; "
            "omit filename_out, pass db_out=, or write per-scan outputs from the returned scans."
        )

    # Find mistakes in the arguments now, not after searching every scan
    on_flags = parse_cadence(pattern, len(filenames))
    event_search = get_event_search(method, **(method_kwargs or {}))
    on_config, off_config, find_et_kwargs = on_off_configs(pipeline_config, off_threshold, find_et_kwargs)
    if db_out is not None:
        _check_unique_names(filenames, _obs_id, 'observation')
        _check_existing_obs(db_out, filenames, overwrite_obs)

    resolved_config = None
    scans = []
    for fn, is_on in zip(filenames, on_flags):
        logger.info(f"find_et_cadence: {'ON ' if is_on else 'OFF'} {fn}")
        hb = find_et(fn, on_config if is_on else off_config, **find_et_kwargs)
        try:
            if resolved_config is None and is_on:
                resolved_config = hb.config
            scans.append(Scan.from_data_array(hb.hit_table, hb.data_array, is_on))
        finally:
            close = getattr(hb, 'close', None)
            if callable(close):
                close()

    events = find_events(scans, method=event_search)
    result = CadenceResult(events=events, scans=scans, pattern=pattern, method=method,
                           config=resolved_config if resolved_config is not None else on_config)
    if db_out is not None:
        result.to_db(db_out, mode='a', overwrite=overwrite_obs)
    return result
