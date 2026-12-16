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
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .log import get_logger
logger = get_logger('hyperseti.cadence')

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
        return self.n_time * self.tsamp

    @classmethod
    def from_data_array(cls, hits: pd.DataFrame, data_array, is_on: bool) -> 'Scan':
        ds = data_array
        return cls(hits=hits, tstart=ds.time.time_start.mjd, tsamp=ds.time.step.to('s').value,
                   n_time=ds.shape[0], fch1=ds.frequency.start.to('MHz').value,
                   foff=ds.frequency.step.to('MHz').value, n_chan=ds.shape[2], is_on=is_on,
                   source=str(ds.attrs.get('source', '')),
                   filename=ds._filename or ds.attrs.get('name', ''))


class EventSearch(object):
    """ Base class for cadence event search methods """
    name = None

    def find_events(self, scans: list) -> pd.DataFrame:
        """ Find events in a cadence

        Args:
            scans (list of Scan): scans in time order

        Returns:
            events (pd.DataFrame): one row per (event, ON scan), with columns
                event_id, scan_idx, filename, plus the matched hit's columns.
                Empty DataFrame if no events.
        """
        raise NotImplementedError


def register_event_search(cls):
    """ Class decorator: register an EventSearch subclass under cls.name """
    if not cls.name:
        raise ValueError("EventSearch subclasses need a name")
    EVENT_SEARCH_METHODS[cls.name] = cls
    return cls


def get_event_search(method='seticore', **kwargs) -> EventSearch:
    """ Return an EventSearch instance, by name or as-is """
    if isinstance(method, EventSearch):
        return method
    if method not in EVENT_SEARCH_METHODS:
        raise ValueError(f"Unknown event search method '{method}'. Registered: {sorted(EVENT_SEARCH_METHODS)}")
    return EVENT_SEARCH_METHODS[method](**kwargs)


def parse_cadence(pattern, n_scans: int) -> list:
    """ ON/OFF flags from a pattern string ('ABACAD': ON = first letter) or list of bools """
    if isinstance(pattern, str):
        if len(pattern) != n_scans:
            raise ValueError(f"Cadence pattern '{pattern}' has {len(pattern)} entries for {n_scans} scans")
        return [c == pattern[0] for c in pattern]
    flags = [bool(x) for x in pattern]
    if len(flags) != n_scans:
        raise ValueError(f"Cadence pattern has {len(flags)} entries for {n_scans} scans")
    return flags


def check_cadence(scans: list, rtol: float=1e-6):
    """ Check scans share a frequency setup and time resolution (as seticore requires) """
    s0 = scans[0]
    for s in scans[1:]:
        for key in ('foff', 'tsamp'):
            if not np.isclose(getattr(s, key), getattr(s0, key), rtol=rtol):
                raise ValueError(f"Scan {s.filename}: {key}={getattr(s, key)} differs from {getattr(s0, key)}")
        if s.n_time != s0.n_time:
            logger.warning(f"Scan {s.filename}: n_time={s.n_time} differs from {s0.n_time}")
    on_sources = {s.source for s in scans if s.is_on}
    if len(on_sources) > 1:
        logger.warning(f"ON scans have different source names: {on_sources}")
    for s in scans:
        if not s.is_on and s.source in on_sources:
            logger.warning(f"OFF scan {s.filename} has the ON source name '{s.source}'")


@register_event_search
class SeticoreEventSearch(EventSearch):
    """ seticore / seticore2 event search (find_events.cpp)

    For each hit in the first ON scan (zero-drift hits removed):
      1. In every ON scan, extrapolate the hit's drift path to that scan's start time;
         there must be exactly one hit starting within +/- wiggle_on channels.
      2. Take the channel range covered by those ON hits' drift paths.
      3. Every scan must have the right number of hits starting within that range
         +/- wiggle_off channels: one for ON scans, none for OFF scans.

    Differences from seticore2: hits are matched on a common frequency grid (so scans
    need not share fch1); the expected channel uses the drift rate rather than rounded
    drift steps; the range check in step 3 is [low - wiggle_off, high + wiggle_off]
    (seticore2 has high - wiggle_off, an apparent typo); and a range with two or more
    hits counts as two or more (seticore2 can miss a second hit beyond the range).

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
    """
    name = 'seticore'

    def __init__(self, wiggle_on: int=10, wiggle_off: int=50, snr_on: float=None,
                 snr_off: float=None, remove_zero_drift: bool=True, drift_tol: float=0.0):
        self.drift_tol = drift_tol
        self.wiggle_on = wiggle_on
        self.wiggle_off = wiggle_off
        self.snr_on = snr_on
        self.snr_off = snr_off
        self.remove_zero_drift = remove_zero_drift

    def _prepare(self, scans: list) -> list:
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
            f_end = h['f_start'] + h['drift_rate'] * s.duration / 1e6
            h['_i0'] = np.round((h['f_start'] - ref.fch1) / ref.foff).astype('int64')
            h['_i1'] = np.round((f_end - ref.fch1) / ref.foff).astype('int64')
            h = h.sort_values('_i0')
            prepared.append(h)
        return prepared

    @staticmethod
    def _count_in(h: pd.DataFrame, lo: int, hi: int):
        """ Hits in h (sorted by _i0) with start channel in [lo, hi] """
        i0 = h['_i0'].to_numpy()
        a, b = np.searchsorted(i0, lo, 'left'), np.searchsorted(i0, hi, 'right')
        return h.iloc[a:b]

    def find_events(self, scans: list) -> pd.DataFrame:
        if not scans[0].is_on:
            raise ValueError("SeticoreEventSearch: the first scan must be an ON scan")
        hits = self._prepare(scans)
        ref = scans[0]
        rows = []
        n_events = 0
        for _, h0 in hits[0].iterrows():
            matched = {}
            looks_ok = True
            lo, hi = np.iinfo('int64').max, np.iinfo('int64').min
            for i, s in enumerate(scans):
                if not s.is_on:
                    continue
                # Where the initial hit's drift path is at this scan's start time
                dt_s = (s.tstart - ref.tstart) * 86400.0
                f_exp = h0['f_start'] + h0['drift_rate'] * dt_s / 1e6
                i_exp = int(np.round((f_exp - ref.fch1) / ref.foff))
                wiggle = self.wiggle_on + int(np.ceil(abs(dt_s) * self.drift_tol / abs(ref.foff * 1e6)))
                m = self._count_in(hits[i], i_exp - wiggle, i_exp + wiggle)
                if len(m) != 1:
                    looks_ok = False
                    break
                matched[i] = m.iloc[0]
                lo = min(lo, m['_i0'].iloc[0], m['_i1'].iloc[0])
                hi = max(hi, m['_i0'].iloc[0], m['_i1'].iloc[0])
            if not looks_ok:
                continue

            # ON scans must have exactly one hit in the range, OFF scans none
            good = True
            for i, s in enumerate(scans):
                n = len(self._count_in(hits[i], lo - self.wiggle_off, hi + self.wiggle_off))
                if n != (1 if s.is_on else 0):
                    good = False
                    break
            if not good:
                continue

            for i, hit in matched.items():
                row = {'event_id': n_events, 'scan_idx': i, 'filename': scans[i].filename}
                row.update({k: v for k, v in hit.items() if not str(k).startswith('_')})
                rows.append(row)
            n_events += 1

        logger.info(f"SeticoreEventSearch: {n_events} events from {len(hits[0])} candidate ON hits")
        return pd.DataFrame(rows)


def find_events(scans: list, method='seticore', **kwargs) -> pd.DataFrame:
    """ Run an event search method on a list of Scans """
    check_cadence(scans)
    return get_event_search(method, **kwargs).find_events(scans)


def find_et_cadence(filenames: list, pipeline_config: dict, pattern='ABACAD',
                    off_threshold: float=None, method='seticore', method_kwargs: dict=None,
                    **find_et_kwargs) -> (pd.DataFrame, list):
    """ Run find_et on every scan of a cadence, then search for events

    Args:
        filenames (list): data files in time order
        pipeline_config (dict): find_et config, used for every scan
        pattern (str or list): cadence pattern, e.g. 'ABACAD' (ON = first letter), or bools
        off_threshold (float): hitsearch threshold for OFF scans. A lower threshold than
                               the ON scans' makes the OFF veto stricter (seticore2 uses 5).
                               Default: same as ON.
        method (str or EventSearch): event search method
        method_kwargs (dict): arguments for the event search method
        find_et_kwargs: passed to find_et (gulp_size, gpu_id, ...)

    Returns:
        events (pd.DataFrame), scans (list of Scan)
    """
    from copy import deepcopy
    from .pipeline import find_et

    on_flags = parse_cadence(pattern, len(filenames))
    scans = []
    for fn, is_on in zip(filenames, on_flags):
        cfg = deepcopy(pipeline_config)
        if not is_on and off_threshold is not None:
            cfg['hitsearch']['threshold'] = off_threshold
        logger.info(f"find_et_cadence: {'ON ' if is_on else 'OFF'} {fn}")
        hb = find_et(fn, cfg, **find_et_kwargs)
        scans.append(Scan.from_data_array(hb.hit_table, hb.data_array, is_on))

    events = find_events(scans, method=method, **(method_kwargs or {}))
    return events, scans
