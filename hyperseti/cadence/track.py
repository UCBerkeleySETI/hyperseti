"""The track event search: direct matching of hits between target and reference views."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..utils.drift import drift_denominator
from ..utils.log import get_logger
from ..utils.stats import resolve_sk_column
from .base import EventSearch, register_event_search
from .combs import _CollapsedCombs
from .scan import Scan

logger = get_logger('hyperseti.cadence')

# Most hit pairs to compare at once (limits memory in very crowded bands)
_MAX_PAIRS = 5_000_000

# Largest change of drift rate per second from the Earth's rotation, as a fraction of the
# observing frequency: omega^3 R / c = (7.292e-5 rad/s)^3 * 6.378e6 m / 2.998e8 m/s
_EARTH_JERK = 8.25e-15


@dataclass
class View:
    """ The hits of one look at the sky: one scan, in one beam (or image pixel)

    match_tracks() compares target views, which should all see the signal, with reference
    views, which should not. What makes a view a target or a reference is up to the caller:
    ON and OFF scans, or a beam and its neighbours at the same time.

    Hits are sorted by f_mid. Frequencies are in Hz from a reference shared by all views.
    """
    t_mid: float             # s, middle of the scan
    f_mid: np.ndarray        # Hz, frequency at t_mid
    drift: np.ndarray        # Hz/s
    log_sk: np.ndarray       # log(1 + spectral kurtosis), NaN if unknown
    snr: np.ndarray
    row: np.ndarray          # position of each hit in the hit table
    comb_f_mid: np.ndarray   # Hz, kept tooth of each comb that comb blanking collapsed to one hit
    comb_drift: np.ndarray   # Hz/s
    comb_snr: np.ndarray
    comb_spacing: np.ndarray  # Hz
    comb_k_min: np.ndarray   # tooth numbers relative to the kept tooth
    comb_k_max: np.ndarray

    def __len__(self) -> int:
        """Number of hits."""
        return len(self.f_mid)

    @classmethod
    def from_scan(cls, scan: Scan, t0_mjd: float = 0.0, f_ref_mhz: float = 0.0, beam: int | None = None,
                  snr_min: float | None = None, sk_col: str | None = 'auto') -> View:
        """ Build a view from a scan's hit table

        Args:
            scan (Scan): the scan.
            t0_mjd (float): MJD that t_mid counts from.
            f_ref_mhz (float): frequency (MHz) that f_mid counts from.
            beam (int or None): use only hits with this beam_idx (None: all hits).
            snr_min (float or None): use only hits with at least this S/N.
            sk_col (str or None): kurtosis column: 'auto' (hit_sk, else ddsk), a name, or None.

        Returns:
            View: the hits, sorted by frequency at the middle of the scan.
        """
        h = scan.hits if scan.hits is not None else pd.DataFrame()
        half = 0.5 * drift_denominator(scan.n_time) * float(scan.tsamp)
        t_mid = (scan.tstart - t0_mjd) * 86400.0 + half
        if len(h) == 0:
            empty = np.empty(0, dtype='float64')
            return cls(t_mid, *(empty,) * 4, np.empty(0, dtype='int64'), *(empty,) * 6)

        def col(table: pd.DataFrame, name: str) -> np.ndarray:
            return table[name].to_numpy(dtype='float64')

        row = np.arange(len(h))
        keep = np.isfinite(col(h, 'f_start')) & np.isfinite(col(h, 'drift_rate'))
        if beam is not None and 'beam_idx' in h.columns:
            keep &= h['beam_idx'].to_numpy() == beam
        if snr_min is not None:
            keep &= col(h, 'snr') >= snr_min
        h, row = h[keep], row[keep]

        def f_mid_hz(table: pd.DataFrame) -> np.ndarray:
            return (col(table, 'f_start') - f_ref_mhz) * 1e6 + col(table, 'drift_rate') * half

        f_mid = f_mid_hz(h)
        order = np.argsort(f_mid, kind='mergesort')
        name = resolve_sk_column(h, sk_col=sk_col, require_finite=True)
        if name is None:
            log_sk = np.full(len(h), np.nan)
        else:
            log_sk = np.log1p(np.maximum(pd.to_numeric(h[name], errors='coerce').to_numpy(dtype='float64'), 0.0))
        combs = _CollapsedCombs(h)
        if len(combs):
            comb = (f_mid_hz(combs.rows), col(combs.rows, 'drift_rate'), col(combs.rows, 'snr'),
                    combs.spacing_hz, combs.k_min, combs.k_max)
        else:
            comb = (np.empty(0, dtype='float64'),) * 6
        return cls(t_mid, f_mid[order], col(h, 'drift_rate')[order], log_sk[order], col(h, 'snr')[order],
                   row[order], *comb)


@dataclass
class TrackTolerances:
    """ How closely two hits must agree to be the same signal

    The distance between two hits is the root sum of squares of their differences in
    frequency along the track, drift rate and log(1 + SK), each divided by its tolerance.
    """
    freq_tol_hz: float            # Hz
    drift_tol: float              # Hz/s
    accel_tol: float = 0.0        # Hz/s^2, expected change of drift rate between views
    sk_tol: float | None = None   # in log(1 + SK); None ignores the kurtosis
    max_distance: float = 1.5     # largest distance of a match


def _pairs_within(a: View, idx: np.ndarray, b: View,
                  tol: TrackTolerances) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of hits idx of view a and hits of view b that match.

    Returns:
        (i, j, d2): positions in idx, positions in b, and squared distances, sorted by i.
    """
    dt = b.t_mid - a.t_mid
    sigma_d = float(np.hypot(tol.drift_tol, tol.accel_tol * dt))
    # A quarter of drift_tol (half a drift step, by default) is the error of a hit's own drift rate
    sigma_f = float(np.hypot(tol.freq_tol_hz, 0.25 * tol.drift_tol * dt))
    # Using the mean of the two drift rates, a steady change of drift rate gives no frequency error
    # (see docs/pipeline/cadence_filtering.md), so extrapolating with a's alone needs a wider window.
    reach = tol.max_distance * (sigma_f + 0.5 * sigma_d * abs(dt))
    f_pred = a.f_mid[idx] + a.drift[idx] * dt
    lo = np.searchsorted(b.f_mid, f_pred - reach, side='left')
    hi = np.searchsorted(b.f_mid, f_pred + reach, side='right')
    n_cand = hi - lo

    parts = []
    first = 0
    total = np.cumsum(n_cand)
    while first < len(idx):
        done = total[first - 1] if first else 0
        last = max(int(np.searchsorted(total, done + _MAX_PAIRS, side='right')), first + 1)
        n = n_cand[first:last]
        # Candidates of hit i are the consecutive hits lo[i], lo[i] + 1, ..., hi[i] - 1 of b
        i = np.repeat(np.arange(first, last), n)
        j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo[first:last], n)
        k = idx[i]
        df = b.f_mid[j] - a.f_mid[k] - 0.5 * (a.drift[k] + b.drift[j]) * dt
        d2 = (df / sigma_f) ** 2 + ((b.drift[j] - a.drift[k]) / sigma_d) ** 2
        if tol.sk_tol is not None:
            d2 += np.nan_to_num((b.log_sk[j] - a.log_sk[k]) / tol.sk_tol, nan=0.0) ** 2
        ok = d2 <= tol.max_distance ** 2
        parts.append((i[ok], j[ok], d2[ok]))
        first = last
    if not parts:
        return np.empty(0, dtype='int64'), np.empty(0, dtype='int64'), np.empty(0)
    return tuple(np.concatenate(p) for p in zip(*parts))


def _on_comb_tooth(a: View, idx: np.ndarray, b: View, tol: TrackTolerances, min_snr: np.ndarray) -> np.ndarray:
    """True for hits idx of view a that lie on a tooth of a comb collapsed to one hit of view b.

    The kurtosis of the missing teeth is not known, so only frequency and drift rate count.
    """
    found = np.zeros(len(idx), dtype=bool)
    dt = b.t_mid - a.t_mid
    for f, d, snr, spacing, k_min, k_max in zip(b.comb_f_mid, b.comb_drift, b.comb_snr, b.comb_spacing,
                                                b.comb_k_min, b.comb_k_max):
        df = a.f_mid[idx] - f + 0.5 * (a.drift[idx] + d) * dt      # from the kept tooth, at b's time
        df -= np.clip(np.round(df / spacing), k_min, k_max) * spacing
        # In a dense comb every frequency is near a tooth: then require a closer match
        reach = min(tol.max_distance * tol.freq_tol_hz, 0.25 * spacing)
        found |= (np.abs(df) < reach) & (np.abs(a.drift[idx] - d) < tol.max_distance * tol.drift_tol) & (snr > min_snr)
    return found


def match_tracks(targets: Sequence[View], references: Sequence[View], link: TrackTolerances,
                 veto: TrackTolerances, leakage: Sequence[float] | None = None,
                 min_abs_drift: float | None = None) -> np.ndarray:
    """ Find signals with a hit in every target view and no matching hit in any reference view

    Each hit of the first target view starts a track. In each later target view, the track
    takes the hit closest to its previous one. A reference view rejects the track if one of
    its hits (or a tooth of a comb collapsed to one hit) matches any of the track's hits. A
    reference hit at the same frequency but with a different drift rate or kurtosis does not.

    Hits are sorted by frequency, so the time taken grows with the number of hits and not
    with its square.

    Args:
        targets (sequence of View): views that must all see the signal, in time order.
        references (sequence of View): views that must not see it.
        link (TrackTolerances): agreement needed between the hits of a track.
        veto (TrackTolerances): agreement at which a reference hit rejects a track.
        leakage (sequence of float): for each reference, the fraction of the track's S/N that a
            matching hit may have without rejecting it, for a reference that a bright source
            leaks into, such as a neighbouring beam (default: 0 for all).
        min_abs_drift (float or None): leave out hits of the first target view with a drift
            rate (Hz/s) of at most this size, either sign (None: use all).

    Returns:
        np.ndarray: (n_tracks, n_targets) positions of the tracks' hits in each target view,
        in order of frequency. Tracks that share a hit are one signal: only the one with the
        highest summed S/N is returned.
    """
    if not targets:
        return np.empty((0, 0), dtype='int64')
    start = np.arange(len(targets[0]))
    if min_abs_drift is not None:
        start = start[np.abs(targets[0].drift) > min_abs_drift]
    tracks = start[:, None]
    for prev, view in zip(targets[:-1], targets[1:]):
        i, j, d2 = _pairs_within(prev, tracks[:, -1], view, link)
        order = np.lexsort((d2, i))                       # closest hit first for each track
        found, nearest = np.unique(i[order], return_index=True)
        tracks = np.column_stack([tracks[found], j[order][nearest]])
    if len(tracks) == 0:
        return tracks.reshape(0, len(targets))

    snr = np.column_stack([v.snr[tracks[:, k]] for k, v in enumerate(targets)])
    track_snr = np.median(snr, axis=1)
    rejected = np.zeros(len(tracks), dtype=bool)
    for ref, leak in zip(references, [0.0] * len(references) if leakage is None else leakage):
        min_snr = leak * track_snr
        # Compare with every hit of the track, so that a changing drift rate is followed
        for k, view in enumerate(targets):
            i, j, _ = _pairs_within(view, tracks[:, k], ref, veto)
            rejected[i[ref.snr[j] > min_snr[i]]] = True
            rejected |= _on_comb_tooth(view, tracks[:, k], ref, veto, min_snr)
    tracks, snr = tracks[~rejected], snr[~rejected]

    # One track per signal: take the strongest first, and drop any later one that reuses a hit
    used = [set() for _ in targets]
    keep = []
    for n in np.argsort(-snr.sum(axis=1), kind='mergesort'):
        if all(h not in u for h, u in zip(tracks[n], used)):
            keep.append(n)
            for h, u in zip(tracks[n], used):
                u.add(h)
    return tracks[np.sort(np.array(keep, dtype='int64'))]


@register_event_search
class TrackEventSearch(EventSearch):
    """ Direct track matching on frequency, drift rate and spectral kurtosis

    An event is a track with a matching hit in every ON scan, and no OFF hit that matches
    it. An OFF hit must have the same frequency, drift rate *and* kurtosis to reject a track,
    so a signal that crosses interference is kept. See match_tracks() for the algorithm.

    The hit tables do not show interference below the search threshold, or hidden by stronger
    signals, so in crowded bands many of these events are interference. find_et_cadence(),
    run_cadence() and CadenceResult.find_events() therefore also measure every event in the
    OFF data, with check_events(), unless data_check is False. find_events() does not.

    Args:
        freq_tol_hz (float): frequency tolerance in Hz (default: 5 channels).
        drift_tol (float): drift-rate tolerance in Hz/s (default: 2 drift steps of one channel
            per scan).
        accel_tol (float): expected change of drift rate in Hz/s^2 (default: the largest that the
            Earth's rotation gives at the observing frequency).
        sk_tol (float or None): tolerance in log(1 + SK) for an OFF hit to match a track
            (default 0.5). None ignores the kurtosis.
        sk_link_tol (float or None): the same between the ON hits of a track (default 3, very
            loose: the kurtosis of a real signal may change, for example with scintillation).
        max_distance (float): largest distance of a match, in tolerances (default 1.5).
        snr_on (float): minimum S/N for ON hits (None: use all hits).
        snr_off (float): minimum S/N for OFF hits (None: use all hits).
        remove_zero_drift (bool): ignore ON hits with |drift_rate| <= zero_drift_tol.
        zero_drift_tol (float): zero-drift limit in Hz/s (default 0).
        beam_leakage (float or None): for hit tables with several beams, also compare each
            beam with the other beams of the same ON scan, and reject an event if one of them
            has a matching hit above this fraction of its S/N. None compares each beam only
            with its own OFF scans.
        sk_col (str or None): kurtosis column: 'auto' (hit_sk, else ddsk), a name, or None.
    """
    name = 'track'
    data_check_default = True

    def __init__(self, freq_tol_hz: float | None = None, drift_tol: float | None = None,
                 accel_tol: float | None = None, sk_tol: float | None = 0.5, sk_link_tol: float | None = 3.0,
                 max_distance: float = 1.5, snr_on: float | None = None, snr_off: float | None = None,
                 remove_zero_drift: bool = True, zero_drift_tol: float = 0.0,
                 beam_leakage: float | None = None, sk_col: str | None = 'auto') -> None:
        """Store the search parameters (see the class docstring)."""
        self.freq_tol_hz = freq_tol_hz
        self.drift_tol = drift_tol
        self.accel_tol = accel_tol
        self.sk_tol = sk_tol
        self.sk_link_tol = sk_link_tol
        self.max_distance = max_distance
        self.snr_on = snr_on
        self.snr_off = snr_off
        self.remove_zero_drift = remove_zero_drift
        self.zero_drift_tol = zero_drift_tol
        self.beam_leakage = beam_leakage
        self.sk_col = sk_col

    def _tolerances(self, scans: list[Scan]) -> tuple[TrackTolerances, TrackTolerances]:
        """(link, veto) tolerances, with the defaults derived from the scans' resolution."""
        foff_hz = abs(float(scans[0].foff)) * 1e6
        path_s = float(np.median([drift_denominator(s.n_time) * s.tsamp for s in scans]))
        f_max_hz = max(abs(s.fch1 + k * s.foff) for s in scans for k in (0, s.n_chan)) * 1e6
        shared = dict(
            freq_tol_hz=5.0 * foff_hz if self.freq_tol_hz is None else float(self.freq_tol_hz),
            drift_tol=2.0 * foff_hz / path_s if self.drift_tol is None else float(self.drift_tol),
            accel_tol=_EARTH_JERK * f_max_hz if self.accel_tol is None else float(self.accel_tol),
            max_distance=float(self.max_distance),
        )
        return TrackTolerances(sk_tol=self.sk_link_tol, **shared), TrackTolerances(sk_tol=self.sk_tol, **shared)

    def find_events(self, scans: list[Scan]) -> pd.DataFrame:
        """ Find events in the hit tables of a cadence

        Args:
            scans (list of Scan): scans in time order.

        Returns:
            pd.DataFrame: one row per (event, ON scan): event_id, scan_idx, filename, the
            hit's columns, and t_mid (MJD) and f_mid (MHz), the middle of the track in that
            scan. Empty if there are no events.
        """
        no_events = self.empty_events(extra_columns=('f_start', 'drift_rate', 'snr', 't_mid', 'f_mid'))
        on_idx = [k for k, s in enumerate(scans) if s.is_on]
        if not on_idx or all(s.hits is None or len(s.hits) == 0 for s in scans):
            logger.info("TrackEventSearch: 0 events")
            return no_events
        link, veto = self._tolerances(scans)
        beams = sorted({int(b) for s in scans if s.hits is not None and 'beam_idx' in s.hits.columns
                        for b in s.hits['beam_idx'].dropna().unique()}) or [None]
        t0_mjd, f_ref_mhz = scans[0].tstart, scans[0].fch1
        views = {(k, b): View.from_scan(s, t0_mjd, f_ref_mhz, beam=b, sk_col=self.sk_col,
                                        snr_min=self.snr_on if s.is_on else self.snr_off)
                 for k, s in enumerate(scans) for b in beams}

        parts, n_events = [], 0
        for beam in beams:
            targets = [views[k, beam] for k in on_idx]
            references = [views[k, beam] for k, s in enumerate(scans) if not s.is_on]
            leakage = [0.0] * len(references)
            if self.beam_leakage is not None:
                # Beams of OFF scans are left out: one of them may point at the target
                other = [views[k, b] for k in on_idx for b in beams if b != beam]
                references += other
                leakage += [float(self.beam_leakage)] * len(other)
            tracks = match_tracks(targets, references, link, veto, leakage=leakage,
                                  min_abs_drift=self.zero_drift_tol if self.remove_zero_drift else None)
            for n, k in enumerate(on_idx):
                if len(tracks) == 0:
                    break
                view, scan = targets[n], scans[k]
                hits = scan.hits.iloc[view.row[tracks[:, n]]].reset_index(drop=True)
                hits = hits.drop(columns=[c for c in ('event_id', 'scan_idx', 'filename') if c in hits.columns])
                hits.insert(0, 'event_id', np.arange(n_events, n_events + len(tracks)))
                hits.insert(1, 'scan_idx', k)
                hits.insert(2, 'filename', scan.filename)
                hits['t_mid'] = t0_mjd + view.t_mid / 86400.0
                hits['f_mid'] = f_ref_mhz + view.f_mid[tracks[:, n]] / 1e6
                parts.append(hits)
            n_events += len(tracks)
        logger.info(f"TrackEventSearch: {n_events} events from {sum(len(v) for v in views.values())} hits")
        if not parts:
            return no_events
        events = pd.concat(parts, ignore_index=True)
        return events.sort_values(['event_id', 'scan_idx'], kind='mergesort').reset_index(drop=True)
