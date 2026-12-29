"""The HDBSCAN event search."""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd

from ..utils.drift import drift_denominator
from ..utils.log import get_logger
from .base import EventSearch, register_event_search
from .combs import _CollapsedCombs
from .scan import Scan

logger = get_logger('hyperseti.cadence')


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
        from .cluster import _kinematic_distance_sq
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
        from .cluster import _extract_extra_features, _transform_sk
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
        from .cluster import (find_frequency_combs, cluster_tracks_hdbscan, summarize_tracks,
                              cluster_track_properties_hdbscan, prefilter_candidates, fast_group_off_tracks,
                              _resolve_sk_column, _transform_sk, _extract_extra_features)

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
            path_len = drift_denominator(s.n_time) * float(s.tsamp)
            h['t_mid'] = s.tstart + 0.5 * path_len / 86400.0
            h['_t_mid_s'] = (s.tstart - t0_mjd) * 86400.0 + 0.5 * path_len
            h['f_mid'] = h['f_start'].to_numpy(dtype='float64') + 0.5 * h['drift_rate'].to_numpy(dtype='float64') * path_len / 1e6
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
