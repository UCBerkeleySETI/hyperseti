""" Clustering, midpoint-frequency comparison, and comb detection for cadence RFI filtering

Provides CPU/NumPy/SciPy/scikit-learn primitives used by HDBSCANEventSearch:
  - midpoint_frequency_diff: exact symmetric frequency comparison at the time midpoint
  - pairwise_track_distance: normalized pairwise distance matrix in (f_mid, drift, SK, ...)
  - cluster_tracks_hdbscan: block-partitioned HDBSCAN track clustering across scans
  - summarize_tracks: per-track aggregation for comb and property clustering
  - find_frequency_combs: detection of drifting or static narrowband combs at fixed offsets
  - cluster_track_properties_hdbscan: non-local HDBSCAN clustering in signal-property space
"""
from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.special import bdtrc

from ..utils.log import get_logger
from ..utils.stats import resolve_sk_column
logger = get_logger('hyperseti.cadence_cluster')

if TYPE_CHECKING:
    from sklearn.cluster import HDBSCAN


def _make_hdbscan(**kwargs) -> HDBSCAN:
    """ Instantiate sklearn HDBSCAN without triggering FutureWarning on sklearn >= 1.9 """
    from sklearn.cluster import HDBSCAN   # slow import, so only when clustering
    if 'copy' in inspect.signature(HDBSCAN).parameters:
        kwargs.setdefault('copy', True)
    return HDBSCAN(**kwargs)


def _hdbscan_labels(X: np.ndarray, **kwargs) -> np.ndarray:
    """ HDBSCAN cluster label of each sample (-1: noise)

    scikit-learn (up to at least 1.10) applies cluster_selection_epsilon with code that
    converts one-element arrays to scalars, which recent NumPy versions (seen with 2.4.6)
    refuse with a TypeError. The cluster hierarchy is complete by then, so only the last
    step is redone here.

    Args:
        X (np.ndarray): features, or a distance matrix with metric='precomputed'.
        **kwargs: HDBSCAN arguments; must include min_cluster_size and
            cluster_selection_epsilon, and allow_single_cluster=True.

    Returns:
        np.ndarray: label of each sample.
    """
    model = _make_hdbscan(**kwargs)
    try:
        return model.fit_predict(X)
    except TypeError:
        tree = getattr(model, '_single_linkage_tree_', None)
        if tree is None:
            raise
        return _labels_from_tree(tree, model.min_cluster_size, model.cluster_selection_epsilon)


def _labels_from_tree(linkage_tree: np.ndarray, min_cluster_size: int, epsilon: float) -> np.ndarray:
    """ Cluster labels from an HDBSCAN hierarchy, as scikit-learn's tree_to_labels

    Selects clusters by excess of mass with allow_single_cluster=True, then merges clusters
    that split at a distance below epsilon.

    Args:
        linkage_tree (np.ndarray): single linkage tree of a fitted sklearn HDBSCAN.
        min_cluster_size (int): smallest cluster.
        epsilon (float): cluster_selection_epsilon.

    Returns:
        np.ndarray: label of each sample (-1: noise).
    """
    from sklearn.cluster._hdbscan._tree import _condense_tree, _do_labelling
    tree = _condense_tree(linkage_tree, min_cluster_size)
    root = int(tree['parent'].min())
    # Clusters are numbered from the root down. 'value' is lambda = 1 / distance, at which
    # a cluster splits from its parent.
    splits = tree[tree['cluster_size'] > 1]
    parent_of = {int(c): int(p) for c, p in zip(splits['child'], splits['parent'])}
    birth = {root: 0.0, **{int(c): float(v) for c, v in zip(splits['child'], splits['value'])}}
    children = {}
    for child, parent in parent_of.items():
        children.setdefault(parent, []).append(child)

    def descendants(cluster: int) -> list[int]:
        """All clusters below cluster in the hierarchy."""
        found = []
        queue = list(children.get(cluster, ()))
        while queue:
            child = queue.pop()
            found.append(child)
            queue.extend(children.get(child, ()))
        return found

    stability = dict.fromkeys(birth, 0.0)
    for row in tree:
        parent = int(row['parent'])
        stability[parent] += (float(row['value']) - birth[parent]) * int(row['cluster_size'])

    # Excess of mass: keep a cluster if it is at least as stable as the clusters below it
    selected = set()
    for cluster in sorted(stability, reverse=True):
        below = sum(stability[c] for c in children.get(cluster, ()))
        if below > stability[cluster]:
            stability[cluster] = below
        else:
            selected.difference_update(descendants(cluster))
            selected.add(cluster)

    # Replace a cluster that split off below epsilon by its first ancestor that did not
    if epsilon > 0 and selected != {root}:
        merged = set()
        for cluster in selected:
            if birth[cluster] > 0.0 and 1 / birth[cluster] < epsilon:
                cluster = parent_of[cluster]
                while cluster != root and birth[cluster] > 0.0 and 1 / birth[cluster] <= epsilon:
                    cluster = parent_of[cluster]
            merged.add(cluster)
        selected = {c for c in merged if not any(c in descendants(other) for other in merged)}

    label_of = {cluster: label for label, cluster in enumerate(sorted(selected))}
    return _do_labelling(tree, selected, label_of, True, float(epsilon))


def midpoint_frequency_diff(f1_mhz: float | np.ndarray, drift1: float | np.ndarray,
                            t1_s: float | np.ndarray, f2_mhz: float | np.ndarray,
                            drift2: float | np.ndarray,
                            t2_s: float | np.ndarray) -> float | np.ndarray:
    """ Signed frequency discrepancy (Hz) at the time midpoint between two observations

    Evaluates each hit's linear drift trajectory at the midpoint time
    t_m = 0.5 * (t1_s + t2_s) and returns (f2_at_tm - f1_at_tm) in Hz:

        (f2_mhz - f1_mhz) * 1e6 - 0.5 * (drift1 + drift2) * (t2_s - t1_s)

    This equals zero exactly for both constant-drift signals and signals with
    constant frequency acceleration (d^2 f / dt^2 = const), is symmetric in
    magnitude under (1 <-> 2), and reduces smoothly to (f2 - f1) * 1e6 when
    t1_s == t2_s.

    Inputs broadcast against each other (NumPy rules).

    Args:
        f1_mhz (float or np.ndarray): Frequency (MHz) of the first hit at time t1_s
        drift1 (float or np.ndarray): Drift rate (Hz/s) of the first hit
        t1_s (float or np.ndarray): Reference time of the first hit (s, e.g. scan
            midpoint relative to cadence start)
        f2_mhz (float or np.ndarray): Frequency (MHz) of the second hit at time t2_s
        drift2 (float or np.ndarray): Drift rate (Hz/s) of the second hit
        t2_s (float or np.ndarray): Reference time of the second hit (s)

    Returns:
        float or np.ndarray: Signed frequency difference at the time midpoint (Hz);
        a float if all inputs are scalars
    """
    f1 = np.asarray(f1_mhz, dtype='float64')
    f2 = np.asarray(f2_mhz, dtype='float64')
    d1 = np.asarray(drift1, dtype='float64')
    d2 = np.asarray(drift2, dtype='float64')
    t1 = np.asarray(t1_s, dtype='float64')
    t2 = np.asarray(t2_s, dtype='float64')
    diff = (f2 - f1) * 1e6 - 0.5 * (d1 + d2) * (t2 - t1)
    if diff.ndim == 0:
        return float(diff)
    return diff


def _transform_sk(values: np.ndarray | Sequence[float]) -> np.ndarray:
    """ Stabilized spectral kurtosis transform log1p(max(sk, 0)), preserving NaNs """
    arr = np.asarray(values, dtype='float64')
    out = np.full(arr.shape, np.nan, dtype='float64')
    finite = np.isfinite(arr)
    if finite.any():
        out[finite] = np.log1p(np.maximum(arr[finite], 0.0))
    return out


def _resolve_sk_column(df: pd.DataFrame, sk_col: str | None = 'auto') -> str | None:
    """Resolve which spectral kurtosis column ('hit_sk' or 'ddsk') to use, or None."""
    return resolve_sk_column(df, prefer='hit_sk', sk_col=sk_col, require_finite=True)


def _extract_extra_features(df: pd.DataFrame,
                            extra_features: dict | None) -> tuple[list[str], list[np.ndarray], list[float]]:
    """ Extract and transform optional feature columns from a hit table

    Args:
        df (pd.DataFrame): Combined hit table
        extra_features (dict or None): Mapping {col: scale} or {col: (scale, transform_fn)}

    Returns:
        names (list of str), arrays (list of np.ndarray), scales (list of float)
    """
    if not extra_features:
        return [], [], []
    names, arrays, scales = [], [], []
    for col, spec in extra_features.items():
        if col not in df.columns:
            logger.debug(f"_extract_extra_features: column '{col}' not in hits, skipping")
            continue
        if isinstance(spec, (tuple, list)):
            scale, fn = float(spec[0]), spec[1]
        else:
            scale, fn = float(spec), None
        if scale <= 0:
            raise ValueError(f"Feature scale for '{col}' must be > 0, got {scale}")
        raw = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype='float64')
        out = np.full(len(raw), np.nan, dtype='float64')
        finite = np.isfinite(raw)
        if finite.any():
            out[finite] = np.asarray(fn(raw[finite]), dtype='float64') if fn is not None else raw[finite]
        names.append(col)
        arrays.append(out)
        scales.append(scale)
    return names, arrays, scales


def _cadence_project(f_mid: np.ndarray, t_mid: np.ndarray,
                     drift: np.ndarray) -> tuple[np.ndarray, float]:
    """Project hits to the cadence midpoint time and return (f_cadence_mid, cadence_span_s)."""
    fin_t = t_mid[np.isfinite(t_mid)]
    if fin_t.size == 0:
        return np.full(f_mid.shape, np.nan, dtype='float64'), 0.0
    t_min = float(np.min(fin_t))
    t_max = float(np.max(fin_t))
    t_cadence_mid = 0.5 * (t_min + t_max)
    cadence_span_s = t_max - t_min
    return f_mid + drift * (t_cadence_mid - t_mid), cadence_span_s


def _freq_block_width(freq_tol_hz: float, drift_tol: float, accel_tol: float,
                      cadence_span_s: float, scale: float = 5.0,
                      min_scale: float = 10.0) -> float:
    """Frequency gap threshold separating independent cadence frequency blocks."""
    return max(
        float(scale) * (float(freq_tol_hz) + (float(drift_tol) + float(accel_tol) * cadence_span_s) * cadence_span_s),
        float(min_scale) * float(freq_tol_hz),
    )


def _kinematic_distance_sq(f_a: np.ndarray | float, t_a: np.ndarray | float, d_a: np.ndarray | float,
                           f_b: np.ndarray, t_b: np.ndarray, d_b: np.ndarray,
                           freq_tol_hz: float, drift_tol: float, accel_tol: float) -> np.ndarray:
    """Squared dimensionless kinematic distance between broadcastable (a, b) tracks."""
    dt = t_b - t_a
    df_mid = (f_b - f_a) - 0.5 * (d_a + d_b) * dt
    sigma_f = np.maximum(np.hypot(float(freq_tol_hz), float(drift_tol) * np.abs(dt)), 1e-12)
    if accel_tol > 0:
        sigma_d = np.maximum(np.hypot(float(drift_tol), float(accel_tol) * np.abs(dt)), 1e-12)
    else:
        sigma_d = max(float(drift_tol), 1e-12)
    return (df_mid / sigma_f) ** 2 + ((d_b - d_a) / sigma_d) ** 2


def _build_euclidean_block(f_c_blk: np.ndarray, d_blk: np.ndarray, blk_idx: np.ndarray,
                           cadence_span_s: float, freq_tol_hz: float, drift_tol: float,
                           accel_tol: float, feature_arrays: Sequence[np.ndarray],
                           feature_scales: Sequence[float]) -> np.ndarray:
    """Build scaled (m, D) Euclidean feature matrix for a large track block."""
    sigma_f_blk = max(float(freq_tol_hz) + float(drift_tol) * 0.5 * cadence_span_s, 1e-12)
    sigma_d_blk = max(float(drift_tol) + float(accel_tol) * 0.5 * cadence_span_s, 1e-12)
    cols = [f_c_blk / sigma_f_blk, d_blk / sigma_d_blk]
    for arr, scale in zip(feature_arrays, feature_scales):
        sub = arr[blk_idx]
        finite = np.isfinite(sub)
        fill = float(np.median(sub[finite])) if finite.any() else 0.0
        cols.append(np.where(finite, sub, fill) / float(scale))
    return np.column_stack(cols)


def _radius_adjacency(X: np.ndarray, radius: float) -> csr_matrix:
    """Build a symmetric sparse boolean adjacency matrix for pairs within Euclidean radius."""
    pairs = cKDTree(X).query_pairs(float(radius), output_type='ndarray')
    n = len(X)
    if len(pairs):
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        return csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n))
    return csr_matrix((n, n), dtype=bool)


def _has_neighbor_within(sorted_vals: np.ndarray, query_vals: np.ndarray, tol: float) -> np.ndarray:
    """Boolean mask True where each query value is within tol of an element in sorted_vals."""
    q = np.asarray(query_vals, dtype='float64')
    pos = np.searchsorted(sorted_vals, q, side='left')
    near = np.zeros(q.shape, dtype=bool)
    n_ref = len(sorted_vals)
    has_r = pos < n_ref
    if np.any(has_r):
        near[has_r] |= (sorted_vals[pos[has_r]] - q[has_r]) <= float(tol)
    has_l = pos > 0
    if np.any(has_l):
        near[has_l] |= (q[has_l] - sorted_vals[pos[has_l] - 1]) <= float(tol)
    return near


def pairwise_track_distance(f_mid_hz: np.ndarray, t_mid_s: np.ndarray, drift_rate: np.ndarray,
                            freq_tol_hz: float, drift_tol: float, accel_tol: float = 0.0,
                            feature_arrays: Sequence[np.ndarray] | None = None,
                            feature_scales: Sequence[float] | None = None) -> np.ndarray:
    """ Build symmetric pairwise normalized distance matrix for track clustering

    For each pair (i, j):
      - Midpoint frequency discrepancy df_mid is normalized by
        sqrt(freq_tol_hz^2 + (drift_tol * |dt|)^2)
      - Drift difference dd is normalized by
        sqrt(drift_tol^2 + (accel_tol * |dt|)^2)
      - Each optional transformed feature array is normalized by its scale; pairs
        where either member is non-finite contribute 0 on that axis.

    Args:
        f_mid_hz (np.ndarray): Frequency offsets (Hz) relative to a common reference at t_mid_s
        t_mid_s (np.ndarray): Observation midpoint times (s) relative to a common reference
        drift_rate (np.ndarray): Drift rates (Hz/s)
        freq_tol_hz (float): Frequency matching scale at dt=0 (Hz)
        drift_tol (float): Drift-rate tolerance (Hz/s)
        accel_tol (float): Optional drift-rate acceleration allowance (Hz/s^2)
        feature_arrays (sequence of np.ndarray): Optional 1D feature arrays
        feature_scales (sequence of float): Scale divisor for each feature array

    Returns:
        D (np.ndarray): Symmetric (m, m) float64 distance matrix with 0 diagonal
    """
    f_mid = np.asarray(f_mid_hz, dtype='float64')
    t_mid = np.asarray(t_mid_s, dtype='float64')
    drift = np.asarray(drift_rate, dtype='float64')
    m = len(f_mid)
    if m == 0:
        return np.zeros((0, 0), dtype='float64')

    d2 = _kinematic_distance_sq(
        f_mid[:, None], t_mid[:, None], drift[:, None],
        f_mid[None, :], t_mid[None, :], drift[None, :],
        freq_tol_hz, drift_tol, accel_tol,
    )

    if feature_arrays and feature_scales:
        for arr, scale in zip(feature_arrays, feature_scales):
            arr = np.asarray(arr, dtype='float64')
            finite = np.isfinite(arr)
            valid_pair = finite[:, None] & finite[None, :]
            if valid_pair.any():
                safe = np.where(finite, arr, 0.0)
                diff = np.where(valid_pair, (safe[None, :] - safe[:, None]) / float(scale), 0.0)
                d2 += diff ** 2

    D = np.sqrt(np.maximum(d2, 0.0))
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def _split_clusters(labels: np.ndarray, adjacency: np.ndarray | csr_matrix | None,
                    min_cluster_size: int) -> np.ndarray:
    """ Split clusters into connected components, and number those that are large enough

    Args:
        labels (np.ndarray): cluster label of each sample (-1: noise)
        adjacency (np.ndarray or csr_matrix or None): boolean (n, n) matrix, True for samples
            close enough to be linked (None: no split)
        min_cluster_size (int): smaller components become noise

    Returns:
        np.ndarray: new labels, 0, 1, ... (-1: noise)
    """
    out = np.full(len(labels), -1, dtype='int64')
    next_id = 0
    for lbl in np.unique(labels[labels >= 0]):
        idx = np.flatnonzero(labels == lbl)
        if len(idx) < min_cluster_size:
            continue
        if adjacency is None:
            comp = np.zeros(len(idx), dtype='int64')
        else:
            _, comp = connected_components(adjacency[idx][:, idx], directed=False)
        for c in range(int(comp.max()) + 1):
            members = idx[comp == c]
            if len(members) >= min_cluster_size:
                out[members] = next_id
                next_id += 1
    return out


def cluster_tracks_hdbscan(f_mid_hz: np.ndarray, t_mid_s: np.ndarray, drift_rate: np.ndarray,
                           freq_tol_hz: float, drift_tol: float, accel_tol: float = 0.0,
                           feature_arrays: Sequence[np.ndarray] | None = None,
                           feature_scales: Sequence[float] | None = None,
                           min_cluster_size: int = 2, min_samples: int = 2,
                           cluster_selection_epsilon: float = 1.0, max_distance: float | None = 2.0,
                           max_dense_block: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """ Partition hits into frequency blocks and cluster tracks across scans with HDBSCAN

    Hits are projected to the cadence midpoint along their drift rates and split into
    blocks wherever consecutive projected frequencies are more than
    ``max(5 * (freq_tol_hz + (drift_tol + accel_tol * span) * span), 10 * freq_tol_hz)``
    apart (span: cadence length, s). Blocks of up to max_dense_block hits are
    clustered on the pairwise_track_distance matrix; larger blocks on a Euclidean
    approximation (projected frequency and drift scaled by their tolerances, plus the
    scaled features, with NaNs replaced by the median).

    Args:
        f_mid_hz (np.ndarray): Hit midpoint frequency offsets (Hz) from a common reference
        t_mid_s (np.ndarray): Hit (scan) midpoint times (s) from a common reference
        drift_rate (np.ndarray): Drift rates (Hz/s)
        freq_tol_hz (float): Frequency matching scale at dt=0 (Hz)
        drift_tol (float): Drift-rate tolerance (Hz/s)
        accel_tol (float): Drift-rate acceleration allowance (Hz/s^2)
        feature_arrays (sequence of np.ndarray): Optional per-hit feature arrays
        feature_scales (sequence of float): Scale divisor for each feature array
        min_cluster_size (int): HDBSCAN min_cluster_size (at least 2 is used)
        min_samples (int): HDBSCAN min_samples (capped at the block size)
        cluster_selection_epsilon (float): HDBSCAN cluster_selection_epsilon
        max_distance (float or None): Clusters are split into connected components
            with steps <= max_distance (None: no split)
        max_dense_block (int): Largest block clustered with a dense distance matrix

    Returns:
        (np.ndarray, np.ndarray): (cluster_id, track_id), where

        cluster_id (np.ndarray): Global cluster ID (>= 0, or -1 for singleton/noise)
        track_id (np.ndarray): Unique track ID (>= 0) for every cluster and singleton
    """
    n = len(f_mid_hz)
    if n == 0:
        return np.empty(0, dtype='int64'), np.empty(0, dtype='int64')

    eff_min_cluster = max(int(min_cluster_size), 2)
    f_mid = np.asarray(f_mid_hz, dtype='float64')
    t_mid = np.asarray(t_mid_s, dtype='float64')
    drift = np.asarray(drift_rate, dtype='float64')
    feature_arrays = list(feature_arrays or ())
    feature_scales = list(feature_scales or ())

    kin_ok = np.isfinite(f_mid) & np.isfinite(t_mid) & np.isfinite(drift)
    valid_idx = np.flatnonzero(kin_ok)
    cluster_id = np.full(n, -1, dtype='int64')
    next_cluster = 0

    if len(valid_idx) >= eff_min_cluster:
        f_c_valid, cadence_span_s = _cadence_project(f_mid[valid_idx], t_mid[valid_idx], drift[valid_idx])
        order = valid_idx[np.argsort(f_c_valid, kind='mergesort')]
        f_cadence_mid = np.empty(n, dtype='float64')
        f_cadence_mid[valid_idx] = f_c_valid
        w_block = _freq_block_width(freq_tol_hz, drift_tol, accel_tol, cadence_span_s)
        splits = np.flatnonzero(np.diff(f_cadence_mid[order]) > w_block) + 1
        blocks = np.split(order, splits)

        for blk_idx in blocks:
            m = len(blk_idx)
            if m < eff_min_cluster:
                continue
            if m <= max_dense_block:
                blk_feats = [arr[blk_idx] for arr in feature_arrays]
                D = pairwise_track_distance(
                    f_mid[blk_idx], t_mid[blk_idx], drift[blk_idx],
                    freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                    feature_arrays=blk_feats, feature_scales=feature_scales,
                )
                raw = _hdbscan_labels(
                    D,
                    metric='precomputed',
                    min_cluster_size=eff_min_cluster,
                    min_samples=min(int(min_samples), m),
                    cluster_selection_epsilon=float(cluster_selection_epsilon),
                    allow_single_cluster=True,
                )
                adjacency = None if max_distance is None else D <= float(max_distance)
            else:
                X_blk = _build_euclidean_block(
                    f_cadence_mid[blk_idx], drift[blk_idx], blk_idx,
                    cadence_span_s, freq_tol_hz, drift_tol, accel_tol,
                    feature_arrays, feature_scales,
                )
                raw = _hdbscan_labels(
                    X_blk,
                    metric='euclidean',
                    min_cluster_size=eff_min_cluster,
                    min_samples=min(int(min_samples), m),
                    cluster_selection_epsilon=float(cluster_selection_epsilon),
                    allow_single_cluster=True,
                )
                adjacency = None if max_distance is None else _radius_adjacency(X_blk, max_distance)

            refined = _split_clusters(raw, adjacency, eff_min_cluster)
            valid = refined >= 0
            if valid.any():
                cluster_id[blk_idx[valid]] = refined[valid] + next_cluster
                next_cluster += int(refined[valid].max()) + 1

    track_id = np.empty(n, dtype='int64')
    clustered = cluster_id >= 0
    track_id[clustered] = cluster_id[clustered]
    n_noise = int((~clustered).sum())
    track_id[~clustered] = np.arange(next_cluster, next_cluster + n_noise, dtype='int64')
    return cluster_id, track_id


def summarize_tracks(track_id: np.ndarray, cluster_id: np.ndarray, scan_idx: np.ndarray,
                     is_on: np.ndarray, f_mid_hz: np.ndarray, t_mid_s: np.ndarray,
                     drift_rate: np.ndarray, sk_transformed: np.ndarray | None = None,
                     extra_arrays: Sequence[np.ndarray] | None = None) -> pd.DataFrame:
    """ Aggregate hit-level arrays into one summary row per track_id

    All arguments are per-hit arrays of the same length.

    Args:
        track_id (np.ndarray): Track ID of each hit (from cluster_tracks_hdbscan)
        cluster_id (np.ndarray): Cluster ID of each hit (-1 for singletons)
        scan_idx (np.ndarray): Scan index of each hit
        is_on (np.ndarray): Boolean, True for hits in ON scans
        f_mid_hz (np.ndarray): Midpoint frequency offsets (Hz)
        t_mid_s (np.ndarray): Midpoint times (s)
        drift_rate (np.ndarray): Drift rates (Hz/s)
        sk_transformed (np.ndarray or None): Optional transformed SK (see _transform_sk)
        extra_arrays (sequence of np.ndarray): Optional extra per-hit features

    Returns:
        pd.DataFrame: one row per track, sorted by track_id, with columns track_id,
        cluster_id, t_mid_s (mean), f_mid_hz (median frequency projected to t_mid_s),
        drift_rate (median), sk_val (median of finite SK, NaN if none), has_off, has_on,
        n_on_scans, n_off_scans, n_hits, and extra_0, extra_1, ... (medians of the
        extra arrays)
    """
    n_hits = len(track_id)
    extra_arrays = list(extra_arrays or ())
    if n_hits == 0:
        cols = ['track_id', 'cluster_id', 't_mid_s', 'f_mid_hz', 'drift_rate',
                'sk_val', 'has_off', 'has_on', 'n_on_scans', 'n_off_scans', 'n_hits']
        cols.extend([f'extra_{k}' for k in range(len(extra_arrays))])
        return pd.DataFrame(columns=cols)

    order = np.argsort(track_id, kind='mergesort')
    tid_s = track_id[order]
    splits = np.flatnonzero(np.diff(tid_s)) + 1
    groups = np.split(order, splits)

    rows = []
    for idx in groups:
        t_m = float(np.mean(t_mid_s[idx]))
        d_m = float(np.median(drift_rate[idx]))
        f_proj = f_mid_hz[idx] + drift_rate[idx] * (t_m - t_mid_s[idx])
        f_m = float(np.median(f_proj))

        if sk_transformed is not None:
            sk_sub = sk_transformed[idx]
            fin = np.isfinite(sk_sub)
            sk_v = float(np.median(sk_sub[fin])) if fin.any() else np.nan
        else:
            sk_v = np.nan

        on_sub = is_on[idx]
        sc_sub = scan_idx[idx]
        n_on_sc = int(np.unique(sc_sub[on_sub]).size) if on_sub.any() else 0
        n_off_sc = int(np.unique(sc_sub[~on_sub]).size) if (~on_sub).any() else 0

        row = {
            'track_id': int(track_id[idx[0]]),
            'cluster_id': int(cluster_id[idx[0]]),
            't_mid_s': t_m,
            'f_mid_hz': f_m,
            'drift_rate': d_m,
            'sk_val': sk_v,
            'has_off': n_off_sc > 0,
            'has_on': n_on_sc > 0,
            'n_on_scans': n_on_sc,
            'n_off_scans': n_off_sc,
            'n_hits': int(len(idx)),
        }
        for k, arr in enumerate(extra_arrays):
            sub = arr[idx]
            fin = np.isfinite(sub)
            row[f'extra_{k}'] = float(np.median(sub[fin])) if fin.any() else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def _comb_chance(members: np.ndarray, tooth: np.ndarray, f_ref: np.ndarray, comparable: np.ndarray,
                 tol_hz: float, reach_hz: float, spacing_is_known: bool) -> float:
    """ Probability that a track lies on a comb this good by accident

    The null hypothesis is that comparable tracks lie at random frequencies with the density
    seen around the comb. A track and any one of its neighbours define a lattice, so only the
    teeth beyond those two are evidence. The binomial probability of filling that many of the
    remaining tooth positions is multiplied by the number of neighbours that could have
    defined a lattice.

    Args:
        members (np.ndarray): indices of the tracks in the comb
        tooth (np.ndarray): tooth number of each member
        f_ref (np.ndarray): frequency of every track at a common time (Hz)
        comparable (np.ndarray): True for tracks that could be linked to the comb (similar
            drift rate and SK), members included
        tol_hz (float): frequency tolerance of a tooth (Hz)
        reach_hz (float): largest frequency difference at which two tracks are compared (Hz)
        spacing_is_known (bool): the spacing was given, so one track defines the lattice

    Returns:
        float: probability estimate, from 0 to 1
    """
    lo, hi = f_ref[members].min(), f_ref[members].max()
    other = comparable.copy()
    other[members] = False
    f_other = f_ref[other]
    n_inside = int(np.count_nonzero((f_other >= lo) & (f_other <= hi)))
    n_around = int(np.count_nonzero((f_other >= lo - reach_hz) & (f_other <= hi + reach_hz)))

    n_free = 1 if spacing_is_known else 2       # tracks that define the lattice
    # Tracks can bunch up, so use the higher of the densities inside and around the comb
    density = max(n_inside / max(hi - lo, tol_hz), (n_around + n_free) / (hi - lo + 2 * reach_hz))
    p_tooth = -np.expm1(-density * 2 * tol_hz)

    n_teeth = np.unique(tooth).size
    n_slots = int(tooth.max() - tooth.min()) + 1
    n_trials = 1 if spacing_is_known else n_around + n_teeth - 1
    return min(1.0, n_trials * float(bdtrc(n_teeth - n_free - 1, n_slots - n_free, p_tooth)))


def _collect_comb_edges(
    f_mid: np.ndarray,
    t_mid: np.ndarray,
    drift: np.ndarray,
    sk: np.ndarray | None,
    f_c: np.ndarray,
    valid_pos: np.ndarray,
    min_spacing_hz: float,
    max_spacing_hz: float,
    tol_hz: float,
    drift_tol: float,
    accel_tol: float,
    ddsk_tol: float | None,
    max_gap: int,
    cadence_span: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect drift/SK-compatible track pairs whose midpoint frequency offset is in comb range."""
    order = valid_pos[np.argsort(f_c[valid_pos], kind='mergesort')]
    f_c_sorted = f_c[order]

    w_comb = float(max_gap) * float(max_spacing_hz) + float(tol_hz) + (
        float(drift_tol) + float(accel_tol) * cadence_span
    ) * cadence_span
    hi_bounds = np.searchsorted(f_c_sorted, f_c_sorted + w_comb, side='right')

    edge_u_list, edge_v_list, edge_d_list = [], [], []
    d_min = max(float(min_spacing_hz) - float(tol_hz), 1e-9)
    d_max = float(max_gap) * float(max_spacing_hz) + float(tol_hz)

    for pos_a in range(len(order) - 1):
        pos_hi = int(hi_bounds[pos_a])
        if pos_hi <= pos_a + 1:
            continue
        ia = int(order[pos_a])
        ib = order[pos_a + 1:pos_hi]

        dt_ab = t_mid[ib] - t_mid[ia]
        d_tol = float(drift_tol) + float(accel_tol) * np.abs(dt_ab)
        ok = np.abs(drift[ib] - drift[ia]) <= d_tol
        if ddsk_tol is not None and sk is not None and np.isfinite(sk[ia]):
            fin_b = np.isfinite(sk[ib])
            ok &= (~fin_b) | (np.abs(sk[ib] - sk[ia]) <= float(ddsk_tol))
        if not ok.any():
            continue

        ib = ib[ok]
        dt_ab = dt_ab[ok]
        df_ab = (f_mid[ib] - f_mid[ia]) - 0.5 * (drift[ia] + drift[ib]) * dt_ab
        d_ab = np.abs(df_ab)

        in_range = (d_ab >= d_min) & (d_ab <= d_max)
        if not in_range.any():
            continue
        ib = ib[in_range]
        d_ab = d_ab[in_range]
        edge_u_list.append(np.full(len(ib), ia, dtype='int64'))
        edge_v_list.append(ib)
        edge_d_list.append(d_ab)

    if not edge_u_list:
        empty_i = np.empty(0, dtype='int64')
        return empty_i, empty_i, np.empty(0, dtype='float64')
    return np.concatenate(edge_u_list), np.concatenate(edge_v_list), np.concatenate(edge_d_list)


def _candidate_comb_spacings(
    edge_d: np.ndarray,
    min_spacing_hz: float,
    max_spacing_hz: float,
    tol_hz: float,
    max_gap: int,
    known_spacings_hz: Sequence[float] | None,
) -> list[float]:
    """Cluster pair distances into deduplicated candidate fundamental comb spacings."""
    all_d_sorted = np.sort(edge_d)
    in_fund = edge_d[(edge_d >= float(min_spacing_hz)) & (edge_d <= float(max_spacing_hz))]
    cand_spacings: list[float] = []
    if len(in_fund) > 0:
        in_fund = np.sort(in_fund)
        grp_splits = np.flatnonzero(np.diff(in_fund) > float(tol_hz)) + 1
        for grp in np.split(in_fund, grp_splits):
            s_med = float(np.median(grp))
            if len(grp) >= 2:
                cand_spacings.append(s_med)
            elif max_gap >= 2:
                targets = s_med * np.arange(2, int(max_gap) + 1, dtype='float64')
                if _has_neighbor_within(all_d_sorted, targets, float(tol_hz)).any():
                    cand_spacings.append(s_med)

    if known_spacings_hz is not None:
        for sp in known_spacings_hz:
            sp_f = float(sp)
            if float(min_spacing_hz) <= sp_f <= float(max_spacing_hz):
                cand_spacings.append(sp_f)

    dedup: list[float] = []
    min_sep = max(0.25 * float(tol_hz), 1e-6)
    for sp in sorted(cand_spacings):
        if not dedup or abs(sp - dedup[-1]) > min_sep:
            dedup.append(sp)
    return dedup


def _propose_comb_lattices(
    s: float,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_d: np.ndarray,
    m: int,
    f_mid: np.ndarray,
    t_mid: np.ndarray,
    drift: np.ndarray,
    min_spacing_hz: float,
    max_spacing_hz: float,
    tol_hz: float,
    drift_tol: float,
    accel_tol: float,
    min_size: int,
    max_gap: int,
) -> list[tuple[int, float, np.ndarray, np.ndarray, float]]:
    """Build OLS-refined lattice comb proposals for one candidate spacing ``s``."""
    k_edge = np.rint(edge_d / s).astype('int64')
    edge_ok = (k_edge >= 1) & (k_edge <= int(max_gap)) & (np.abs(edge_d - k_edge * s) <= float(tol_hz))
    if not edge_ok.any():
        return []

    eu, ev = edge_u[edge_ok], edge_v[edge_ok]
    rows = np.concatenate([eu, ev])
    cols = np.concatenate([ev, eu])
    adj = csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(m, m))
    _, comp = connected_components(adj, directed=False)
    counts = np.bincount(comp)

    proposals: list[tuple[int, float, np.ndarray, np.ndarray, float]] = []
    for c_idx in np.flatnonzero(counts >= int(min_size)):
        members = np.flatnonzero(comp == c_idx)
        t_ref = float(np.mean(t_mid[members]))
        f_proj = f_mid[members] + drift[members] * (t_ref - t_mid[members])
        k_u = np.rint((f_proj - f_proj.min()) / s).astype('int64')
        if np.unique(k_u).size < int(min_size):
            continue

        k_mean, f_mean = float(np.mean(k_u)), float(np.mean(f_proj))
        denom = float(np.sum((k_u - k_mean) ** 2))
        if denom <= 0:
            continue
        s_hat = float(np.sum((k_u - k_mean) * (f_proj - f_mean)) / denom)
        if not (float(min_spacing_hz) <= s_hat <= float(max_spacing_hz)):
            continue
        f0_hat = f_mean - s_hat * k_mean

        dt_ref = np.abs(t_mid[members] - t_ref)
        per_track_tol = float(tol_hz) + (float(drift_tol) + 0.5 * float(accel_tol) * dt_ref) * dt_ref
        inlier = np.abs(f_proj - (f0_hat + k_u * s_hat)) <= per_track_tol
        if int(inlier.sum()) < int(min_size):
            continue

        members_in = members[inlier]
        f_proj_in = f_proj[inlier]
        k_in = np.rint((f_proj_in - f_proj_in.min()) / s_hat).astype('int64')
        uniq_k = np.unique(k_in)
        if uniq_k.size < int(min_size):
            continue

        k_mean, f_mean = float(np.mean(k_in)), float(np.mean(f_proj_in))
        denom = float(np.sum((k_in - k_mean) ** 2))
        if denom <= 0:
            continue
        s_hat = float(np.sum((k_in - k_mean) * (f_proj_in - f_mean)) / denom)
        if not (float(min_spacing_hz) <= s_hat <= float(max_spacing_hz)):
            continue

        gap_splits = np.flatnonzero(np.diff(uniq_k) > int(max_gap)) + 1
        for k_seg in np.split(uniq_k, gap_splits):
            if k_seg.size < int(min_size):
                continue
            seg_mask = np.isin(k_in, k_seg)
            proposals.append((int(seg_mask.sum()), -s_hat, members_in[seg_mask], k_in[seg_mask], s_hat))
    return proposals


def find_frequency_combs(f_mid_hz: np.ndarray, t_mid_s: np.ndarray, drift_rate: np.ndarray,
                         has_off: np.ndarray, sk_val: np.ndarray | None = None,
                         min_spacing_hz: float = 20.0,
                         max_spacing_hz: float = 1e5, tol_hz: float = 10.0,
                         drift_tol: float = 0.05, accel_tol: float = 0.0,
                         ddsk_tol: float | None = None, min_size: int = 3, max_gap: int = 3,
                         known_spacings_hz: Sequence[float] | None = None,
                         max_chance: float | None = 0.01) -> dict:
    """ Detect drifting or static frequency combs across track summaries

    Pairs of tracks are compared using exact midpoint frequency offset and matched
    drift rates (plus optional SK proximity). Candidate fundamental spacings are
    validated against a global linear frequency lattice f(k) = f0 + k * spacing,
    tolerating up to max_gap missing teeth between consecutive detected teeth. Combs that
    are likely to be a chance alignment of unrelated tracks are left out: the more tracks
    share the drift rate nearby, the more teeth a comb needs.

    Args:
        f_mid_hz (np.ndarray): Track midpoint frequency offsets (Hz)
        t_mid_s (np.ndarray): Track midpoint times (s)
        drift_rate (np.ndarray): Track drift rates (Hz/s)
        has_off (np.ndarray): Boolean mask, True if track contains any OFF-scan hit
        sk_val (np.ndarray or None): Optional transformed SK per track
        min_spacing_hz (float): Minimum fundamental comb spacing (Hz)
        max_spacing_hz (float): Maximum fundamental comb spacing (Hz)
        tol_hz (float): Frequency matching tolerance (Hz)
        drift_tol (float): Drift-rate tolerance (Hz/s)
        accel_tol (float): Drift-rate acceleration allowance (Hz/s^2)
        ddsk_tol (float or None): Optional tolerance on transformed SK difference
        min_size (int): Minimum number of distinct comb teeth required
        max_gap (int): Maximum tooth-index step ``k_next - k_prev`` allowed between
            consecutive detected teeth (1: contiguous teeth only; 2: up to 1 missing tooth).
        known_spacings_hz (sequence or None): Explicit fundamental spacings (Hz) to test
        max_chance (float or None): Largest probability that a track lies on such a comb by
            accident (see _comb_chance). None accepts every comb with min_size teeth.

    Returns:
        dict with keys:
            'comb_id': int array (M,), -1 if not in a comb
            'comb_spacing_hz': float64 array (M,), NaN if not in a comb
            'comb_size': int array (M,), 0 if not in a comb
            'comb_has_off': bool array (M,)
            'combs': list of metadata dicts per detected comb
    """
    f_mid = np.asarray(f_mid_hz, dtype='float64')
    t_mid = np.asarray(t_mid_s, dtype='float64')
    drift = np.asarray(drift_rate, dtype='float64')
    off_mask = np.asarray(has_off, dtype=bool)
    sk = None if sk_val is None else np.asarray(sk_val, dtype='float64')

    m = len(f_mid)
    comb_id = np.full(m, -1, dtype='int64')
    comb_spacing_hz = np.full(m, np.nan, dtype='float64')
    comb_size = np.zeros(m, dtype='int64')
    comb_has_off = np.zeros(m, dtype=bool)
    empty_res = {
        'comb_id': comb_id,
        'comb_spacing_hz': comb_spacing_hz,
        'comb_size': comb_size,
        'comb_has_off': comb_has_off,
        'combs': [],
    }
    if m < min_size:
        return empty_res

    f_c, cadence_span = _cadence_project(f_mid, t_mid, drift)
    valid_pos = np.flatnonzero(np.isfinite(f_c) & np.isfinite(f_mid) & np.isfinite(t_mid) & np.isfinite(drift))
    if len(valid_pos) < min_size:
        return empty_res

    d_max = float(max_gap) * float(max_spacing_hz) + float(tol_hz)
    d_tol_max = float(drift_tol) + float(accel_tol) * cadence_span
    edge_u, edge_v, edge_d = _collect_comb_edges(
        f_mid, t_mid, drift, sk, f_c, valid_pos, min_spacing_hz, max_spacing_hz,
        tol_hz, drift_tol, accel_tol, ddsk_tol, max_gap, cadence_span,
    )
    if len(edge_d) == 0:
        return empty_res

    dedup_spacings = _candidate_comb_spacings(edge_d, min_spacing_hz, max_spacing_hz, tol_hz, max_gap, known_spacings_hz)
    proposals: list[tuple[int, float, np.ndarray, np.ndarray, float]] = []
    for s in dedup_spacings:
        proposals.extend(_propose_comb_lattices(
            s, edge_u, edge_v, edge_d, m, f_mid, t_mid, drift,
            min_spacing_hz, max_spacing_hz, tol_hz, drift_tol, accel_tol, min_size, max_gap,
        ))

    # Rank largest comb first; smallest fundamental spacing breaks ties
    proposals.sort(key=lambda item: (item[0], item[1]), reverse=True)

    def _is_chance(sub_members: np.ndarray, sub_k: np.ndarray, spacing: float) -> bool:
        if max_chance is None:
            return False
        comparable = np.abs(drift - np.median(drift[sub_members])) <= d_tol_max
        if ddsk_tol is not None and sk is not None and np.isfinite(sk[sub_members]).any():
            sk_mid = np.nanmedian(sk[sub_members])
            comparable &= ~(np.abs(sk - sk_mid) > float(ddsk_tol))      # a missing SK is comparable
        comparable[sub_members] = True
        known = any(abs(spacing - float(sp)) <= float(tol_hz) for sp in known_spacings_hz or ())
        chance = _comb_chance(sub_members, sub_k, f_c, comparable, float(tol_hz), d_max, known)
        return chance > float(max_chance)

    claimed = np.zeros(m, dtype=bool)
    combs = []
    next_comb = 0
    for _, _, seg_members, seg_k, s_hat in proposals:
        unclaimed = ~claimed[seg_members]
        if int(unclaimed.sum()) < int(min_size):
            continue
        rem_members = seg_members[unclaimed]
        rem_k = seg_k[unclaimed]
        uniq_rem_k = np.unique(rem_k)
        if uniq_rem_k.size < int(min_size):
            continue

        # Re-split by max_gap if claiming earlier combs broke tooth contiguity
        if not unclaimed.all():
            rem_splits = np.flatnonzero(np.diff(uniq_rem_k) > int(max_gap)) + 1
            k_segs = np.split(uniq_rem_k, rem_splits)
        else:
            k_segs = [uniq_rem_k]

        for k_seg in k_segs:
            if k_seg.size < int(min_size):
                continue
            sub_mask = np.isin(rem_k, k_seg)
            sub_members = rem_members[sub_mask]
            if _is_chance(sub_members, rem_k[sub_mask], s_hat):
                continue
            claimed[sub_members] = True
            has_off_comb = bool(off_mask[sub_members].any())
            size_comb = int(len(sub_members))
            comb_id[sub_members] = next_comb
            comb_spacing_hz[sub_members] = s_hat
            comb_size[sub_members] = size_comb
            comb_has_off[sub_members] = has_off_comb
            combs.append({
                'comb_id': next_comb,
                'spacing_hz': s_hat,
                'size': size_comb,
                'n_teeth': int(k_seg.size),
                'has_off': has_off_comb,
                'member_indices': sub_members,
            })
            next_comb += 1

    return {
        'comb_id': comb_id,
        'comb_spacing_hz': comb_spacing_hz,
        'comb_size': comb_size,
        'comb_has_off': comb_has_off,
        'combs': combs,
    }


def _prune_dense_blocks_by_support(idx: np.ndarray, f_cadence_mid: np.ndarray,
                                   f_mid: np.ndarray, t_mid: np.ndarray, drift: np.ndarray,
                                   scan_idx: np.ndarray, req_on: int,
                                   freq_tol_hz: float, drift_tol: float, accel_tol: float,
                                   feature_arrays: Sequence[np.ndarray], feature_scales: Sequence[float],
                                   max_distance: float | None, max_dense_block: int) -> np.ndarray:
    """ Keep only ON indices belonging to kinematic groups spanning >= req_on ON scans """
    if req_on <= 1 or len(idx) == 0:
        return idx

    idx = idx[np.isfinite(f_cadence_mid[idx])]
    if len(idx) == 0:
        return idx
    fin_t = t_mid[np.isfinite(t_mid)]
    cadence_span_s = float(np.max(fin_t) - np.min(fin_t)) if fin_t.size > 0 else 0.0
    order = idx[np.argsort(f_cadence_mid[idx], kind='mergesort')]
    w_scale = max(float(max_distance) if max_distance is not None else 2.0, 2.0)
    w_on = _freq_block_width(freq_tol_hz, drift_tol, accel_tol, cadence_span_s, scale=w_scale, min_scale=5.0)
    splits = np.flatnonzero(np.diff(f_cadence_mid[order]) > w_on) + 1
    keep = []

    for blk in np.split(order, splits):
        if np.unique(scan_idx[blk]).size < req_on:
            continue
        if max_distance is not None and len(blk) <= max_dense_block:
            blk_feats = [arr[blk] for arr in feature_arrays]
            D = pairwise_track_distance(
                f_mid[blk], t_mid[blk], drift[blk],
                freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                feature_arrays=blk_feats, feature_scales=feature_scales,
            )
            adj = D <= float(max_distance)
            n_comp, comp = connected_components(adj, directed=False)
            for c in range(n_comp):
                members = blk[comp == c]
                if np.unique(scan_idx[members]).size >= req_on:
                    keep.append(members)
        else:
            keep.append(blk)

    return np.concatenate(keep) if keep else np.empty(0, dtype='int64')


def prefilter_candidates(f_mid_hz: np.ndarray, t_mid_s: np.ndarray, drift_rate: np.ndarray,
                         scan_idx: np.ndarray, is_on: np.ndarray,
                         freq_tol_hz: float, drift_tol: float, accel_tol: float = 0.0,
                         feature_arrays: Sequence[np.ndarray] | None = None,
                         feature_scales: Sequence[float] | None = None,
                         req_on: int = 1, remove_zero_drift: bool = True, zero_drift_tol: float = 0.0,
                         max_distance: float | None = 2.0, pre_off_distance: float | None = 1.0,
                         max_dense_block: int = 3000) -> dict:
    """ Fast O(N log N) pre-HDBSCAN filter to prune obvious non-candidates and RFI

    Eliminates:
      1. Zero-drift ON hits (when remove_zero_drift=True).
      2. Incomplete ON candidates that cannot reach req_on distinct ON scans within
         max_distance (via frequency-block sweep + small-block connected components).
      3. Obvious OFF-matched ON hits within pre_off_distance of any OFF hit (via
         vectorized sorted-frequency sweep and midpoint distance), propagated across
         tight (<= pre_off_distance) ON links, followed by an ON-support recheck.

    Returns a mask `hdbscan_mask` containing only surviving ON candidates plus OFF hits
    within the HDBSCAN block window `w_block` of at least one surviving ON candidate.

    Args:
        f_mid_hz (np.ndarray): Hit midpoint frequency offsets (Hz) from a common reference
        t_mid_s (np.ndarray): Hit (scan) midpoint times (s) from a common reference
        drift_rate (np.ndarray): Drift rates (Hz/s)
        scan_idx (np.ndarray): Scan index of each hit
        is_on (np.ndarray): Boolean, True for hits in ON scans
        freq_tol_hz (float): Frequency matching scale at dt=0 (Hz)
        drift_tol (float): Drift-rate tolerance (Hz/s)
        accel_tol (float): Drift-rate acceleration allowance (Hz/s^2)
        feature_arrays (sequence of np.ndarray): Optional per-hit feature arrays
        feature_scales (sequence of float): Scale divisor for each feature array
        req_on (int): Distinct ON scans a candidate group must span (<= 1 disables step 2)
        remove_zero_drift (bool): Apply step 1
        zero_drift_tol (float): ON hits with |drift_rate| <= this (Hz/s) are zero-drift
        max_distance (float or None): Largest normalized step inside a group (step 2)
        pre_off_distance (float or None): Normalized OFF-match distance for step 3
            (None or <= 0 disables it)
        max_dense_block (int): Largest block handled with a dense distance matrix

    Returns:
        dict: boolean (N,) arrays 'cand_on_mask' (surviving ON candidates),
        'hdbscan_mask' (hits to pass to HDBSCAN), 'pre_zero_drift', 'pre_incomplete_on'
        and 'pre_off_match' (hits removed by steps 1, 2 and 3), and 'stats' (dict of
        counts: n_total, n_on, n_zero_drift, n_incomplete_on, n_pre_off_veto,
        n_cand_on, n_to_hdbscan)
    """
    n = len(f_mid_hz)
    empty_bool = np.zeros(n, dtype=bool)
    if n == 0:
        return {
            'cand_on_mask': empty_bool,
            'hdbscan_mask': empty_bool.copy(),
            'pre_zero_drift': empty_bool.copy(),
            'pre_incomplete_on': empty_bool.copy(),
            'pre_off_match': empty_bool.copy(),
            'stats': {
                'n_total': 0, 'n_on': 0, 'n_zero_drift': 0,
                'n_incomplete_on': 0, 'n_pre_off_veto': 0,
                'n_cand_on': 0, 'n_to_hdbscan': 0,
            },
        }

    f_mid = np.asarray(f_mid_hz, dtype='float64')
    t_mid = np.asarray(t_mid_s, dtype='float64')
    drift = np.asarray(drift_rate, dtype='float64')
    scan_idx = np.asarray(scan_idx, dtype='int64')
    is_on = np.asarray(is_on, dtype=bool)
    feature_arrays = [np.asarray(a, dtype='float64') for a in (feature_arrays or ())]
    feature_scales = [float(s) for s in (feature_scales or ())]

    f_cadence_mid, cadence_span_s = _cadence_project(f_mid, t_mid, drift)
    finite_kin = np.isfinite(f_mid) & np.isfinite(t_mid) & np.isfinite(drift) & np.isfinite(f_cadence_mid)

    # P1: Zero-drift ON pre-filter
    if remove_zero_drift:
        pre_zero_drift = is_on & finite_kin & (np.abs(drift) <= float(zero_drift_tol))
    else:
        pre_zero_drift = np.zeros(n, dtype=bool)

    active_on = is_on & finite_kin & (~pre_zero_drift)
    active_on_idx = np.flatnonzero(active_on)

    # P2: Kinematic ON-scan support pre-filter
    cand_on_idx = _prune_dense_blocks_by_support(
        active_on_idx, f_cadence_mid, f_mid, t_mid, drift, scan_idx, req_on,
        freq_tol_hz, drift_tol, accel_tol, feature_arrays, feature_scales,
        max_distance, max_dense_block,
    )
    cand_on_mask = np.zeros(n, dtype=bool)
    cand_on_mask[cand_on_idx] = True
    pre_incomplete_on = active_on & (~cand_on_mask)

    # P3: Fast direct OFF-match pre-veto
    pre_off_match = np.zeros(n, dtype=bool)
    off_idx = np.flatnonzero((~is_on) & finite_kin)
    if pre_off_distance is not None and float(pre_off_distance) > 0 and len(cand_on_idx) > 0 and len(off_idx) > 0:
        pre_off_d = float(pre_off_distance)
        pre_off_d2 = pre_off_d ** 2
        off_order = off_idx[np.argsort(f_cadence_mid[off_idx], kind='mergesort')]
        f_c_off = f_cadence_mid[off_order]
        w_off = _freq_block_width(freq_tol_hz, drift_tol, accel_tol, cadence_span_s, scale=pre_off_d, min_scale=5.0)

        f_c_on = f_cadence_mid[cand_on_idx]
        lo = np.searchsorted(f_c_off, f_c_on - w_off, side='left')
        hi = np.searchsorted(f_c_off, f_c_on + w_off, side='right')

        direct_off = np.zeros(len(cand_on_idx), dtype=bool)
        for k, i in enumerate(cand_on_idx):
            a, b = int(lo[k]), int(hi[k])
            if b <= a:
                continue
            j_arr = off_order[a:b]
            d2 = _kinematic_distance_sq(
                f_mid[i], t_mid[i], drift[i],
                f_mid[j_arr], t_mid[j_arr], drift[j_arr],
                freq_tol_hz, drift_tol, accel_tol,
            )
            for arr, scale in zip(feature_arrays, feature_scales):
                vi = arr[i]
                if not np.isfinite(vi):
                    continue
                vj = arr[j_arr]
                fin = np.isfinite(vj)
                if fin.any():
                    diff = np.where(fin, (np.where(fin, vj, 0.0) - vi) / scale, 0.0)
                    d2 += diff ** 2
            if np.any(d2 <= pre_off_d2):
                direct_off[k] = True

        if direct_off.any():
            # Propagate pre_off_match across tight ON links (<= pre_off_distance)
            direct_global = np.zeros(n, dtype=bool)
            direct_global[cand_on_idx[direct_off]] = True
            on_order = cand_on_idx[np.argsort(f_c_on, kind='mergesort')]
            splits = np.flatnonzero(np.diff(f_cadence_mid[on_order]) > w_off) + 1
            for blk in np.split(on_order, splits):
                if not direct_global[blk].any():
                    continue
                if len(blk) == 1:
                    pre_off_match[blk] = True
                elif len(blk) <= max_dense_block:
                    blk_feats = [arr[blk] for arr in feature_arrays]
                    D = pairwise_track_distance(
                        f_mid[blk], t_mid[blk], drift[blk],
                        freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                        feature_arrays=blk_feats, feature_scales=feature_scales,
                    )
                    n_comp, comp = connected_components(D <= pre_off_d, directed=False)
                    for c in range(n_comp):
                        members = blk[comp == c]
                        if direct_global[members].any():
                            pre_off_match[members] = True
                else:
                    pre_off_match[blk[direct_global[blk]]] = True

            # Re-verify ON scan support after removing pre-OFF-vetoed hits
            rem_on_idx = cand_on_idx[~pre_off_match[cand_on_idx]]
            surv_on_idx = _prune_dense_blocks_by_support(
                rem_on_idx, f_cadence_mid, f_mid, t_mid, drift, scan_idx, req_on,
                freq_tol_hz, drift_tol, accel_tol, feature_arrays, feature_scales,
                max_distance, max_dense_block,
            )
            new_cand_mask = np.zeros(n, dtype=bool)
            new_cand_mask[surv_on_idx] = True
            newly_incomplete = cand_on_mask & (~pre_off_match) & (~new_cand_mask)
            pre_incomplete_on |= newly_incomplete
            cand_on_mask = new_cand_mask
            cand_on_idx = surv_on_idx

    # P4: Include surviving ON candidates and OFF hits within HDBSCAN block window w_block
    hdbscan_mask = np.zeros(n, dtype=bool)
    if len(cand_on_idx) > 0:
        hdbscan_mask[cand_on_idx] = True
        if len(off_idx) > 0:
            w_block = _freq_block_width(freq_tol_hz, drift_tol, accel_tol, cadence_span_s)
            f_c_surv = np.sort(f_cadence_mid[cand_on_idx])
            near = _has_neighbor_within(f_c_surv, f_cadence_mid[off_idx], w_block)
            hdbscan_mask[off_idx[near]] = True

    return {
        'cand_on_mask': cand_on_mask,
        'hdbscan_mask': hdbscan_mask,
        'pre_zero_drift': pre_zero_drift,
        'pre_incomplete_on': pre_incomplete_on,
        'pre_off_match': pre_off_match,
        'stats': {
            'n_total': int(n),
            'n_on': int(is_on.sum()),
            'n_zero_drift': int(pre_zero_drift.sum()),
            'n_incomplete_on': int(pre_incomplete_on.sum()),
            'n_pre_off_veto': int(pre_off_match.sum()),
            'n_cand_on': int(cand_on_mask.sum()),
            'n_to_hdbscan': int(hdbscan_mask.sum()),
        },
    }


def fast_group_off_tracks(off_idx: np.ndarray, f_mid_hz: np.ndarray, t_mid_s: np.ndarray,
                          drift_rate: np.ndarray, freq_tol_hz: float, drift_tol: float,
                          accel_tol: float = 0.0, feature_arrays: Sequence[np.ndarray] | None = None,
                          feature_scales: Sequence[float] | None = None,
                          max_distance: float | None = 2.0, start_track_id: int = 0,
                          anchor_drifts: np.ndarray | None = None, drift_margin: float | None = None,
                          max_dense_block: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """ Group OFF-scan hits into track IDs without running HDBSCAN

    Optionally prunes OFF hits to those whose drift_rate is within drift_margin of at
    least one drift rate in anchor_drifts, then groups nearby detections across scans
    via connected components.

    Args:
        off_idx (np.ndarray): Indexes of the OFF hits in the per-hit arrays
        f_mid_hz (np.ndarray): Midpoint frequency offsets (Hz) of all hits
        t_mid_s (np.ndarray): Midpoint times (s) of all hits
        drift_rate (np.ndarray): Drift rates (Hz/s) of all hits
        freq_tol_hz (float): Frequency matching scale at dt=0 (Hz)
        drift_tol (float): Drift-rate tolerance (Hz/s)
        accel_tol (float): Drift-rate acceleration allowance (Hz/s^2)
        feature_arrays (sequence of np.ndarray): Optional per-hit feature arrays
        feature_scales (sequence of float): Scale divisor for each feature array
        max_distance (float or None): Largest normalized step inside a track (None: each
            frequency block is one track)
        start_track_id (int): First track ID to assign
        anchor_drifts (np.ndarray or None): Drift rates (Hz/s) to keep OFF hits near
        drift_margin (float or None): Drift-rate margin (Hz/s) around anchor_drifts; the
            drift pruning is applied only when both are given
        max_dense_block (int): Largest block handled with a dense distance matrix

    Returns:
        (np.ndarray, np.ndarray): the kept OFF hit indexes (sorted by frequency projected
        to the cadence midpoint) and their track IDs, starting at start_track_id
    """
    if len(off_idx) == 0:
        return np.empty(0, dtype='int64'), np.empty(0, dtype='int64')

    off_idx = np.asarray(off_idx, dtype='int64')
    drift = np.asarray(drift_rate, dtype='float64')

    if anchor_drifts is not None and drift_margin is not None:
        anc = np.sort(np.asarray(anchor_drifts, dtype='float64'))
        if len(anc) == 0:
            return np.empty(0, dtype='int64'), np.empty(0, dtype='int64')
        keep_d = _has_neighbor_within(anc, drift[off_idx], float(drift_margin))
        off_idx = off_idx[keep_d]
        if len(off_idx) == 0:
            return np.empty(0, dtype='int64'), np.empty(0, dtype='int64')

    f_mid = np.asarray(f_mid_hz, dtype='float64')
    t_mid = np.asarray(t_mid_s, dtype='float64')
    feature_arrays = list(feature_arrays or ())
    feature_scales = list(feature_scales or ())

    f_cadence_mid, cadence_span_s = _cadence_project(f_mid, t_mid, drift)
    finite_off = np.isfinite(f_mid[off_idx]) & np.isfinite(t_mid[off_idx]) & np.isfinite(drift[off_idx]) & np.isfinite(f_cadence_mid[off_idx])
    off_idx = off_idx[finite_off]
    if len(off_idx) == 0:
        return np.empty(0, dtype='int64'), np.empty(0, dtype='int64')

    order = np.argsort(f_cadence_mid[off_idx], kind='mergesort')
    sorted_off = off_idx[order]
    w_scale = max(float(max_distance) if max_distance is not None else 2.0, 2.0)
    w_block = _freq_block_width(freq_tol_hz, drift_tol, accel_tol, cadence_span_s, scale=w_scale, min_scale=5.0)
    splits = np.flatnonzero(np.diff(f_cadence_mid[sorted_off]) > w_block) + 1

    tid_map = np.empty(len(sorted_off), dtype='int64')
    next_tid = int(start_track_id)
    pos_cursor = 0
    for blk in np.split(sorted_off, splits):
        m = len(blk)
        if m == 1 or max_distance is None:
            if m == 1:
                tid_map[pos_cursor] = next_tid
                next_tid += 1
            else:
                tid_map[pos_cursor:pos_cursor + m] = next_tid
                next_tid += 1
        elif m <= max_dense_block:
            blk_feats = [arr[blk] for arr in feature_arrays]
            D = pairwise_track_distance(
                f_mid[blk], t_mid[blk], drift[blk],
                freq_tol_hz=freq_tol_hz, drift_tol=drift_tol, accel_tol=accel_tol,
                feature_arrays=blk_feats, feature_scales=feature_scales,
            )
            n_comp, comp = connected_components(D <= float(max_distance), directed=False)
            tid_map[pos_cursor:pos_cursor + m] = comp + next_tid
            next_tid += int(n_comp)
        else:
            X_blk = _build_euclidean_block(
                f_cadence_mid[blk], drift[blk], blk,
                cadence_span_s, freq_tol_hz, drift_tol, accel_tol,
                feature_arrays, feature_scales,
            )
            adj = _radius_adjacency(X_blk, float(max_distance))
            n_comp, comp = connected_components(adj, directed=False)
            tid_map[pos_cursor:pos_cursor + m] = comp + next_tid
            next_tid += int(n_comp)
        pos_cursor += m

    return sorted_off, tid_map


def cluster_track_properties_hdbscan(feature_matrix: np.ndarray, min_cluster_size: int = 3,
                                     epsilon: float = 1.0, max_distance: float | None = 2.0,
                                     anchor_mask: np.ndarray | None = None) -> np.ndarray:
    """ Non-local HDBSCAN clustering of tracks in normalized signal-property space

    Args:
        feature_matrix (np.ndarray): (M, D) array of normalized track properties
        min_cluster_size (int): Minimum cluster size (clamped >= 2 for HDBSCAN)
        epsilon (float): HDBSCAN cluster_selection_epsilon
        max_distance (float or None): Maximum Euclidean radius-graph step within a cluster
        anchor_mask (np.ndarray or None): Optional (M,) bool mask of candidate ON tracks;
            when set (and max_distance is not None), only tracks within
            max(3 * max_distance, 5) of an anchor are clustered.

    Returns:
        labels (np.ndarray): (M,) int64 array of property cluster IDs (-1 for noise/missing)
    """
    M = len(feature_matrix)
    labels = np.full(M, -1, dtype='int64')
    if M == 0 or feature_matrix.ndim != 2 or feature_matrix.shape[1] == 0:
        return labels

    eff_min_cluster = max(int(min_cluster_size), 2)
    valid = np.all(np.isfinite(feature_matrix), axis=1)
    if anchor_mask is not None:
        anc_valid = valid & np.asarray(anchor_mask, dtype=bool)
        if not anc_valid.any():
            return labels
        if max_distance is not None:
            valid_idx = np.flatnonzero(valid)
            X_all = np.asarray(feature_matrix[valid_idx], dtype='float64')
            X_anc = np.asarray(feature_matrix[anc_valid], dtype='float64')
            dists, _ = cKDTree(X_anc).query(X_all)
            prune_radius = max(3.0 * float(max_distance), 5.0)
            keep_valid = dists <= prune_radius
            valid = np.zeros(M, dtype=bool)
            valid[valid_idx[keep_valid]] = True

    n_valid = int(valid.sum())
    if n_valid < eff_min_cluster:
        return labels

    X = np.asarray(feature_matrix[valid], dtype='float64')
    raw = _hdbscan_labels(
        X,
        metric='euclidean',
        min_cluster_size=eff_min_cluster,
        min_samples=min(eff_min_cluster, n_valid),
        cluster_selection_epsilon=float(epsilon),
        allow_single_cluster=True,
    )
    adjacency = None if max_distance is None else _radius_adjacency(X, max_distance)
    labels[valid] = _split_clusters(raw, adjacency, eff_min_cluster)
    return labels
