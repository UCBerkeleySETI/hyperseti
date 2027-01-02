"""Post-search component grouping, Stokes-I morphology classification, and RFI source ID.

Stage 2 operates purely on the stitched observation hit table (CPU only, no raw data or
GPU required) and adds non-destructive annotation columns:

1. ``group_components()`` links hits belonging to one physical emitter into a shared
   ``component_id``:
   - Cross-gulp stitching of collapsed frequency combs (Stage 1) that share ``beam_idx``,
     drift rate (within ``drift_tol``), compatible comb spacing, and contiguous frequency
     ranges (within ``comb_gap_mhz``).
   - Sparse same-drift multi-tone grouping (within ``sparse_gap_khz``), capturing residual
     carrier + telemetry sidebands (e.g. Voyager 1 at ±22.5 kHz) and M-FSK pairs/quads.
2. ``classify_signals()`` assigns a physics-only Stokes-I morphology label
   (``signal_class``) per component from observable spectral and temporal features
   (comb periodicity, tooth amplitude CV, sideband symmetry, tone count, spectral extent,
   and drift-path spectral kurtosis).
3. ``identify_rfi_sources()`` matches each component against one or more YAML/CSV known-carrier
   catalogs (bundled ``satellites`` / ``spacecraft`` / ``general`` or user-provided files) using
   multi-attribute physical matching (frequency overlap + morphology + spacing + drift
   regime + SK) so steady narrowband technosignatures inside RFI bands are not falsely tagged.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ...observation.telescopes import applies_mask, extract_tel_ids
from ...utils.log import get_logger
from ...utils.stats import resolve_sk_column

logger = get_logger('hyperseti.classify')

if TYPE_CHECKING:
    from collections.abc import Callable

CATALOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'catalogs')

SIGNAL_CLASSES: tuple[str, ...] = (
    'CW_TONE',
    'IMPULSIVE_NARROWBAND',
    'CARRIER_SIDEBANDS',
    'M_FSK',
    'PRN_CDMA_COMB',
    'CLOCK_COMB',
    'FDMA_MULTICARRIER',
    'TDMA_BURST',
    'WIDEBAND_CONTINUUM',
    'UNKNOWN',
)

CLASSIFICATION_COLUMNS: tuple[str, ...] = (
    'component_id',
    'component_n_hits',
    'component_n_tones',
    'component_f_min',
    'component_f_max',
    'component_bw_hz',
    'component_spacing_hz',
    'signal_class',
    'rfi_source',
    'rfi_category',
    'rfi_source_confidence',
)


def _as_float_list(val) -> list[float]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [float(v) for v in val if v is not None]
    return [float(val)]


def _as_str_list(val) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(v) for v in val if v is not None]
    return [str(val)]


def load_catalog(catalog: dict | str | os.PathLike | list | tuple) -> list[dict]:
    """Load one or more known-carrier catalogs from dicts, bundled names, or YAML/CSV paths.

    Args:
        catalog (dict, str, PathLike, or list): A catalog dict, bundled catalog name in
            ``hyperseti/processing/classification/catalogs/`` (e.g. ``'satellites'``,
            ``'spacecraft'``, ``'general'``), a path to
            a YAML or CSV file, or a list/tuple of any of these.

    Returns:
        list[dict]: Normalized list of catalog dicts, each with ``'name'``,
        ``'telescope'``, and ``'sources'``.

    Raises:
        FileNotFoundError: If a catalog name or path cannot be found.
        ValueError: If a catalog has an invalid structure.
    """
    if catalog is None:
        return []
    if isinstance(catalog, (list, tuple)):
        out: list[dict] = []
        for item in catalog:
            out.extend(load_catalog(item))
        return out
    if isinstance(catalog, dict):
        if 'sources' not in catalog:
            raise ValueError("Catalog dict must contain a 'sources' list")
        return [catalog]

    path = os.fspath(catalog)
    if not os.path.isfile(path):   # a directory named e.g. 'satellites' must not hide the bundled catalog
        cand = os.path.join(CATALOGS_DIR, path if path.endswith('.yaml') else path + '.yaml')
        if os.path.isfile(cand):
            path = cand
        else:
            bundled = sorted(f[:-5] for f in os.listdir(CATALOGS_DIR) if f.endswith('.yaml'))
            raise FileNotFoundError(f"Carrier catalog '{catalog}' not found (bundled: {bundled})")

    ext = Path(path).suffix.lower()
    if ext == '.csv':
        df = pd.read_csv(path)
        sources = []
        for _, row in df.iterrows():
            entry = {k: (None if pd.isna(v) else v) for k, v in row.items()}
            if isinstance(entry.get('morphology'), str):
                entry['morphology'] = [s.strip() for s in entry['morphology'].split('|') if s.strip()]
            if isinstance(entry.get('comb_spacing_hz'), str):
                entry['comb_spacing_hz'] = [float(s.strip()) for s in entry['comb_spacing_hz'].split('|') if s.strip()]
            if isinstance(entry.get('subcarrier_hz'), str):
                entry['subcarrier_hz'] = [float(s.strip()) for s in entry['subcarrier_hz'].split('|') if s.strip()]
            sources.append(entry)
        return [{'name': Path(path).stem, 'telescope': None, 'sources': sources}]

    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or 'sources' not in data:
        raise ValueError(f"Catalog file '{path}' must be a YAML mapping with a 'sources' list")
    return [data]


# _link_neighbours compares up to this many pairs of hits at once
LINK_PAIRS = 1 << 22


def _spacings_compatible(s1: np.ndarray, s2: np.ndarray, tol_hz: float = 15.0) -> np.ndarray:
    """True where two comb spacings match directly or via a simple 2x/3x harmonic ratio, or one is unknown."""
    s1, s2 = np.asarray(s1, dtype='float64'), np.asarray(s2, dtype='float64')
    lo, hi = np.minimum(s1, s2), np.maximum(s1, s2)
    with np.errstate(divide='ignore', invalid='ignore'):
        nearest = np.round(hi / lo)
        harmonic = (lo > 0) & ((nearest == 2) | (nearest == 3)) & (np.abs(hi - nearest * lo) <= nearest * tol_hz)
        return ~(np.isfinite(s1) & np.isfinite(s2)) | (np.abs(s1 - s2) <= tol_hz) | harmonic


def _link_neighbours(label: np.ndarray, idx: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_gap: float,
                     is_linked: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Join the components of hits that lie close in frequency and satisfy a condition.

    Args:
        label (np.ndarray): Component of every hit, any integers from 0 to ``len(label) - 1``.
        idx (np.ndarray): Hits to compare with each other.
        lo (np.ndarray): Lowest frequency of every hit.
        hi (np.ndarray): Highest frequency of every hit.
        max_gap (float): Largest gap between the end of one hit and the start of the next, in units of ``lo``.
        is_linked (Callable): Condition, called with two arrays of hits; returns a boolean for each pair.

    Returns:
        np.ndarray: New component of every hit.
    """
    if len(idx) < 2:
        return label
    idx = idx[np.argsort(lo[idx], kind='stable')]
    lo_s, hi_s = lo[idx], hi[idx]
    # Hit p is compared with hits p + 1 .. stop[p] - 1. The margin covers rounding; the gap is checked again below
    first = np.arange(len(idx)) + 1
    n_near = np.maximum(np.searchsorted(lo_s, hi_s + max_gap + 1e-9, side='right') - first, 0)
    total = np.cumsum(n_near)
    start = 0
    while start < len(idx):
        done = total[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(total, done + LINK_PAIRS, side='right')))
        n = n_near[start:stop]
        p = np.repeat(np.arange(start, stop), n)
        q = np.arange(len(p)) + np.repeat(first[start:stop] - (np.cumsum(n) - n), n)
        start = stop
        near = lo_s[q] - hi_s[p] <= max_gap
        a, b = idx[p[near]], idx[q[near]]
        linked = is_linked(a, b)
        a, b = label[a[linked]], label[b[linked]]
        new = a != b                        # most pairs are in one component already
        if new.any():
            a, b = a[new], b[new]
            graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(label), len(label)))
            label = connected_components(graph, directed=False)[1][label]
    return label


def group_components(
    hits: pd.DataFrame,
    drift_tol: float = 0.05,
    comb_gap_mhz: float = 1.0,
    sparse_gap_khz: float = 50.0,
    spacing_tol_hz: float = 15.0,
) -> pd.DataFrame:
    """Group hits from one physical emitter into components (``component_id``).

    Within each beam, links:

    * **Cross-gulp comb segments** (``comb_n_teeth > 1`` within ``comb_gap_mhz``)
      sharing drift rate within ``max(drift_tol, 0.08 * max(|d_i|, |d_j|))`` and
      compatible ``comb_spacing_hz``. Surviving single hits (``comb_n_teeth == 1``)
      are never merged into a comb component so exempted signals remain separate.
    * **Sparse multi-tone signals** (``comb_n_teeth == 1``) sharing drift rate within
      ``drift_tol`` and separated by at most ``sparse_gap_khz`` kHz (such as a carrier
      with ±22.5 kHz telemetry sidebands or M-FSK tones).

    Args:
        hits (pd.DataFrame): Hit table with ``f_start`` (MHz) and ``drift_rate`` (Hz/s).
        drift_tol (float): Base drift-rate tolerance in Hz/s for grouping (default 0.05).
        comb_gap_mhz (float): Maximum frequency gap (MHz) between adjacent comb segments
            to stitch across gulp / coarse-channel boundaries (default 1.0).
        sparse_gap_khz (float): Maximum frequency separation (kHz) between sparse
            same-drift tones to link into one component (default 50.0).
        spacing_tol_hz (float): Frequency-spacing tolerance (Hz) when stitching periodic
            combs across gulps (default 15.0).

    Returns:
        pd.DataFrame: Copy of ``hits`` with ``component_id``, ``component_n_hits``,
        ``component_n_tones``, ``component_f_min``, ``component_f_max``, and
        ``component_bw_hz`` added.
    """
    out = hits.copy()
    n = len(out)
    if n == 0:
        out['component_id'] = pd.Series([], dtype='int32')
        out['component_n_hits'] = pd.Series([], dtype='int32')
        out['component_n_tones'] = pd.Series([], dtype='int32')
        out['component_f_min'] = pd.Series([], dtype='float64')
        out['component_f_max'] = pd.Series([], dtype='float64')
        out['component_bw_hz'] = pd.Series([], dtype='float64')
        return out

    f_start = out['f_start'].to_numpy(dtype='float64')
    drift = out['drift_rate'].to_numpy(dtype='float64')
    beam = out['beam_idx'].to_numpy(dtype='int64') if 'beam_idx' in out.columns else np.zeros(n, dtype='int64')
    n_teeth = (
        np.maximum(out['comb_n_teeth'].fillna(1).to_numpy(dtype='int64'), 1)
        if 'comb_n_teeth' in out.columns
        else np.ones(n, dtype='int64')
    )
    f_lo = (
        np.where(np.isnan(out['comb_f_min'].to_numpy(dtype='float64')), f_start, out['comb_f_min'].to_numpy(dtype='float64'))
        if 'comb_f_min' in out.columns
        else f_start.copy()
    )
    f_hi = (
        np.where(np.isnan(out['comb_f_max'].to_numpy(dtype='float64')), f_start, out['comb_f_max'].to_numpy(dtype='float64'))
        if 'comb_f_max' in out.columns
        else f_start.copy()
    )
    # Normalize span order in case f_min > f_max
    span_lo = np.minimum(f_lo, f_hi)
    span_hi = np.maximum(f_lo, f_hi)
    spacing = (
        out['comb_spacing_hz'].to_numpy(dtype='float64')
        if 'comb_spacing_hz' in out.columns
        else np.full(n, np.nan, dtype='float64')
    )

    label = np.arange(n)
    dtol_f = float(drift_tol)

    def same_comb(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        tol = np.maximum(dtol_f, 0.08 * np.maximum(np.abs(drift[i]), np.abs(drift[j])))
        return ((np.abs(drift[i] - drift[j]) <= tol)
                & _spacings_compatible(spacing[i], spacing[j], tol_hz=spacing_tol_hz))

    def same_drift(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return np.abs(drift[i] - drift[j]) <= dtol_f

    # Never absorb a surviving single hit (e.g. an off-lattice / steady ETI
    # exempted by Stage 1) into a collapsed comb component, so comb hits and
    # single hits are linked independently with their own frequency gaps.
    is_comb = n_teeth > 1
    for b_val in np.unique(beam):
        in_beam = beam == b_val
        label = _link_neighbours(label, np.flatnonzero(in_beam & is_comb), span_lo, span_hi,
                                 float(comb_gap_mhz), same_comb)
        label = _link_neighbours(label, np.flatnonzero(in_beam & ~is_comb), span_lo, span_hi,
                                 float(sparse_gap_khz) / 1e3, same_drift)

    # Number components 0..K-1 by descending max S/N, then lowest frequency, then first row
    snr_arr = out['snr'].to_numpy(dtype='float64') if 'snr' in out.columns else np.zeros(n, dtype='float64')
    order = np.argsort(label, kind='stable')
    starts = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
    c_snr = np.fmax.reduceat(snr_arr[order], starts)
    c_fmin = np.minimum.reduceat(span_lo[order], starts)
    c_fmax = np.maximum.reduceat(span_hi[order], starts)
    c_tones = np.add.reduceat(n_teeth[order], starts)
    c_hits = np.diff(np.r_[starts, n])
    rank = np.empty(len(starts), dtype='int64')
    rank[np.lexsort((order[starts], c_fmin, -c_snr))] = np.arange(len(starts))
    of_hit = np.empty(n, dtype='int64')     # index into the c_ arrays
    of_hit[order] = np.repeat(np.arange(len(starts)), c_hits)

    comp_id = rank[of_hit].astype('int32')
    comp_n_hits = c_hits[of_hit].astype('int32')
    comp_n_tones = c_tones[of_hit].astype('int32')
    comp_f_min, comp_f_max = c_fmin[of_hit], c_fmax[of_hit]
    comp_bw_hz = np.abs(comp_f_max - comp_f_min) * 1e6

    out['component_id'] = comp_id
    out['component_n_hits'] = comp_n_hits
    out['component_n_tones'] = comp_n_tones
    out['component_f_min'] = comp_f_min
    out['component_f_max'] = comp_f_max
    out['component_bw_hz'] = comp_bw_hz
    return out


def _detect_symmetric_sidebands(freqs_hz: np.ndarray, snrs: np.ndarray) -> tuple[bool, float]:
    """Check if the brightest tone is a central carrier with at least one symmetric sideband pair.

    Returns ``(is_carrier_sidebands, subcarrier_hz)``.
    """
    if len(freqs_hz) < 3:
        return False, float('nan')
    order = np.argsort(-snrs)
    if snrs[order[0]] < 2.0 * snrs[order[1]]:
        return False, float('nan')
    f_c = float(freqs_hz[order[0]])
    offsets = freqs_hz[order[1:]] - f_c
    pos = np.sort(offsets[offsets > 0])
    neg = np.sort(-offsets[offsets < 0])
    if len(pos) == 0 or len(neg) == 0:
        return False, float('nan')
    # Check if the strongest/nearest positive and negative sidebands form a symmetric pair
    best_pair_hz = float('nan')
    for p in pos:
        tol = max(1000.0, 0.15 * p)
        diffs = np.abs(neg - p)
        j = int(np.argmin(diffs))
        if diffs[j] <= tol:
            best_pair_hz = 0.5 * (float(p) + float(neg[j]))
            return True, best_pair_hz
    return False, float('nan')


def _detect_mfsk(freqs_hz: np.ndarray, snrs: np.ndarray) -> tuple[bool, float]:
    """Check if a small sparse tone group matches M-FSK (equal-power tones, uniform spacing for M>=3)."""
    m = len(freqs_hz)
    if not (2 <= m <= 8):
        return False, float('nan')
    s_sorted = np.sort(snrs)[::-1]
    if s_sorted[0] >= 2.0 * s_sorted[1]:
        return False, float('nan')
    snr_cv = float(np.std(snrs) / (np.mean(snrs) + 1e-9))
    if snr_cv > 0.35:
        return False, float('nan')
    f_sorted = np.sort(freqs_hz)
    diffs = np.diff(f_sorted)
    if np.any(diffs <= 0):
        return False, float('nan')
    med_sp = float(np.median(diffs))
    if m == 2:
        return True, med_sp
    # For M >= 3 (e.g. 4-FSK, 8-FSK), require roughly uniform tone spacing
    if float(np.std(diffs) / (np.mean(diffs) + 1e-9)) <= 0.20:
        return True, med_sp
    return False, float('nan')


def classify_signals(hits: pd.DataFrame) -> pd.DataFrame:
    """Assign physics-based Stokes-I morphology labels (``signal_class``) per component.

    Runs ``group_components()`` first if ``component_id`` is not already present.

    Args:
        hits (pd.DataFrame): Hit table (optionally already grouped by ``group_components``).

    Returns:
        pd.DataFrame: Copy of ``hits`` with ``signal_class`` (str) and
        ``component_spacing_hz`` (float32, fundamental comb or subcarrier/FSK spacing in
        Hz, ``NaN`` when not applicable) added.
    """
    out = hits.copy() if 'component_id' in hits.columns else group_components(hits)
    n = len(out)
    if n == 0:
        out['component_spacing_hz'] = pd.Series([], dtype='float32')
        out['signal_class'] = pd.Series([], dtype='object')
        return out

    comp_ids = out['component_id'].to_numpy(dtype='int64')
    f_hz = out['f_start'].to_numpy(dtype='float64') * 1e6
    snrs = out['snr'].to_numpy(dtype='float64') if 'snr' in out.columns else np.ones(n, dtype='float64')
    drifts = out['drift_rate'].to_numpy(dtype='float64')
    n_teeth = (
        np.maximum(out['comb_n_teeth'].fillna(1).to_numpy(dtype='int64'), 1)
        if 'comb_n_teeth' in out.columns
        else np.ones(n, dtype='int64')
    )
    ext_hz = (
        out['signal_extent'].to_numpy(dtype='float64')
        if 'signal_extent' in out.columns
        else np.full(n, np.nan, dtype='float64')
    )
    sk_col = resolve_sk_column(out)
    sk_arr = out[sk_col].to_numpy(dtype='float64') if sk_col is not None else np.full(n, np.nan, dtype='float64')

    sp_arr = (
        out['comb_spacing_hz'].to_numpy(dtype='float64')
        if 'comb_spacing_hz' in out.columns
        else np.full(n, np.nan, dtype='float64')
    )
    acf_arr = (
        out['comb_acf_r'].to_numpy(dtype='float64')
        if 'comb_acf_r' in out.columns
        else np.full(n, np.nan, dtype='float64')
    )
    cv_arr = (
        out['comb_peak_cv'].to_numpy(dtype='float64')
        if 'comb_peak_cv' in out.columns
        else np.full(n, np.nan, dtype='float64')
    )
    if 'duration' in out.columns and 'n_integration' in out.columns:
        dt_arr = out['duration'].to_numpy(dtype='float64') / np.maximum(
            out['n_integration'].to_numpy(dtype='float64'), 1.0
        )
    else:
        dt_arr = np.full(n, 18.25, dtype='float64')

    classes = np.full(n, 'UNKNOWN', dtype=object)
    comp_spacing = np.full(n, np.nan, dtype='float32')

    # Group indices by component_id
    order = np.argsort(comp_ids, kind='stable')
    sorted_ids = comp_ids[order]
    splits = np.flatnonzero(np.diff(sorted_ids)) + 1
    groups = np.split(order, splits)

    for grp in groups:
        n_rows = len(grp)
        tot_tones = int(np.sum(n_teeth[grp]))
        has_comb = bool(np.any(n_teeth[grp] > 1))
        dr_med = float(np.median(drifts[grp]))
        dt_med = float(np.nanmedian(dt_arr[grp]))
        smear_hz = abs(dr_med) * dt_med

        sk_valid = sk_arr[grp][np.isfinite(sk_arr[grp])]
        med_sk = float(np.median(sk_valid)) if len(sk_valid) > 0 else float('nan')

        ext_valid = ext_hz[grp][np.isfinite(ext_hz[grp])]
        med_ext = float(np.median(ext_valid)) if len(ext_valid) > 0 else 0.0

        sp_valid = sp_arr[grp][np.isfinite(sp_arr[grp])]
        spacing_hz = float(np.median(sp_valid)) if len(sp_valid) > 0 else float('nan')

        acf_valid = acf_arr[grp][np.isfinite(acf_arr[grp])]
        max_acf = float(np.max(acf_valid)) if len(acf_valid) > 0 else float('nan')

        cv_valid = cv_arr[grp][np.isfinite(cv_arr[grp])]
        med_cv = float(np.median(cv_valid)) if len(cv_valid) > 0 else float('nan')

        broadband_thresh = max(200.0, 6.0 * smear_hz)
        continuum_thresh = max(500.0, 10.0 * smear_hz)

        label = 'UNKNOWN'
        c_space = spacing_hz

        if has_comb or tot_tones >= 6:
            is_per = np.isfinite(spacing_hz) and (not np.isfinite(max_acf) or max_acf >= 0.12)
            if is_per:
                if np.isfinite(med_cv) and med_cv < 0.35 and (not np.isfinite(med_sk) or med_sk < 5.0):
                    label = 'CLOCK_COMB'
                elif abs(dr_med) < 0.05 and med_ext < 50.0 and np.isfinite(med_sk) and med_sk >= 10.0:
                    # Geostationary narrowband bursty multi-carrier / TDMA channel raster
                    label = 'FDMA_MULTICARRIER'
                else:
                    label = 'PRN_CDMA_COMB'
            else:
                label = 'FDMA_MULTICARRIER'
        elif n_rows >= 2:
            is_csb, sub_hz = _detect_symmetric_sidebands(f_hz[grp], snrs[grp])
            if is_csb:
                label = 'CARRIER_SIDEBANDS'
                c_space = sub_hz
            else:
                is_fsk, fsk_hz = _detect_mfsk(f_hz[grp], snrs[grp])
                if is_fsk and med_ext <= max(150.0, 5.0 * smear_hz) and (not np.isfinite(med_sk) or med_sk < 15.0):
                    label = 'M_FSK'
                    c_space = fsk_hz
                elif np.isfinite(med_sk) and med_sk >= 15.0 and med_ext >= broadband_thresh:
                    label = 'TDMA_BURST'
                else:
                    label = 'FDMA_MULTICARRIER' if n_rows >= 4 else 'UNKNOWN'
        else:
            # Single-hit component
            if np.isfinite(med_sk) and med_sk >= 15.0:
                label = 'TDMA_BURST' if med_ext >= broadband_thresh else 'IMPULSIVE_NARROWBAND'
            elif med_ext >= continuum_thresh:
                label = 'WIDEBAND_CONTINUUM'
            else:
                label = 'CW_TONE'

        classes[grp] = label
        if np.isfinite(c_space):
            comp_spacing[grp] = np.float32(c_space)

    out['component_spacing_hz'] = comp_spacing
    out['signal_class'] = classes
    return out


def identify_rfi_sources(
    hits: pd.DataFrame,
    catalogs: dict | str | os.PathLike | list | tuple = 'satellites',
    telescope: str | int | None = None,
) -> pd.DataFrame:
    """Match grouped & classified components against known-carrier RFI catalogs.

    Each catalog entry requires frequency-range overlap plus agreement on every physical
    constraint present on the entry (``morphology``, ``comb_spacing_hz``, ``subcarrier_hz``,
    ``drift_abs_min``/``drift_abs_max``, ``sk_min``/``sk_max``). Components that do not
    satisfy any catalog entry receive ``rfi_source = ''``, ``rfi_category = ''``, and
    ``rfi_source_confidence = 0.0``.

    Args:
        hits (pd.DataFrame): Classified hit table (runs ``classify_signals()`` first if
            ``signal_class`` or ``component_id`` is missing).
        catalogs (dict, str, PathLike, or list): Catalog specification(s) accepted by
            ``load_catalog()`` (default ``'satellites'``).
        telescope (str or int, optional): Observing telescope name or sigproc ID. If
            ``None``, inferred from ``hits['telescope_id']`` when present.

    Returns:
        pd.DataFrame: Copy of ``hits`` with ``rfi_source`` (str), ``rfi_category`` (str),
        and ``rfi_source_confidence`` (float32) added.
    """
    out = hits.copy() if ('component_id' in hits.columns and 'signal_class' in hits.columns) else classify_signals(hits)
    n = len(out)
    if n == 0:
        out['rfi_source'] = pd.Series([], dtype='object')
        out['rfi_category'] = pd.Series([], dtype='object')
        out['rfi_source_confidence'] = pd.Series([], dtype='float32')
        return out

    loaded = load_catalog(catalogs)
    tel_ids_arr, tel_valid, _ = extract_tel_ids(out, telescope, n)

    comp_ids = out['component_id'].to_numpy(dtype='int64')
    f_min_arr = out['component_f_min'].to_numpy(dtype='float64')
    f_max_arr = out['component_f_max'].to_numpy(dtype='float64')
    cls_arr = out['signal_class'].to_numpy()
    sp_arr = out['component_spacing_hz'].to_numpy(dtype='float64')
    dr_arr = out['drift_rate'].to_numpy(dtype='float64')
    sk_col = resolve_sk_column(out)
    sk_arr = out[sk_col].to_numpy(dtype='float64') if sk_col is not None else np.full(n, np.nan, dtype='float64')

    # Flatten catalog entries with their effective telescope scope
    entries: list[tuple[dict, np.ndarray]] = []
    for cat in loaded:
        cat_tel = cat.get('telescope')
        cat_mask = applies_mask(cat_tel, tel_ids_arr, tel_valid, n)
        if not cat_mask.any():
            continue
        for src in cat.get('sources') or []:
            src_tel = src.get('telescope')
            if src_tel is None:
                src_tel = cat_tel
            mask = cat_mask if src_tel == cat_tel else applies_mask(src_tel, tel_ids_arr, tel_valid, n)
            if mask.any():
                entries.append((src, mask))

    rfi_src = np.full(n, '', dtype=object)
    rfi_cat = np.full(n, '', dtype=object)
    rfi_conf = np.zeros(n, dtype='float32')

    if not entries:
        out['rfi_source'] = rfi_src
        out['rfi_category'] = rfi_cat
        out['rfi_source_confidence'] = rfi_conf
        return out

    order = np.argsort(comp_ids, kind='stable')
    sorted_ids = comp_ids[order]
    splits = np.flatnonzero(np.diff(sorted_ids)) + 1
    groups = np.split(order, splits)

    for grp in groups:
        rep = int(grp[0])
        c_flo = float(f_min_arr[rep])
        c_fhi = float(f_max_arr[rep])
        c_cls = str(cls_arr[rep])
        c_sp = float(sp_arr[rep])
        c_dr_abs = float(np.median(np.abs(dr_arr[grp])))
        sk_v = sk_arr[grp][np.isfinite(sk_arr[grp])]
        c_sk = float(np.median(sk_v)) if len(sk_v) > 0 else float('nan')

        best_key = (-1.0, -1, 0.0)
        best_match: tuple[str, str, float] | None = None

        for src, mask in entries:
            if not mask[rep]:
                continue
            e_lo = float(src['f_lo_mhz'])
            e_hi = float(src['f_hi_mhz'])
            # Hard requirement 1: frequency overlap
            if c_fhi < e_lo or c_flo > e_hi:
                continue

            matched_weight = 0.30  # frequency overlap base weight
            total_weight = 0.30
            n_nonfreq_matched = 0

            # Constraint: morphology
            morphs = _as_str_list(src.get('morphology'))
            if morphs:
                total_weight += 0.30
                if c_cls not in morphs:
                    continue
                matched_weight += 0.30
                n_nonfreq_matched += 1

            # Constraint: comb spacing (exact match = full weight; integer harmonic multiple = reduced weight
            # so a direct fundamental match like GPS 1000 Hz always beats a harmonic of Galileo 250 Hz)
            target_sp = _as_float_list(src.get('comb_spacing_hz'))
            if target_sp:
                tol_sp = float(src.get('spacing_tol_hz', 10.0))
                req_sp = bool(src.get('require_spacing', True))
                total_weight += 0.25
                if np.isfinite(c_sp):
                    if any(abs(c_sp - t) <= tol_sp for t in target_sp):
                        matched_weight += 0.25
                        n_nonfreq_matched += 1
                    elif any(
                        t > 0
                        and (k := round(c_sp / t)) >= 2
                        and k <= 12
                        # The tolerance grows with k, but stays well below half of t: if not, the
                        # harmonics of a small t (GPS L2C: 50 Hz) would cover every spacing
                        and abs(c_sp - k * t) <= min(25.0, k * tol_sp, 0.1 * t)
                        for t in target_sp
                    ):
                        matched_weight += 0.15
                        n_nonfreq_matched += 1
                    else:
                        continue  # Explicitly conflicting finite spacing -> reject!
                elif req_sp:
                    continue

            # Constraint: subcarrier spacing (for CARRIER_SIDEBANDS)
            sub_targets = _as_float_list(src.get('subcarrier_hz'))
            if sub_targets:
                tol_sub = float(src.get('subcarrier_tol_hz', 500.0))
                total_weight += 0.25
                if c_cls == 'CARRIER_SIDEBANDS' and np.isfinite(c_sp):
                    if any(abs(c_sp - t) <= tol_sub for t in sub_targets):
                        matched_weight += 0.25
                        n_nonfreq_matched += 1
                    else:
                        continue
                elif c_cls == 'CARRIER_SIDEBANDS':
                    continue

            # Constraint: drift rate bounds
            d_min = src.get('drift_abs_min')
            d_max = src.get('drift_abs_max')
            if d_min is not None or d_max is not None:
                total_weight += 0.15
                if d_min is not None and c_dr_abs < float(d_min):
                    continue
                if d_max is not None and c_dr_abs > float(d_max):
                    continue
                matched_weight += 0.15
                n_nonfreq_matched += 1

            # Constraint: SK bounds
            sk_min = src.get('sk_min')
            sk_max = src.get('sk_max')
            if sk_min is not None or sk_max is not None:
                total_weight += 0.10
                if not np.isfinite(c_sk):
                    continue
                if sk_min is not None and c_sk < float(sk_min):
                    continue
                if sk_max is not None and c_sk > float(sk_max):
                    continue
                matched_weight += 0.10
                n_nonfreq_matched += 1

            conf = float(min(1.0, matched_weight / total_weight))
            # Band-only entry (no physical constraints at all) capped at low confidence (0.30)
            if n_nonfreq_matched == 0:
                conf = min(conf, 0.30)
            # Rank by (confidence, non-frequency matches, narrower band width)
            rank_key = (round(conf, 4), n_nonfreq_matched, -(e_hi - e_lo))
            if rank_key > best_key:
                best_key = rank_key
                best_match = (str(src['id']), str(src.get('category', '')), conf)

        if best_match is not None:
            rfi_src[grp] = best_match[0]
            rfi_cat[grp] = best_match[1]
            rfi_conf[grp] = np.float32(best_match[2])

    out['rfi_source'] = rfi_src
    out['rfi_category'] = rfi_cat
    out['rfi_source_confidence'] = rfi_conf
    n_id = int((rfi_src != '').sum())
    logger.info(f"identify_rfi_sources: identified {n_id}/{n} hits across {len(groups)} components")
    return out


def classify_hits(
    hits: pd.DataFrame,
    catalogs: dict | str | os.PathLike | list | tuple | None = 'satellites',
    telescope: str | int | None = None,
    drift_tol: float = 0.05,
    comb_gap_mhz: float = 1.0,
    sparse_gap_khz: float = 50.0,
    spacing_tol_hz: float = 15.0,
) -> pd.DataFrame:
    """Run full Stage 2 pipeline: component grouping, morphology classification, and RFI ID.

    Args:
        hits (pd.DataFrame): Observation hit table.
        catalogs (dict, str, PathLike, list, or None): Carrier catalog(s) for
            ``identify_rfi_sources()``. Pass ``None`` or ``[]`` to skip RFI source matching
            (still adds empty ``rfi_source``, ``rfi_category``, ``rfi_source_confidence``).
        telescope (str or int, optional): Observing telescope name or sigproc ID.
        drift_tol (float): Drift-rate tolerance (Hz/s) for component grouping.
        comb_gap_mhz (float): Max frequency gap (MHz) for cross-gulp comb stitching.
        sparse_gap_khz (float): Max frequency separation (kHz) for sparse multi-tone groups.
        spacing_tol_hz (float): Spacing tolerance (Hz) for cross-gulp comb stitching.

    Returns:
        pd.DataFrame: Copy of ``hits`` with all ``CLASSIFICATION_COLUMNS`` added.
    """
    grouped = group_components(
        hits,
        drift_tol=drift_tol,
        comb_gap_mhz=comb_gap_mhz,
        sparse_gap_khz=sparse_gap_khz,
        spacing_tol_hz=spacing_tol_hz,
    )
    classified = classify_signals(grouped)
    if catalogs:
        return identify_rfi_sources(classified, catalogs=catalogs, telescope=telescope)
    classified['rfi_source'] = '' if len(classified) > 0 else pd.Series([], dtype='object')
    classified['rfi_category'] = '' if len(classified) > 0 else pd.Series([], dtype='object')
    classified['rfi_source_confidence'] = np.zeros(len(classified), dtype='float32')
    return classified
