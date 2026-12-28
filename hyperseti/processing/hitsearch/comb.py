"""Frequency-comb and dense narrowband multi-carrier RFI detection and blanking.

Standard 1D iterative blanking with ``min_fdistance`` removes at most one hit per
non-maximum-suppression window per iteration. Dense frequency combs (such as 1 kHz GNSS
PRN combs or 100 Hz geostationary combs) contain 3–35 teeth per NMS window, exhausting
the blanking budget while leaving comb bowties that hide weaker crossing signals.

This module implements Stage 1 comb-aware blanking inside ``GulpPipeline``:

1. Identify same-drift hit clusters (``|driftrate_idx diff| <= drift_tol_steps``,
   both within an iteration and across consecutive blanking iterations).
2. Run a 1D FFT autocorrelation on the candidate dedoppler row to detect periodic combs
   and estimate their fundamental tooth spacing (with sub-harmonic checking and
   weighted harmonic refinement).
3. Harvest comb teeth selectively so independent technosignatures at the same drift rate
   are preserved:
   - Periodic combs use a **local-neighbor lattice filter** (zero cumulative phase walk;
     protects off-lattice signals at the same drift rate).
   - Non-periodic dense narrowband packs (e.g. multi-transponder FDMA/BeiDou) use a
     **dual steady-ETI exemption gate** (``ddsk > sk_gate`` or radiometer-normalized
     temporal template projection ``z_mod > z_mod_gate``, active only when the pack itself
     is time-varying with median path SK >= ``min_pack_sk``). A time-varying candidate
     is only a member if it also **belongs** to the pack: candidates are split into
     groups at frequency gaps wider than ``max_pack_gap_hz``, and a group is kept only if
     its members share a time profile (``min_pack_coherence``).
4. Enforce a blanked-pixel fraction budget (``max_blank_frac``) so comb blanking never
   blinds a gulp to crossing signals.
5. Collapse each comb's member hits into one representative hit annotated with summary
   columns (``comb_n_teeth``, ``comb_spacing_hz``, ``comb_acf_r``, ``comb_f_min``,
   ``comb_f_max``, ``comb_bw_hz``, ``comb_tcorr``).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len
from scipy.signal import find_peaks
try:
    from scipy.signal._peak_finding_utils import _select_by_peak_distance as _scipy_select_by_distance
except Exception:  # pragma: no cover - private SciPy fallback
    _scipy_select_by_distance = None

from ...core.data_array import DataArray
from ...utils.drift import drift_offsets, drift_to_shift
from ...utils.extent import get_signal_extents
from ...utils.gpu import array_module, to_numpy
from ...utils.log import get_logger
from ...utils.stats import n_accumulations, sk_offset

logger = get_logger('hyperseti.comb')

# Samples transformed at once by the autocorrelation, which needs about 30 bytes of memory for each
ACF_BATCH_SAMPLES = 1 << 23

if TYPE_CHECKING:
    from collections.abc import Callable

    import cupy as cp
    from ...kernels.signal_extent import SignalExtentMan

COMB_COLUMNS: tuple[str, ...] = (
    'comb_n_teeth',
    'comb_spacing_hz',
    'comb_acf_r',
    'comb_f_min',
    'comb_f_max',
    'comb_bw_hz',
    'comb_tcorr',
    'comb_peak_cv',
)


class CombHarvestResult(NamedTuple):
    """Output of ``harvest_comb_teeth`` for one blanking iteration."""
    tooth_df: pd.DataFrame
    suppressed_indices: list
    rep_updates: dict
    existing_updates: dict
    n_combs: int


def init_comb_columns(hits: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``comb_*`` summary columns exist on ``hits`` with single-hit defaults.

    Single (non-comb) hits — including rows newly concatenated from a later blanking
    iteration — receive ``comb_n_teeth = 1``, ``comb_f_min = comb_f_max = f_start``,
    ``comb_bw_hz = 0.0``, and ``NaN`` for ``comb_spacing_hz``, ``comb_acf_r`` and
    ``comb_tcorr``. Existing non-null values are preserved.

    Args:
        hits (pd.DataFrame): Hit table, modified in place.

    Returns:
        pd.DataFrame: ``hits`` with all ``COMB_COLUMNS`` present and typed.
    """
    n = len(hits)
    cols = hits.columns
    if n == 0 and all(c in cols for c in COMB_COLUMNS):
        return hits

    f_vals = None
    if 'comb_n_teeth' not in cols:
        hits['comb_n_teeth'] = np.ones(n, dtype='int32')
    elif n > 0:
        if hits['comb_n_teeth'].dtype != np.int32:
            hits['comb_n_teeth'] = hits['comb_n_teeth'].fillna(1).astype('int32')
    elif hits['comb_n_teeth'].dtype != np.int32:
        hits['comb_n_teeth'] = hits['comb_n_teeth'].astype('int32')

    for col in ('comb_spacing_hz', 'comb_acf_r', 'comb_tcorr', 'comb_peak_cv'):
        if col not in cols:
            hits[col] = np.full(n, np.nan, dtype='float32')
        elif hits[col].dtype != np.float32:
            hits[col] = hits[col].astype('float32')

    for col in ('comb_f_min', 'comb_f_max'):
        if col not in cols:
            if f_vals is None:
                f_vals = (
                    hits['f_start'].to_numpy(dtype='float64')
                    if ('f_start' in cols and n > 0)
                    else np.empty(0, dtype='float64')
                )
            hits[col] = f_vals.copy() if n > 0 else pd.Series([], dtype='float64')
        elif n > 0:
            cur = hits[col].to_numpy(dtype='float64', copy=False)
            if hits[col].dtype != np.float64 or np.isnan(cur).any():
                if f_vals is None:
                    f_vals = (
                        hits['f_start'].to_numpy(dtype='float64')
                        if 'f_start' in cols
                        else np.empty(0, dtype='float64')
                    )
                hits[col] = np.where(np.isnan(cur), f_vals, cur)
        elif hits[col].dtype != np.float64:
            hits[col] = hits[col].astype('float64')

    if 'comb_bw_hz' not in cols:
        hits['comb_bw_hz'] = np.zeros(n, dtype='float64')
    elif n > 0:
        cur_bw = hits['comb_bw_hz'].to_numpy(dtype='float64', copy=False)
        if hits['comb_bw_hz'].dtype != np.float64 or np.isnan(cur_bw).any():
            hits['comb_bw_hz'] = np.where(np.isnan(cur_bw), 0.0, cur_bw)
    elif hits['comb_bw_hz'].dtype != np.float64:
        hits['comb_bw_hz'] = hits['comb_bw_hz'].astype('float64')
    return hits


def _analyze_comb_acf(
    acf_np: np.ndarray,
    df_hz: float,
    min_acf_r: float = 0.12,
    min_contrast: float = 0.08,
    min_harmonics: int = 2,
) -> dict:
    """Analyze a single unnormalized 1D ACF slice ``acf_np[:max_lag]`` for periodicity."""
    res = {
        'is_periodic': False,
        'acf_r': 0.0,
        'contrast': 0.0,
        'h_count': 0,
        'fund_lag': 0.0,
        'fund_hz': 0.0,
        'main_lobe_ch': 10,
    }
    max_lag = len(acf_np)
    if max_lag < 16:
        return res

    # By Parseval's theorem, acf[0] == dot(x, x), avoiding an extra D2H sync.
    var = float(acf_np[0])
    if not np.isfinite(var) or var <= 1e-6:
        return res
    acf_norm = acf_np / var

    # Main-lobe width: first lag where normalized ACF drops below 0.12
    zc = np.where(acf_norm[1:] < 0.12)[0]
    sl = max(8, int(zc[0]) + 4 if len(zc) else 8)
    res['main_lobe_ch'] = sl
    if sl >= max_lag - 4:
        return res

    tail = acf_norm[sl:]
    pks, _ = find_peaks(tail, prominence=0.04, distance=max(8, sl // 2))
    if len(pks) == 0:
        res['acf_r'] = float(tail.max()) if len(tail) else 0.0
        return res

    pks_abs = pks + sl
    best_lag = int(pks_abs[int(np.argmax(acf_norm[pks_abs]))])
    best_r = float(acf_norm[best_lag])

    # Check if best_lag is a harmonic multiple of a smaller fundamental lag
    fund_lag = float(best_lag)
    for div in (8, 6, 5, 4, 3, 2):
        cand = best_lag / float(div)
        if cand >= sl:
            c_i = int(round(cand))
            w_lo, w_hi = max(sl, c_i - 4), min(max_lag, c_i + 5)
            pk_c = w_lo + int(np.argmax(acf_norm[w_lo:w_hi]))
            if acf_norm[pk_c] >= 0.68 * best_r:
                fund_lag = float(pk_c)
                break

    # Refine fund_lag to sub-channel precision via weighted least squares across harmonics
    h_vals = []
    h_count = 0
    max_k = min(16, max_lag // max(int(fund_lag), 1) + 1)
    for k in range(1, max_k):
        approx = int(round(k * fund_lag))
        w_lo, w_hi = max(sl, approx - 5), min(max_lag, approx + 6)
        if w_hi <= w_lo:
            break
        pk_k = w_lo + int(np.argmax(acf_norm[w_lo:w_hi]))
        if acf_norm[pk_k] >= max(0.08, 0.40 * best_r):
            h_count += 1
            h_vals.append((k, pk_k, float(acf_norm[pk_k])))
    if len(h_vals) >= 2:
        ks = np.array([v[0] for v in h_vals], dtype=np.float64)
        ys = np.array([v[1] for v in h_vals], dtype=np.float64)
        ws = np.array([v[2] for v in h_vals], dtype=np.float64)
        denom = float(np.sum(ws * ks * ks))
        if denom > 0:
            fund_lag = float(np.sum(ws * ks * ys) / denom)

    # On-harmonic vs half-harmonic contrast
    on_h, off_h = [], []
    max_hc = min(8, int(max_lag / max(fund_lag, 1.0)) + 1)
    for k in range(1, max_hc):
        p_on = int(round(k * fund_lag))
        p_off = int(round((k - 0.5) * fund_lag))
        if sl <= p_on < max_lag:
            on_h.append(float(np.max(acf_norm[max(sl, p_on - 2):min(max_lag, p_on + 3)])))
        if sl <= p_off < max_lag:
            off_h.append(float(acf_norm[p_off]))
    contrast = (float(np.mean(on_h)) - float(np.mean(off_h))) if (on_h and off_h) else 0.0

    is_periodic = (best_r >= min_acf_r) and (contrast >= min_contrast) and (h_count >= min_harmonics)
    res.update({
        'is_periodic': bool(is_periodic),
        'acf_r': best_r,
        'contrast': contrast,
        'h_count': int(h_count),
        'fund_lag': fund_lag,
        'fund_hz': fund_lag * abs(float(df_hz)),
    })
    return res


def _detect_comb_period_batch(
    rows: np.ndarray | cp.ndarray,
    df_hz: float,
    max_lag_ch: int = 10000,
    min_acf_r: float = 0.12,
    min_contrast: float = 0.08,
    min_harmonics: int = 2,
) -> list[dict]:
    """Batched version of ``detect_comb_period`` over a 2D array ``(n_rows, n_chan)``."""
    n_rows, n = int(rows.shape[0]), int(rows.shape[1])
    if n_rows == 0:
        return []
    max_lag = min(int(max_lag_ch), n // 2)
    if n < 32 or max_lag < 16:
        return [_analyze_comb_acf(np.empty(0, dtype=np.float64), df_hz) for _ in range(n_rows)]

    xp = array_module(rows)
    # Zero-padding to n + max_lag avoids circular wraparound for all lags < max_lag
    # while keeping nfft ~3.8x smaller than 2**ceil(log2(2*n)) when n > 2**18.
    nfft = int(next_fast_len(n + max_lag, real=True))
    n_batch = max(1, ACF_BATCH_SAMPLES // nfft)
    results = []
    for start in range(0, n_rows, n_batch):
        x = xp.log1p(xp.maximum(rows[start:start + n_batch].astype(xp.float32, copy=False) - 3.0, 0.0))
        x -= xp.mean(x, axis=1, keepdims=True)
        F = xp.fft.rfft(x, n=nfft, axis=1)
        P = F.real * F.real + F.imag * F.imag
        del x, F
        acfs = np.asarray(to_numpy(xp.fft.irfft(P, n=nfft, axis=1)[:, :max_lag]), dtype=np.float64)
        del P
        results += [
            _analyze_comb_acf(
                acf, df_hz,
                min_acf_r=min_acf_r, min_contrast=min_contrast, min_harmonics=min_harmonics,
            )
            for acf in acfs
        ]
    return results


def detect_comb_period(
    row: np.ndarray | cp.ndarray,
    df_hz: float,
    max_lag_ch: int = 10000,
    min_acf_r: float = 0.12,
    min_contrast: float = 0.08,
    min_harmonics: int = 2,
) -> dict:
    """Detect spectral periodicity in a 1D dedoppler row via log-compressed FFT ACF.

    Runs the FFT on whichever backend (CuPy or NumPy) holds ``row``. Compressing positive
    excess via ``log1p(max(row - 3, 0))`` prevents a single bright tone from dominating
    the autocorrelation. After finding the strongest ACF peak outside the main lobe,
    checks integer sub-harmonics (2..8) for the true fundamental lag, refines the spacing
    to sub-channel precision by weighted least squares over harmonics, and computes the
    on-harmonic vs half-harmonic contrast.

    Args:
        row (np.ndarray | cp.ndarray): 1D dedoppler S/N slice along frequency.
        df_hz (float): Absolute channel width in Hz.
        max_lag_ch (int): Maximum autocorrelation lag to inspect, in channels.
        min_acf_r (float): Minimum normalized ACF peak required for ``is_periodic``.
        min_contrast (float): Minimum difference between mean on-harmonic and
            half-harmonic ACF values required for ``is_periodic``.
        min_harmonics (int): Minimum number of detected harmonic ACF peaks required.

    Returns:
        dict: Periodicity diagnostics with keys ``is_periodic`` (bool), ``acf_r`` (float),
        ``contrast`` (float), ``h_count`` (int), ``fund_lag`` (float, channels),
        ``fund_hz`` (float, Hz), and ``main_lobe_ch`` (int).
    """
    return _detect_comb_period_batch(
        row[None, :], df_hz, max_lag_ch=max_lag_ch,
        min_acf_r=min_acf_r, min_contrast=min_contrast, min_harmonics=min_harmonics,
    )[0]


def local_lattice_mask(
    pks: np.ndarray,
    period: float,
    tol: float = 4.0,
    min_matches: int = 2,
    check_orders: tuple[int, ...] = (1, 2, 3),
) -> np.ndarray:
    """Boolean mask of sorted peak positions belonging to a local periodic lattice.

    A peak ``p`` is kept when at least ``min_matches`` other peaks appear within
    ``±tol`` channels of ``p ± k * period`` for ``k`` in ``check_orders``. Unlike global
    modulo alignment, this has zero cumulative phase walk across wide gulps, handles
    multiple phase-offset sub-combs simultaneously, and excludes isolated off-lattice
    signals at the same drift rate.

    Args:
        pks (np.ndarray): Sorted 1D array of peak channel indexes.
        period (float): Comb period in channels.
        tol (float): Matching tolerance in channels.
        min_matches (int): Minimum periodic neighbor matches required per peak.
        check_orders (tuple[int, ...]): Harmonic step multiples ``k`` to check on each side.

    Returns:
        np.ndarray: Boolean mask of length ``len(pks)``.
    """
    n = len(pks)
    if n < 2 or period <= 1.0:
        return np.zeros(n, dtype=bool)
    pks_f = np.asarray(pks, dtype=np.float64)
    matches = np.zeros(n, dtype=np.int32)
    for k in check_orders:
        step = k * float(period)
        for sign in (-1.0, 1.0):
            targets = pks_f + sign * step
            idx = np.searchsorted(pks_f, targets)
            hit = np.zeros(n, dtype=bool)
            m1 = idx < n
            if m1.any():
                hit[m1] |= np.abs(pks_f[idx[m1]] - targets[m1]) <= tol
            m2 = idx > 0
            if m2.any():
                hit[m2] |= np.abs(pks_f[idx[m2] - 1] - targets[m2]) <= tol
            matches += hit.astype(np.int32)
    return matches >= int(min_matches)


def _drift_path_series(data_array: DataArray, dr_hz_s: float, pks: np.ndarray,
                       beam_idx: int) -> tuple[np.ndarray, np.ndarray | cp.ndarray]:
    """Time series along the drift path of each peak.

    Args:
        data_array (DataArray): Normalized gulp data ``(time, beam, frequency)``.
        dr_hz_s (float): Drift rate of all the paths (Hz/s).
        pks (np.ndarray): Channel index of each peak at the first integration.
        beam_idx (int): Beam index.

    Returns:
        tuple: ``(series, channels)``, both ``(peak, time)``: float64 data values on the host,
        and the channel each was read from, on the data's device.
    """
    n_time, _, n_chan = data_array.shape
    xp = array_module(data_array.data)
    df_hz = float(data_array.frequency.step.to('Hz').value)
    dt_s = float(data_array.time.step.to('s').value)
    shift = int(drift_to_shift(float(dr_hz_s), n_time, dt_s, df_hz))
    t_idx = xp.arange(n_time, dtype=xp.int64)
    offsets = drift_offsets(shift, t_idx, n_time, xp=xp)
    channels = xp.clip(xp.asarray(pks, dtype=xp.int64)[:, None] + offsets[None, :], 0, n_chan - 1)
    series = to_numpy(data_array.data[t_idx[None, :], int(beam_idx), channels]).astype(np.float64, copy=False)
    return series, channels


def _temporal_template(series: np.ndarray) -> np.ndarray | None:
    """Unit-norm, zero-mean median time profile of ``(peak, time)`` series; None if it is flat."""
    centred = series - series.mean(axis=1, keepdims=True)
    unit = centred / (np.linalg.norm(centred, axis=1, keepdims=True) + 1e-9)
    ref = np.median(unit, axis=0)
    ref -= ref.mean()
    norm = float(np.linalg.norm(ref))
    return ref / norm if norm >= 1e-9 else None


def coherent_group_labels(
    series: np.ndarray,
    channels: np.ndarray,
    max_gap_ch: float,
    min_size: int = 4,
    min_coherence: float = 0.4,
) -> np.ndarray:
    """Group ID (0, 1, ...) of each peak in a contiguous group with a shared time profile, or -1.

    Sharing a drift rate and being time-varying is no evidence that peaks have a common
    origin: a gulp of several MHz holds many unrelated signals, and the noise-like
    peaks around bright signals of any drift rate. Pack members must also be

    - contiguous in frequency: the peaks are split into groups wherever neighbours are
      more than ``max_gap_ch`` apart, and groups smaller than ``min_size`` are dropped;
    - finite in time: rows containing non-finite samples are excluded so they cannot
      poison the group sum;
    - coherent in time: each member's drift-path series is correlated with the summed
      profile of the *other* members of its group, and the median of these correlations
      must reach ``min_coherence``. Leaving the member out of its own reference keeps
      the statistic near zero for unrelated series, whatever the group size.

    Args:
        series (np.ndarray): Drift-path time series, ``(peak, time)``.
        channels (np.ndarray): Channel index of each peak, in any order.
        max_gap_ch (float): Largest gap between neighbouring members of a group, in channels.
        min_size (int): Smallest number of peaks that makes a group.
        min_coherence (float): Smallest median member-to-group correlation.

    Returns:
        np.ndarray: int32 group label per peak (``-1`` for excluded peaks), length ``len(channels)``.
    """
    n = len(channels)
    labels = np.full(n, -1, dtype=np.int32)
    if n == 0:
        return labels
    order = np.argsort(channels, kind='stable')
    series_ord = np.asarray(series)[order]
    finite = np.isfinite(series_ord).all(axis=1)
    breaks = np.flatnonzero(np.diff(np.asarray(channels)[order]) > max_gap_ch) + 1
    next_id = 0
    min_grp = max(2, int(min_size))
    for start, stop in zip(np.r_[0, breaks], np.r_[breaks, n]):
        ok = np.flatnonzero(finite[start:stop]) + start
        if len(ok) < min_grp:
            continue
        raw = series_ord[ok]
        group = raw - raw.mean(axis=1, keepdims=True)
        group /= np.linalg.norm(group, axis=1, keepdims=True) + 1e-9
        others = group.sum(axis=0) - group                  # per member: the sum of all the others
        r = (group * others).sum(axis=1) / (np.linalg.norm(others, axis=1) + 1e-9)
        if np.median(r) >= min_coherence:
            labels[order[ok]] = next_id
            next_id += 1
    return labels


def coherent_group_mask(
    series: np.ndarray,
    channels: np.ndarray,
    max_gap_ch: float,
    min_size: int = 4,
    min_coherence: float = 0.4,
) -> np.ndarray:
    """Boolean mask of the peaks that lie in a contiguous group with a shared time profile.

    See ``coherent_group_labels`` for the contiguity, finiteness, and leave-one-out
    coherence criteria.
    """
    return coherent_group_labels(series, channels, max_gap_ch, min_size=min_size, min_coherence=min_coherence) >= 0


def temporal_pack_gate(
    data_array: DataArray,
    dr_hz_s: float,
    pks: np.ndarray,
    row_snrs: np.ndarray,
    beam_idx: int = 0,
    ddsk_vals: np.ndarray | None = None,
    z_thresh: float = 3.0,
    sk_thresh: float = 4.0,
    min_pack_sk: float = 6.0,
    max_pack_gap_hz: float = 5000.0,
    min_pack_coherence: float = 0.4,
    min_group_size: int = 4,
) -> tuple[np.ndarray, float, float]:
    """Dual steady-ETI exemption gate for non-periodic dense narrowband RFI packs.

    Extracts normalized drift-path time series for ``pks``, builds a median unit-norm
    temporal template ``u_hat`` from the brightest peaks, and evaluates:

    - ``z_mod = <x - mean(x), u_hat> / sigma_cw``, the radiometer-normalized template
      projection (``~ N(0, 1)`` for any steady CW signal regardless of S/N), and
    - ``sk``, the drift-path spectral kurtosis (taken from ``ddsk_vals`` if available,
      else computed directly from the drift-path time series).

    When the pack itself is time-varying (median SK of top peaks >= ``min_pack_sk``),
    a peak is classified as a pack member if ``(z_mod > z_thresh) | (sk > sk_thresh)``,
    exempting steady uncorrelated technosignatures at the same drift rate. If the pack
    is steady (median SK < ``min_pack_sk``) or there are fewer than 4 time integrations,
    returns an all-False mask so steady same-drift signals are never blindly blanked.

    The peaks that pass must then belong to a pack: see ``coherent_group_mask``. Without
    this, unrelated peaks anywhere in the gulp were members as soon as they varied in time.

    Args:
        data_array (DataArray): Normalized gulp data ``(time, beam, frequency)``.
        dr_hz_s (float): Drift rate of the pack in Hz/s.
        pks (np.ndarray): 1D int array of candidate peak channel indexes.
        row_snrs (np.ndarray): Peak S/N values corresponding to ``pks``.
        beam_idx (int): Beam index.
        ddsk_vals (np.ndarray | None): Optional precomputed path-SK values for ``pks``
            (e.g. gathered from ``dedopp_sk``).
        z_thresh (float): Template-projection threshold (``z_mod > z_thresh``).
        sk_thresh (float): Path-SK threshold (``sk > sk_thresh``).
        min_pack_sk (float): Minimum median SK of top peaks required to activate the gate.
        max_pack_gap_hz (float): Largest frequency gap between neighbouring members of a pack.
        min_pack_coherence (float): Smallest median correlation between the time profile of
            a member and that of the rest of its group.
        min_group_size (int): Smallest number of peaks that makes a pack.

    Returns:
        tuple[np.ndarray, float, float]: ``(member_mask, pack_tcorr, pack_med_sk)``.
    """
    n_pks = len(pks)
    if n_pks == 0:
        return np.zeros(0, dtype=bool), float('nan'), float('nan')

    n_time = data_array.shape[0]
    if n_time < 4:
        return np.zeros(n_pks, dtype=bool), float('nan'), float('nan')

    xp = array_module(data_array.data)
    ts, ch_mat = _drift_path_series(data_array, dr_hz_s, pks, beam_idx)

    # Radiometer self-noise scale: sk_off = level / scale ≈ sqrt(N_acc)
    sk_off_arr = sk_offset(data_array, xp=xp)
    if sk_off_arr is not None:
        sk_off_ch = to_numpy(sk_off_arr[int(beam_idx), ch_mat]).astype(np.float64, copy=False)
        sk_off_med = np.median(sk_off_ch, axis=1)
    else:
        n_acc = n_accumulations(data_array)
        sk_off_ch = None
        sk_off_med = np.full(n_pks, np.sqrt(float(n_acc)), dtype=np.float64)

    # Path SK: reuse dedopp_sk when available, else compute directly
    if ddsk_vals is not None:
        sk_vals = np.asarray(ddsk_vals, dtype=np.float64)
    else:
        pp = data_array.attrs.get('preprocess') or {}
        t_off_raw = pp.get('time_offset')
        n_acc = n_accumulations(data_array)
        x_raw = ts.copy()
        if sk_off_ch is not None:
            x_raw = x_raw + sk_off_ch
        if t_off_raw is not None:
            t_off = np.asarray(t_off_raw, dtype=np.float64)
            if t_off.ndim == 2 and beam_idx < t_off.shape[0]:
                x_raw = x_raw + t_off[int(beam_idx)][None, :]
        s1 = x_raw.sum(axis=1)
        s2 = (x_raw * x_raw).sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            sk_vals = np.where(
                s1 != 0.0,
                (n_time * n_acc + 1.0) / (n_time - 1.0) * (n_time * s2 / (s1 * s1) - 1.0),
                np.nan,
            )

    top_k = np.argsort(-np.asarray(row_snrs))[:min(50, n_pks)]
    finite_top_sk = sk_vals[top_k]
    finite_top_sk = finite_top_sk[np.isfinite(finite_top_sk)]
    pack_med_sk = float(np.median(finite_top_sk)) if len(finite_top_sk) > 0 else float('nan')

    u_hat = _temporal_template(ts[top_k])
    if u_hat is None:
        pack_tcorr = 0.0
        z_mod = np.zeros(n_pks, dtype=np.float64)
    else:
        ts_c = ts - ts.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(ts_c, axis=1) + 1e-9
        r_vals = (ts_c @ u_hat) / norms
        pack_tcorr = float(np.median(r_vals[top_k]))
        mean_x = ts.mean(axis=1)
        sigma_cw = 1.0 + np.maximum(mean_x, 0.0) / np.maximum(sk_off_med, 1.0)
        z_mod = (ts_c @ u_hat) / sigma_cw

    if not np.isfinite(pack_med_sk) or pack_med_sk < float(min_pack_sk):
        return np.zeros(n_pks, dtype=bool), pack_tcorr, pack_med_sk

    member = (z_mod > float(z_thresh)) | (np.isfinite(sk_vals) & (sk_vals > float(sk_thresh)))
    idx = np.flatnonzero(member)
    df_hz = abs(float(data_array.frequency.step.to('Hz').value))
    member[idx] = coherent_group_mask(
        ts[idx], np.asarray(pks)[idx], float(max_pack_gap_hz) / df_hz,
        min_size=min_group_size, min_coherence=float(min_pack_coherence),
    )
    return member, pack_tcorr, pack_med_sk


def _group_pack_peaks(
    data_array: DataArray,
    dr_hz_s: float,
    selected_pks: np.ndarray,
    selected_snrs: np.ndarray,
    beam_idx: int,
    max_gap_ch: float,
    min_size: int,
    min_coherence: float,
) -> list[tuple[np.ndarray, float]]:
    """Split non-periodic pack peaks into distinct packs by frequency gap and shared time profile.

    Contiguous groups separated by more than ``max_gap_ch`` stay separate combs unless their
    group-mean time profiles correlate at least ``min_coherence`` (e.g. one bursty transmitter
    split by a quiet notch). Returns ``(sorted_pks, group_tcorr)`` per distinct pack.
    """
    if len(selected_pks) < min_size:
        return []
    breaks = np.flatnonzero(np.diff(selected_pks) > max_gap_ch) + 1
    slices = [
        (selected_pks[g0:g1], selected_snrs[g0:g1])
        for g0, g1 in zip(np.r_[0, breaks], np.r_[breaks, len(selected_pks)])
        if g1 - g0 >= min_size
    ]
    if not slices:
        return []
    if len(slices) == 1:
        pks0, snrs0 = slices[0]
        return [(pks0, _estimate_pack_tcorr(data_array, dr_hz_s, pks0, snrs0, beam_idx))]

    # Compute a unit-norm zero-mean time profile per contiguous group, and cluster groups
    # whose profiles share >= min_coherence correlation (same transmitter across a gap).
    profiles: list[np.ndarray | None] = []
    for grp_pks, _ in slices:
        ts, _ = _drift_path_series(data_array, dr_hz_s, grp_pks, beam_idx)
        finite = np.isfinite(ts).all(axis=1)
        profiles.append(_temporal_template(ts[finite]) if finite.any() else None)

    clusters: list[tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None]] = []
    for (grp_pks, grp_snrs), prof in zip(slices, profiles):
        merged = False
        if prof is not None:
            for c_pks, c_snrs, c_prof in clusters:
                if c_prof is not None and float(np.dot(prof, c_prof)) >= min_coherence:
                    c_pks.append(grp_pks)
                    c_snrs.append(grp_snrs)
                    merged = True
                    break
        if not merged:
            clusters.append(([grp_pks], [grp_snrs], prof))

    out: list[tuple[np.ndarray, float]] = []
    for c_pks, c_snrs, _ in clusters:
        pks_all = np.concatenate(c_pks)
        snrs_all = np.concatenate(c_snrs)
        order = np.argsort(pks_all, kind='stable')
        pks_all, snrs_all = pks_all[order], snrs_all[order]
        tcorr = _estimate_pack_tcorr(data_array, dr_hz_s, pks_all, snrs_all, beam_idx)
        out.append((pks_all, tcorr))
    return out


def _estimate_pack_tcorr(data_array: DataArray, dr_hz_s: float, pks: np.ndarray,
                         row_snrs: np.ndarray, beam_idx: int) -> float:
    """Fast median inter-tooth temporal correlation for annotating periodic combs."""
    n_pks = len(pks)
    if n_pks < 2 or data_array.shape[0] < 4:
        return float('nan')
    top_k = np.argsort(-np.asarray(row_snrs))[:min(50, n_pks)]
    ts, _ = _drift_path_series(data_array, dr_hz_s, pks[top_k], beam_idx)
    u_hat = _temporal_template(ts)
    if u_hat is None:
        return 0.0
    ts_c = ts - ts.mean(axis=1, keepdims=True)
    ts_n = ts_c / (np.linalg.norm(ts_c, axis=1, keepdims=True) + 1e-9)
    return float(np.median(ts_n @ u_hat))


def _find_peaks_1d_sparse(
    row: np.ndarray | cp.ndarray,
    height: float,
    distance: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Find 1D local maxima >= ``height`` with greedy ``distance`` suppression.

    Runs the sparse ``row >= height`` local-maximum filter on ``row``'s device
    (GPU or CPU) so only the tiny set of above-threshold peaks is copied to the host,
    avoiding a full-gulp D2H transfer and full-array SciPy scan.
    """
    n = int(row.shape[0])
    if n < 3:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    xp = array_module(row)
    mid = row[1:-1]
    cand_mask = (mid >= height) & (mid > row[:-2]) & (mid >= row[2:])
    idx_x = xp.flatnonzero(cand_mask) + 1
    if idx_x.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    # Pack cand_val and right_val into a single D2H transfer (2 syncs total instead of 4)
    cand_idx = np.asarray(to_numpy(idx_x), dtype=np.int64)
    vals_2 = np.asarray(to_numpy(xp.stack([row[idx_x], row[idx_x + 1]], axis=0)), dtype=np.float32)
    cand_val = vals_2[0]
    right_val = vals_2[1]

    # Check if any candidate sits on a flat plateau (rare in float32, possible in tests)
    flat_pos = np.flatnonzero(cand_val == right_val)
    if len(flat_pos) > 0:
        keep_flat = np.ones(len(cand_idx), dtype=bool)
        for pos in flat_pos:
            start = int(cand_idx[pos])
            val = float(cand_val[pos])
            end = start + 1
            while end + 1 < n and float(row[end + 1]) == val:
                end += 1
            if end + 1 >= n or float(row[end + 1]) > val:
                keep_flat[pos] = False
            else:
                cand_idx[pos] = (start + end) // 2
        if not keep_flat.all():
            cand_idx = cand_idx[keep_flat]
            cand_val = cand_val[keep_flat]

    dist = int(distance)
    if dist > 1 and len(cand_idx) > 1:
        if _scipy_select_by_distance is not None:
            keep = _scipy_select_by_distance(
                np.ascontiguousarray(cand_idx, dtype=np.intp),
                np.ascontiguousarray(cand_val, dtype=np.float64),
                float(dist),
            ).astype(bool)
        else:
            order = np.argsort(-cand_val, kind='mergesort')
            keep = np.ones(len(cand_idx), dtype=bool)
            m = len(cand_idx)
            for pos in order:
                if not keep[pos]:
                    continue
                p = cand_idx[pos]
                j = pos - 1
                while j >= 0 and p - cand_idx[j] < dist:
                    keep[j] = False
                    j -= 1
                j = pos + 1
                while j < m and cand_idx[j] - p < dist:
                    keep[j] = False
                    j += 1
        cand_idx = cand_idx[keep]
        cand_val = cand_val[keep]

    return cand_idx, cand_val


def _match_channels(sorted_pks: np.ndarray, query_ch: np.ndarray, tol: float) -> np.ndarray:
    """Boolean mask of ``query_ch`` entries within ``±tol`` of any entry in ``sorted_pks``."""
    if len(sorted_pks) == 0 or len(query_ch) == 0:
        return np.zeros(len(query_ch), dtype=bool)
    ii = np.searchsorted(sorted_pks, query_ch)
    matched = np.zeros(len(query_ch), dtype=bool)
    m1 = ii < len(sorted_pks)
    if m1.any():
        matched[m1] |= np.abs(sorted_pks[ii[m1]] - query_ch[m1]) <= tol
    m2 = ii > 0
    if m2.any():
        matched[m2] |= np.abs(sorted_pks[ii[m2] - 1] - query_ch[m2]) <= tol
    return matched


def _count_drifts(drift_history: dict[int, dict[int, int]] | None, beam: int, didxs: np.ndarray) -> None:
    """Add this iteration's hits to the per-beam ``{driftrate_idx: count}`` history, in place."""
    if drift_history is None:
        return
    counts = drift_history.setdefault(beam, {})
    for d in didxs:
        counts[int(d)] = counts.get(int(d), 0) + 1


def _is_same_comb(prev, f_min: float, f_max: float, spacing_hz: float,
                  max_gap_hz: float, spacing_tol_hz: float = 15.0) -> bool:
    """True if newly harvested teeth are more of the comb in the earlier hit row ``prev``.

    Their frequency span must overlap or adjoin that of the row, and if both are periodic,
    one spacing must be the other or up to four times it (a later pass may see every
    n-th tooth only). For periodic combs whose tooth spacing exceeds ``max_gap_hz``,
    adjoining teeth up to two fundamental spacings away still merge. A shared drift rate
    alone does not make two combs one.
    """
    prev_sp = float(prev['comb_spacing_hz'])
    if np.isfinite(prev_sp) and np.isfinite(spacing_hz):
        low, high = sorted((prev_sp, spacing_hz))
        if low <= 0.0:
            return False
        multiple = int(round(high / low))
        if multiple > 4 or abs(high - multiple * low) > spacing_tol_hz:
            return False
        allowed_gap_hz = max(max_gap_hz, 2.0 * low)
    else:
        allowed_gap_hz = max_gap_hz
    gap_hz = 1e6 * max(float(prev['comb_f_min']) - f_max, f_min - float(prev['comb_f_max']), 0.0)
    return gap_hz <= allowed_gap_hz


def harvest_comb_teeth(
    dedopp_raw: DataArray,
    data_array: DataArray,
    hits_iter: pd.DataFrame,
    threshold: float = 20.0,
    existing_peaks: pd.DataFrame | None = None,
    dedopp_sk: DataArray | None = None,
    blank_mask: np.ndarray | cp.ndarray | None = None,
    drift_history: dict[int, dict[int, int]] | None = None,
    mm_extent: SignalExtentMan | None = None,
    min_cluster_hits: int = 4,
    drift_tol_steps: int = 1,
    padding: int = 3,
    max_tooth_extent: int = 48,
    max_blank_frac: float = 0.35,
    sk_gate: float = 4.0,
    z_mod_gate: float = 3.0,
    min_pack_hits: int = 15,
    min_pack_sk: float = 6.0,
    max_pack_gap_hz: float = 5000.0,
    min_pack_coherence: float = 0.4,
    make_planes: Callable[[np.ndarray], tuple[DataArray, DataArray | None]] | None = None,
) -> CombHarvestResult:
    """Detect frequency combs / dense narrowband packs and harvest member teeth for blanking.

    Inspects same-drift hit clusters per beam in ``hits_iter`` (also consulting
    ``drift_history`` from earlier blanking iterations so narrower combs still trigger
    on pass 2). For each confirmed comb or dense pack, returns the full set of member
    teeth to blank in a single ``blank_hits_gpu`` pass, along with collapse instructions
    that replace the cluster's hits with one representative hit (or merge residual teeth
    into an earlier iteration's collapsed comb representative).

    Args:
        dedopp_raw (DataArray): Unfiltered dedoppler plane ``(drift, beam, frequency)``.
        data_array (DataArray): Normalized gulp data ``(time, beam, frequency)``.
        hits_iter (pd.DataFrame): Newly merged hits from the current blanking iteration.
            Its index labels are used as keys in ``suppressed_indices`` and ``rep_updates``.
        threshold (float): Detection S/N threshold of the search.
        existing_peaks (pd.DataFrame | None): Earlier-iteration hits already in ``self.peaks``,
            used to merge residual comb teeth from pass >= 2 into an existing comb row.
        dedopp_sk (DataArray | None): Optional dedoppler-path SK plane ``(drift, beam, freq)``
            from ``kernel='ddsk'``.
        blank_mask (np.ndarray | cp.ndarray | None): Current blanked-pixel mask for enforcing
            the ``max_blank_frac`` budget.
        drift_history (dict | None): Per-beam ``{driftrate_idx: count}`` history from earlier
            iterations; updated in place if provided.
        mm_extent (SignalExtentMan | None): Optional extent kernel manager to reuse.
        min_cluster_hits (int): Minimum same-drift hits in one iteration to trigger inspection.
        drift_tol_steps (int): Drift-trial index tolerance (``±steps``).
        padding (int): Extra channels padded on each side when budgeting blanking width.
        max_tooth_extent (int): Maximum half-width (channels) measured per comb tooth.
        max_blank_frac (float): Maximum allowed fraction of blanked gulp pixels per beam.
        sk_gate (float): Path-SK threshold for the steady-ETI exemption gate.
        z_mod_gate (float): Template-projection threshold for the steady-ETI exemption gate.
        min_pack_hits (int): Minimum cluster hits required for non-periodic dense packs.
        min_pack_sk (float): Minimum median pack SK required to blank non-periodic dense packs.
        max_pack_gap_hz (float): Largest frequency gap within one pack, and between a comb row
            and teeth of a later iteration that are merged into it.
        min_pack_coherence (float): Smallest shared time profile of a pack group
            (see ``coherent_group_mask``).
        make_planes (Callable | None): Function that computes ``(dedopp_raw, dedopp_sk)`` for some
            drift trials only, given an array of their indices. It is called for each beam with
            clusters to inspect. Only the axes of ``dedopp_raw`` are then used, so that may be a
            ``drift_grid``.

    Returns:
        CombHarvestResult: Teeth DataFrame to blank plus collapse / update instructions.
    """
    empty_teeth = pd.DataFrame({
        'gulp_channel_idx': pd.Series([], dtype='int32'),
        'driftrate_idx': pd.Series([], dtype='int32'),
        'beam_idx': pd.Series([], dtype='int32'),
        'drift_rate': pd.Series([], dtype='float64'),
        'extent_lower': pd.Series([], dtype='int32'),
        'extent_upper': pd.Series([], dtype='int32'),
    })
    if hits_iter is None or len(hits_iter) == 0:
        return CombHarvestResult(empty_teeth, [], {}, {}, 0)

    xp = array_module(dedopp_raw.data)
    n_dopp, n_beam, n_chan = dedopp_raw.shape
    drifts = np.asarray(dedopp_raw.drift_rate, dtype='float64')
    f_start_mhz = float(dedopp_raw.frequency.start.to('MHz').value)
    f_step_mhz = float(dedopp_raw.frequency.step.to('Hz').value) / 1e6
    df_abs = abs(float(dedopp_raw.frequency.step.to('Hz').value))

    tooth_thresh = min(float(threshold), max(6.0, 0.6 * float(threshold)))
    extent_thresh = min(tooth_thresh, max(6.0, 0.5 * float(threshold)))
    broadband_ext_cap = max(80.0, float(max_tooth_extent) * 1.6)
    min_cl = max(2, int(min_cluster_hits))
    tol_d = max(0, int(drift_tol_steps))

    tooth_parts: list[pd.DataFrame] = []
    suppressed_indices: list = []
    rep_updates: dict = {}
    existing_updates: dict = {}
    n_combs = 0

    # Extract hit columns once as NumPy arrays to avoid repeated pandas slicing in inner loops
    all_beam = hits_iter['beam_idx'].to_numpy(dtype='int32')
    all_didx = hits_iter['driftrate_idx'].to_numpy(dtype='int32')
    all_ch = hits_iter['gulp_channel_idx'].to_numpy(dtype='float64')
    all_snr = hits_iter['snr'].to_numpy(dtype='float64')
    all_fstart = hits_iter['f_start'].to_numpy(dtype='float64')
    all_ext_span = (
        hits_iter['extent_upper'].to_numpy(dtype='float64')
        - hits_iter['extent_lower'].to_numpy(dtype='float64')
    )
    all_index = hits_iter.index.to_numpy()
    # Hits already collapsed into a comb. The drift windows of two clusters can share hits:
    # each hit belongs to the first comb that takes it, or that comb's representative
    # could be dropped as a member of the second.
    claimed = np.zeros(len(hits_iter), dtype=bool)

    # Pre-extract existing comb rows (if any) once to avoid pandas boolean masks per comb
    has_existing_combs = (
        existing_peaks is not None
        and len(existing_peaks) > 0
        and 'comb_n_teeth' in existing_peaks.columns
    )
    if has_existing_combs:
        ex_comb_mask = existing_peaks['comb_n_teeth'].to_numpy(dtype='int64', na_value=1) > 1
        if ex_comb_mask.any():
            ex_sub_all = existing_peaks.iloc[np.flatnonzero(ex_comb_mask)]
            ex_beam = ex_sub_all['beam_idx'].to_numpy(dtype='int32')
            ex_didx = ex_sub_all['driftrate_idx'].to_numpy(dtype='int32')
            ex_snr = ex_sub_all['snr'].to_numpy(dtype='float64')
            ex_labels = ex_sub_all.index.to_numpy()
        else:
            has_existing_combs = False

    for beam in np.unique(all_beam):
        beam_int = int(beam)
        b_pos = np.flatnonzero(all_beam == beam_int)
        didxs = all_didx[b_pos]
        if len(b_pos) < 2:
            _count_drifts(drift_history, beam_int, didxs)
            continue

        hist_b = drift_history.get(beam_int, {}) if drift_history is not None else {}
        uniq_d = np.unique(didxs)

        # Trigger if >= min_cluster_hits in this iter, OR >= 2 here and >= 2 in earlier iters
        cand_drifts: list[tuple[int, int]] = []
        for d0 in uniq_d:
            d0_i = int(d0)
            c_now = int((np.abs(didxs - d0_i) <= tol_d).sum())
            c_prev = sum(cnt for dk, cnt in hist_b.items() if abs(dk - d0_i) <= tol_d)
            if c_now >= min_cl or (c_now >= 2 and c_prev >= 2):
                cand_drifts.append((c_now + c_prev, d0_i))
        cand_drifts.sort(reverse=True)
        if not cand_drifts:
            _count_drifts(drift_history, beam_int, didxs)
            continue

        # Select non-overlapping candidate drifts upfront so their FFT ACFs can be batched on GPU
        selected_cands: list[tuple[int, np.ndarray, float, int, int]] = []
        handled_d: set[int] = set()
        for _, d0 in cand_drifts:
            if any(abs(d0 - hd) <= tol_d for hd in handled_d):
                continue
            handled_d.add(d0)
            cl_pos = b_pos[np.abs(didxs - d0) <= tol_d]
            med_ext = float(np.median(all_ext_span[cl_pos]))
            lo_d = max(0, d0 - tol_d)
            hi_d = min(n_dopp - 1, d0 + tol_d)
            selected_cands.append((d0, cl_pos, med_ext, lo_d, hi_d))

        # Rows of the planes: drift trial d is row row_of[d]. Only the trials of the clusters are needed.
        row_of = np.arange(n_dopp)
        if make_planes is not None:
            trials = np.unique(np.concatenate([np.arange(lo_d, hi_d + 1) for *_, lo_d, hi_d in selected_cands]))
            dedopp_raw, dedopp_sk = make_planes(trials)
            row_of[trials] = np.arange(len(trials))

        # Build candidate rows and run one batched FFT ACF across all candidate drifts in this beam
        rows_list = [
            xp.max(dedopp_raw.data[row_of[lo_d]:row_of[hi_d] + 1, beam_int, :], axis=0)
            for _, _, _, lo_d, hi_d in selected_cands
        ]
        per_list = _detect_comb_period_batch(xp.stack(rows_list, axis=0), df_abs)

        # Lazily fetch blanked-pixel fraction only when a comb is actually confirmed
        cur_blank_frac: float | None = 0.0 if blank_mask is None else None

        # Combs already harvested in this iteration: (sorted_pks, match_tol)
        iter_combs: list[tuple[np.ndarray, float]] = []
        for (d0, cl_pos, med_ext, lo_d, hi_d), row_gpu, per in zip(selected_cands, rows_list, per_list):
            c_now = len(cl_pos)

            if med_ext > broadband_ext_cap and not per['is_periodic']:
                continue

            selected_pks = np.empty(0, dtype=np.int64)
            selected_snrs = np.empty(0, dtype=np.float32)
            comb_tcorr = float('nan')
            is_periodic = bool(per['is_periodic'])
            spacing_hz = float(per['fund_hz']) if is_periodic else float('nan')
            acf_r = float(per['acf_r'])

            if is_periodic:
                fund = float(per['fund_lag'])
                min_dist = max(6, min(15, int(0.35 * fund)))
                pks, pk_snrs = _find_peaks_1d_sparse(row_gpu, height=tooth_thresh, distance=min_dist)
                tol_lat = max(3.0, min(8.0, 0.04 * fund))
                lat_mask = local_lattice_mask(pks, fund, tol=tol_lat, min_matches=2)
                selected_pks = pks[lat_mask]
                selected_snrs = pk_snrs[lat_mask]

                # Dense narrowband multi-carrier pack with partial periodicity (e.g. Inmarsat):
                # also check non-lattice narrowband peaks through the steady-ETI exemption gate.
                if med_ext <= 25.0 and c_now >= max(min_pack_hits, 25):
                    all_narrow, all_snrs = _find_peaks_1d_sparse(row_gpu, height=tooth_thresh, distance=8)
                    if len(all_narrow) > 3 * max(len(selected_pks), 1) and len(all_narrow) > 300:
                        ddsk_vals = None
                        if dedopp_sk is not None:
                            ddsk_vals = to_numpy(dedopp_sk.data[row_of[d0], beam_int, all_narrow])
                        gate_mask, pack_tcorr, _ = temporal_pack_gate(
                            data_array, float(drifts[d0]), all_narrow, all_snrs,
                            beam_idx=beam_int, ddsk_vals=ddsk_vals,
                            z_thresh=z_mod_gate, sk_thresh=sk_gate, min_pack_sk=min_pack_sk,
                            max_pack_gap_hz=max_pack_gap_hz, min_pack_coherence=min_pack_coherence,
                            min_group_size=min_cl,
                        )
                        comb_tcorr = pack_tcorr
                        if gate_mask.any():
                            selected_pks = np.union1d(selected_pks, all_narrow[gate_mask])
                            selected_snrs = np.asarray(to_numpy(row_gpu[xp.asarray(selected_pks, dtype=xp.int64)]), dtype=np.float32)
                if np.isnan(comb_tcorr) and len(selected_pks) >= 2:
                    comb_tcorr = _estimate_pack_tcorr(
                        data_array, float(drifts[d0]), selected_pks, selected_snrs, beam_int
                    )
            elif med_ext <= 40.0 and c_now >= int(min_pack_hits):
                all_narrow, all_snrs = _find_peaks_1d_sparse(row_gpu, height=tooth_thresh, distance=8)
                if len(all_narrow) >= min_cl:
                    ddsk_vals = None
                    if dedopp_sk is not None:
                        ddsk_vals = to_numpy(dedopp_sk.data[row_of[d0], beam_int, all_narrow])
                    gate_mask, pack_tcorr, _ = temporal_pack_gate(
                        data_array, float(drifts[d0]), all_narrow, all_snrs,
                        beam_idx=beam_int, ddsk_vals=ddsk_vals,
                        z_thresh=z_mod_gate, sk_thresh=sk_gate, min_pack_sk=min_pack_sk,
                        max_pack_gap_hz=max_pack_gap_hz, min_pack_coherence=min_pack_coherence,
                        min_group_size=min_cl,
                    )
                    comb_tcorr = pack_tcorr
                    selected_pks = all_narrow[gate_mask]
            else:
                continue

            # Non-periodic dense packs can contain multiple separate coherent groups across the
            # gulp at the same drift rate; keep unrelated packs separate while keeping subbands
            # of one transmitter (matching time profile) together.
            if not is_periodic and len(selected_pks) >= min_cl:
                pk_groups = _group_pack_peaks(
                    data_array, float(drifts[d0]), selected_pks, all_snrs[gate_mask], beam_int,
                    max_gap_ch=float(max_pack_gap_hz) / df_abs,
                    min_size=min_cl,
                    min_coherence=float(min_pack_coherence),
                )
            else:
                pk_groups = [(selected_pks, comb_tcorr)] if len(selected_pks) >= min_cl else []

            for grp_pks, grp_tcorr in pk_groups:
                # Check if these harvested teeth are actually the same physical burst/pack already
                # claimed by a stronger drift cluster in this iteration (e.g. a short-duration burst
                # whose drift rate is uncertain over several adjacent trials).
                if any(
                    _match_channels(prev_pks, grp_pks.astype('float64'), tol=max(prev_tol, 12.0)).mean() >= 0.5
                    for prev_pks, prev_tol in iter_combs
                ):
                    dup_pos = cl_pos[_match_channels(grp_pks, all_ch[cl_pos], tol=12.0) & ~claimed[cl_pos]]
                    claimed[dup_pos] = True
                    suppressed_indices.extend(all_index[dup_pos].tolist())
                    continue

                # Assign each harvested tooth to its strongest drift row within [lo_d..hi_d]
                sub_dd = np.asarray(to_numpy(dedopp_raw.data[row_of[lo_d]:row_of[hi_d] + 1, beam_int, grp_pks]), dtype=np.float32)
                best_rel_d = np.argmax(sub_dd, axis=0)
                tooth_didx = (lo_d + best_rel_d).astype('int32')
                tooth_snrs = sub_dd[best_rel_d, np.arange(len(grp_pks))]

                tooth_df = pd.DataFrame({
                    'gulp_channel_idx': grp_pks.astype('int32'),
                    'driftrate_idx': tooth_didx,
                    'beam_idx': np.full(len(grp_pks), beam_int, dtype='int32'),
                    'drift_rate': drifts[tooth_didx],
                })
                el, eu = get_signal_extents(
                    dedopp_raw, tooth_df.assign(driftrate_idx=row_of[tooth_didx]), threshold=extent_thresh,
                    max_extent=int(max_tooth_extent), mm=mm_extent,
                )
                tooth_df['extent_lower'] = el
                tooth_df['extent_upper'] = eu

                # Enforce blanked-pixel budget so comb blanking never blinds a gulp
                if cur_blank_frac is None:
                    cur_blank_frac = float(to_numpy(blank_mask[:, beam_int, :].mean()))
                rem_frac = max(0.0, float(max_blank_frac) - cur_blank_frac)
                if rem_frac <= 0.0:
                    logger.debug(
                        f"comb_blanking: beam={beam_int} dr={drifts[d0]:+.4f} Hz/s skipped "
                        f"(blank_frac={cur_blank_frac:.2f} >= max_blank_frac={max_blank_frac:.2f})"
                    )
                    continue
                widths_ch = (np.abs(el) + np.abs(eu) + 2 * int(padding) + 1).astype(np.float64)
                est_frac = float(widths_ch.sum()) / float(max(n_chan, 1))
                if est_frac > rem_frac:
                    # Keep highest-S/N teeth that fit inside the remaining budget
                    order_snr = np.argsort(-tooth_snrs)
                    cum_frac = np.cumsum(widths_ch[order_snr]) / float(max(n_chan, 1))
                    n_keep = int(np.searchsorted(cum_frac, rem_frac, side='right'))
                    if n_keep < min_cl:
                        continue
                    keep_idx = np.sort(order_snr[:n_keep])
                    tooth_df = tooth_df.iloc[keep_idx].reset_index(drop=True)
                    grp_pks = grp_pks[keep_idx]
                    tooth_snrs = tooth_snrs[keep_idx]
                    est_frac = float(widths_ch[keep_idx].sum()) / float(max(n_chan, 1))
                cur_blank_frac += est_frac
                tooth_parts.append(tooth_df)
                n_combs += 1
                mean_tsnr = float(np.mean(tooth_snrs)) if len(tooth_snrs) > 0 else 0.0
                comb_peak_cv = float(np.std(tooth_snrs) / mean_tsnr) if mean_tsnr > 1e-9 else float('nan')

                # Collapse matching cluster hits into one representative row
                match_tol = max(12.0, 0.05 * float(per['fund_lag'])) if is_periodic else 12.0
                cl_ch = all_ch[cl_pos]
                on_comb = _match_channels(grp_pks, cl_ch, tol=match_tol) & ~claimed[cl_pos]
                if not on_comb.any():
                    continue

                matched_pos = cl_pos[on_comb]
                claimed[matched_pos] = True
                matched_labels = all_index[matched_pos].tolist()
                matched_snrs = all_snr[matched_pos]
                tooth_freqs = f_start_mhz + f_step_mhz * grp_pks.astype('float64')
                comb_f_min = float(np.min(tooth_freqs))
                comb_f_max = float(np.max(tooth_freqs))
                comb_n = int(len(grp_pks))

                # Check if an earlier iteration already emitted a collapsed comb at this beam & drift
                merged_existing_label = None
                if has_existing_combs:
                    ex_m = (ex_beam == beam_int) & (np.abs(ex_didx - d0) <= tol_d)
                    ex_pos = np.flatnonzero(ex_m)
                    for pos in ex_pos[np.argsort(-ex_snr[ex_pos], kind='stable')]:      # strongest first
                        label = ex_labels[pos]
                        row = existing_updates[label] if label in existing_updates else existing_peaks.loc[label]
                        if _is_same_comb(row, comb_f_min, comb_f_max, spacing_hz, max_pack_gap_hz):
                            merged_existing_label = label
                            break

                if merged_existing_label is not None:
                    # Merge residual iter >= 2 teeth into the existing comb representative
                    prev = existing_updates.get(merged_existing_label)
                    if prev is None:
                        prev = existing_peaks.loc[merged_existing_label]
                    prev_sp = float(prev['comb_spacing_hz'])
                    prev_r = float(prev['comb_acf_r'])
                    prev_tc = float(prev['comb_tcorr'])
                    prev_cv = float(prev.get('comb_peak_cv', float('nan')))
                    new_fmin = min(float(prev['comb_f_min']), comb_f_min)
                    new_fmax = max(float(prev['comb_f_max']), comb_f_max)
                    existing_updates[merged_existing_label] = {
                        'comb_n_teeth': np.int32(int(prev['comb_n_teeth']) + comb_n),
                        'comb_spacing_hz': np.float32(prev_sp if np.isfinite(prev_sp) else spacing_hz),
                        'comb_acf_r': np.float32(max(prev_r, acf_r) if np.isfinite(prev_r) else acf_r),
                        'comb_f_min': new_fmin,
                        'comb_f_max': new_fmax,
                        'comb_bw_hz': abs(new_fmax - new_fmin) * 1e6,
                        'comb_tcorr': np.float32(prev_tc if np.isfinite(prev_tc) else grp_tcorr),
                        'comb_peak_cv': np.float32(prev_cv if np.isfinite(prev_cv) else comb_peak_cv),
                    }
                    suppressed_indices.extend(matched_labels)
                else:
                    best_pos = int(np.argmax(matched_snrs))
                    rep_label = matched_labels[best_pos]
                    rep_f = float(all_fstart[matched_pos[best_pos]])
                    comb_f_min = min(comb_f_min, rep_f)
                    comb_f_max = max(comb_f_max, rep_f)
                    rep_updates[rep_label] = {
                        'comb_n_teeth': np.int32(comb_n),
                        'comb_spacing_hz': np.float32(spacing_hz),
                        'comb_acf_r': np.float32(acf_r),
                        'comb_f_min': comb_f_min,
                        'comb_f_max': comb_f_max,
                        'comb_bw_hz': abs(comb_f_max - comb_f_min) * 1e6,
                        'comb_tcorr': np.float32(grp_tcorr),
                        'comb_peak_cv': np.float32(comb_peak_cv),
                    }
                    suppressed_indices.extend(lbl for lbl in matched_labels if lbl != rep_label)
                iter_combs.append((grp_pks, match_tol))

                logger.debug(
                    f"comb_blanking: beam={beam_int} dr={drifts[d0]:+.4f} Hz/s "
                    f"({'periodic' if is_periodic else 'dense_pack'}, spacing={spacing_hz:.1f} Hz, "
                    f"acf_r={acf_r:.3f}, teeth={comb_n}, collapsed={len(matched_labels)})"
                )

        _count_drifts(drift_history, beam_int, didxs)

    tooth_all = pd.concat(tooth_parts, ignore_index=True) if tooth_parts else empty_teeth
    return CombHarvestResult(
        tooth_df=tooth_all,
        suppressed_indices=suppressed_indices,
        rep_updates=rep_updates,
        existing_updates=existing_updates,
        n_combs=n_combs,
    )
