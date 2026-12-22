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
     is time-varying with median path SK >= ``min_pack_sk``).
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

from .data_array import DataArray
from .dedoppler import drift_offsets, drift_to_shift
from .gpu import array_module, to_numpy
from .hits import get_signal_extents
from .log import get_logger
from .rfi import n_accumulations, sk_offset

logger = get_logger('hyperseti.comb')

if TYPE_CHECKING:
    import cupy as cp
    from .kernels.signal_extent import SignalExtentMan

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
    x = xp.log1p(xp.maximum(rows.astype(xp.float32, copy=False) - 3.0, 0.0))
    x -= xp.mean(x, axis=1, keepdims=True)

    nfft = int(next_fast_len(n + max_lag, real=True))
    F = xp.fft.rfft(x, n=nfft, axis=1)
    P = F.real * F.real + F.imag * F.imag
    acfs = xp.fft.irfft(P, n=nfft, axis=1)[:, :max_lag]
    acfs_np = np.asarray(to_numpy(acfs), dtype=np.float64)
    return [
        _analyze_comb_acf(
            acfs_np[i], df_hz,
            min_acf_r=min_acf_r, min_contrast=min_contrast, min_harmonics=min_harmonics,
        )
        for i in range(n_rows)
    ]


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
    n = int(row.shape[0])
    max_lag = min(int(max_lag_ch), n // 2)
    if n < 32 or max_lag < 16:
        return _analyze_comb_acf(np.empty(0, dtype=np.float64), df_hz)

    xp = array_module(row)
    x = xp.log1p(xp.maximum(row.astype(xp.float32, copy=False) - 3.0, 0.0))
    x = x - xp.mean(x)

    # Zero-padding to n + max_lag avoids circular wraparound for all lags < max_lag
    # while keeping nfft ~3.8x smaller than 2**ceil(log2(2*n)) when n > 2**18.
    nfft = int(next_fast_len(n + max_lag, real=True))
    F = xp.fft.rfft(x, n=nfft)
    P = F.real * F.real + F.imag * F.imag
    acf = xp.fft.irfft(P, n=nfft)[:max_lag]
    acf_np = np.asarray(to_numpy(acf), dtype=np.float64)
    return _analyze_comb_acf(
        acf_np, df_hz,
        min_acf_r=min_acf_r, min_contrast=min_contrast, min_harmonics=min_harmonics,
    )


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

    Returns:
        tuple[np.ndarray, float, float]: ``(member_mask, pack_tcorr, pack_med_sk)``.
    """
    n_pks = len(pks)
    if n_pks == 0:
        return np.zeros(0, dtype=bool), float('nan'), float('nan')

    n_time, _, n_chan = data_array.shape
    if n_time < 4:
        return np.zeros(n_pks, dtype=bool), float('nan'), float('nan')

    xp = array_module(data_array.data)
    df_hz = float(data_array.frequency.step.to('Hz').value)
    dt_s = float(data_array.time.step.to('s').value)
    sh = int(drift_to_shift(float(dr_hz_s), n_time, dt_s, df_hz))
    t_idx = xp.arange(n_time, dtype=xp.int64)
    doff = drift_offsets(sh, t_idx, n_time, xp=xp)
    pks_x = xp.asarray(pks, dtype=xp.int64)
    ch_mat = xp.clip(pks_x[:, None] + doff[None, :], 0, n_chan - 1)
    ts = to_numpy(data_array.data[t_idx[None, :], int(beam_idx), ch_mat]).astype(np.float64, copy=False)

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

    # Unit-norm zero-mean median temporal template from top peaks
    ts_top = ts[top_k]
    ts_top_c = ts_top - ts_top.mean(axis=1, keepdims=True)
    ts_top_n = ts_top_c / (np.linalg.norm(ts_top_c, axis=1, keepdims=True) + 1e-9)
    ref = np.median(ts_top_n, axis=0)
    ref -= ref.mean()
    ref_norm = float(np.linalg.norm(ref))

    if ref_norm < 1e-9:
        pack_tcorr = 0.0
        z_mod = np.zeros(n_pks, dtype=np.float64)
    else:
        u_hat = ref / ref_norm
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
    return member, pack_tcorr, pack_med_sk


def _estimate_pack_tcorr(data_array: DataArray, dr_hz_s: float, pks: np.ndarray,
                         row_snrs: np.ndarray, beam_idx: int) -> float:
    """Fast median inter-tooth temporal correlation for annotating periodic combs."""
    n_pks = len(pks)
    n_time, _, n_chan = data_array.shape
    if n_pks < 2 or n_time < 4:
        return float('nan')
    top_k = np.argsort(-np.asarray(row_snrs))[:min(50, n_pks)]
    sel = pks[top_k]
    xp = array_module(data_array.data)
    df_hz = float(data_array.frequency.step.to('Hz').value)
    dt_s = float(data_array.time.step.to('s').value)
    sh = int(drift_to_shift(float(dr_hz_s), n_time, dt_s, df_hz))
    t_idx = xp.arange(n_time, dtype=xp.int64)
    doff = drift_offsets(sh, t_idx, n_time, xp=xp)
    sel_x = xp.asarray(sel, dtype=xp.int64)
    ch_mat = xp.clip(sel_x[:, None] + doff[None, :], 0, n_chan - 1)
    ts = to_numpy(data_array.data[t_idx[None, :], int(beam_idx), ch_mat]).astype(np.float64, copy=False)
    ts_c = ts - ts.mean(axis=1, keepdims=True)
    ts_n = ts_c / (np.linalg.norm(ts_c, axis=1, keepdims=True) + 1e-9)
    ref = np.median(ts_n, axis=0)
    ref -= ref.mean()
    ref_norm = float(np.linalg.norm(ref))
    if ref_norm < 1e-9:
        return 0.0
    u_hat = ref / ref_norm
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
            if drift_history is not None:
                hist_b = drift_history.setdefault(beam_int, {})
                for d_val in didxs:
                    hist_b[int(d_val)] = hist_b.get(int(d_val), 0) + 1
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
            if drift_history is not None:
                hist_out = drift_history.setdefault(beam_int, {})
                for d_val in didxs:
                    hist_out[int(d_val)] = hist_out.get(int(d_val), 0) + 1
            continue

        # Select non-overlapping candidate drifts upfront so their FFT ACFs can be batched on GPU
        selected_cands: list[tuple[int, np.ndarray, float, int, int]] = []
        handled_d: set[int] = set()
        for _, d0 in cand_drifts:
            if any(abs(d0 - hd) <= tol_d for hd in handled_d):
                continue
            handled_d.add(d0)
            cl_pos = b_pos[np.abs(didxs - d0) <= tol_d]
            if len(cl_pos) == 0:
                continue
            med_ext = float(np.median(all_ext_span[cl_pos]))
            lo_d = max(0, d0 - tol_d)
            hi_d = min(n_dopp - 1, d0 + tol_d)
            selected_cands.append((d0, cl_pos, med_ext, lo_d, hi_d))

        if not selected_cands:
            if drift_history is not None:
                hist_out = drift_history.setdefault(beam_int, {})
                for d_val in didxs:
                    hist_out[int(d_val)] = hist_out.get(int(d_val), 0) + 1
            continue

        # Build candidate rows and run one batched FFT ACF across all candidate drifts in this beam
        rows_list = [
            xp.max(dedopp_raw.data[lo_d:hi_d + 1, beam_int, :], axis=0)
            for _, _, _, lo_d, hi_d in selected_cands
        ]
        if len(rows_list) == 1:
            per_list = [detect_comb_period(rows_list[0], df_abs)]
        else:
            per_list = _detect_comb_period_batch(xp.stack(rows_list, axis=0), df_abs)

        # Lazily fetch blanked-pixel fraction only when a comb is actually confirmed
        cur_blank_frac: float | None = 0.0 if blank_mask is None else None

        # Track combs already harvested in this iteration: (rep_label, is_existing, sorted_pks, match_tol)
        iter_combs: list[tuple[object, bool, np.ndarray, float]] = []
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
                            ddsk_vals = to_numpy(dedopp_sk.data[d0, beam_int, all_narrow])
                        gate_mask, pack_tcorr, _ = temporal_pack_gate(
                            data_array, float(drifts[d0]), all_narrow, all_snrs,
                            beam_idx=beam_int, ddsk_vals=ddsk_vals,
                            z_thresh=z_mod_gate, sk_thresh=sk_gate, min_pack_sk=min_pack_sk,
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
                        ddsk_vals = to_numpy(dedopp_sk.data[d0, beam_int, all_narrow])
                    gate_mask, pack_tcorr, _ = temporal_pack_gate(
                        data_array, float(drifts[d0]), all_narrow, all_snrs,
                        beam_idx=beam_int, ddsk_vals=ddsk_vals,
                        z_thresh=z_mod_gate, sk_thresh=sk_gate, min_pack_sk=min_pack_sk,
                    )
                    comb_tcorr = pack_tcorr
                    selected_pks = all_narrow[gate_mask]
            else:
                continue

            if len(selected_pks) < min_cl:
                continue

            # Check if these harvested teeth are actually the same physical burst/pack already
            # claimed by a stronger drift cluster in this iteration (e.g. a short-duration burst
            # whose drift rate is uncertain over several adjacent trials).
            overlap_target = None
            for prev_lbl, prev_is_ex, prev_pks, prev_tol in iter_combs:
                ov = _match_channels(prev_pks, selected_pks.astype('float64'), tol=max(prev_tol, 12.0))
                if float(ov.mean()) >= 0.5:
                    overlap_target = (prev_lbl, prev_is_ex)
                    break
            if overlap_target is not None:
                prev_lbl, prev_is_ex = overlap_target
                cl_ch = all_ch[cl_pos]
                on_comb = _match_channels(selected_pks, cl_ch, tol=12.0)
                if on_comb.any():
                    suppressed_indices.extend(all_index[cl_pos[on_comb]].tolist())
                continue

            # Assign each harvested tooth to its strongest drift row within [lo_d..hi_d]
            sub_dd = np.asarray(to_numpy(dedopp_raw.data[lo_d:hi_d + 1, beam_int, selected_pks]), dtype=np.float32)
            best_rel_d = np.argmax(sub_dd, axis=0)
            tooth_didx = (lo_d + best_rel_d).astype('int32')
            tooth_snrs = sub_dd[best_rel_d, np.arange(len(selected_pks))]

            tooth_df = pd.DataFrame({
                'gulp_channel_idx': selected_pks.astype('int32'),
                'driftrate_idx': tooth_didx,
                'beam_idx': np.full(len(selected_pks), beam_int, dtype='int32'),
                'drift_rate': drifts[tooth_didx],
            })
            el, eu = get_signal_extents(
                dedopp_raw, tooth_df, threshold=extent_thresh,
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
                selected_pks = selected_pks[keep_idx]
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
            on_comb = _match_channels(selected_pks, cl_ch, tol=match_tol)
            if not on_comb.any():
                continue

            matched_pos = cl_pos[on_comb]
            matched_labels = all_index[matched_pos].tolist()
            matched_snrs = all_snr[matched_pos]
            tooth_freqs = f_start_mhz + f_step_mhz * selected_pks.astype('float64')
            comb_f_min = float(np.min(tooth_freqs))
            comb_f_max = float(np.max(tooth_freqs))
            comb_n = int(len(selected_pks))

            # Check if an earlier iteration already emitted a collapsed comb at this beam & drift
            merged_existing_label = None
            if has_existing_combs:
                ex_m = (ex_beam == beam_int) & (np.abs(ex_didx - d0) <= tol_d)
                if ex_m.any():
                    ex_hits_pos = np.flatnonzero(ex_m)
                    merged_existing_label = ex_labels[ex_hits_pos[int(np.argmax(ex_snr[ex_hits_pos]))]]

            if merged_existing_label is not None:
                # Merge residual iter >= 2 teeth into the existing comb representative
                prev = existing_updates.get(merged_existing_label)
                if prev is None:
                    ex_row = existing_peaks.loc[merged_existing_label]
                    prev_n = int(ex_row['comb_n_teeth'])
                    prev_fmin = float(ex_row['comb_f_min'])
                    prev_fmax = float(ex_row['comb_f_max'])
                    prev_sp = float(ex_row['comb_spacing_hz'])
                    prev_r = float(ex_row['comb_acf_r'])
                    prev_tc = float(ex_row['comb_tcorr'])
                    prev_cv = float(ex_row['comb_peak_cv']) if 'comb_peak_cv' in existing_peaks.columns else float('nan')
                else:
                    prev_n = int(prev['comb_n_teeth'])
                    prev_fmin = float(prev['comb_f_min'])
                    prev_fmax = float(prev['comb_f_max'])
                    prev_sp = float(prev['comb_spacing_hz'])
                    prev_r = float(prev['comb_acf_r'])
                    prev_tc = float(prev['comb_tcorr'])
                    prev_cv = float(prev.get('comb_peak_cv', float('nan')))

                new_fmin = min(prev_fmin, comb_f_min)
                new_fmax = max(prev_fmax, comb_f_max)
                existing_updates[merged_existing_label] = {
                    'comb_n_teeth': np.int32(prev_n + comb_n),
                    'comb_spacing_hz': np.float32(prev_sp if np.isfinite(prev_sp) else spacing_hz),
                    'comb_acf_r': np.float32(max(prev_r, acf_r) if np.isfinite(prev_r) else acf_r),
                    'comb_f_min': new_fmin,
                    'comb_f_max': new_fmax,
                    'comb_bw_hz': abs(new_fmax - new_fmin) * 1e6,
                    'comb_tcorr': np.float32(prev_tc if np.isfinite(prev_tc) else comb_tcorr),
                    'comb_peak_cv': np.float32(prev_cv if np.isfinite(prev_cv) else comb_peak_cv),
                }
                suppressed_indices.extend(matched_labels)
                iter_combs.append((merged_existing_label, True, selected_pks, match_tol))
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
                    'comb_tcorr': np.float32(comb_tcorr),
                    'comb_peak_cv': np.float32(comb_peak_cv),
                }
                for lbl in matched_labels:
                    if lbl != rep_label:
                        suppressed_indices.append(lbl)
                iter_combs.append((rep_label, False, selected_pks, match_tol))

            logger.debug(
                f"comb_blanking: beam={beam_int} dr={drifts[d0]:+.4f} Hz/s "
                f"({'periodic' if is_periodic else 'dense_pack'}, spacing={spacing_hz:.1f} Hz, "
                f"acf_r={acf_r:.3f}, teeth={comb_n}, collapsed={len(matched_labels)})"
            )

        # Update cross-iteration drift history for this beam
        if drift_history is not None:
            hist_out = drift_history.setdefault(beam_int, {})
            for d_val in didxs:
                hist_out[int(d_val)] = hist_out.get(int(d_val), 0) + 1

    tooth_all = pd.concat(tooth_parts, ignore_index=True) if tooth_parts else empty_teeth
    return CombHarvestResult(
        tooth_df=tooth_all,
        suppressed_indices=suppressed_indices,
        rep_updates=rep_updates,
        existing_updates=existing_updates,
        n_combs=n_combs,
    )
