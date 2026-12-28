"""Bandpass estimators for ``preprocess.normalize.bandpass``: moving average and moving median."""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from ...utils.gpu import array_module, is_cupy_array, to_numpy
from ...utils.stats import MAD_TO_STD

if TYPE_CHECKING:
    import cupy

# Widest window of the GPU moving median (kernels.median_filter.MAX_SHARED_MEDIAN_WINDOW)
MAX_GPU_MEDIAN_WINDOW = 8192


def _edge_linear_fit(y_seg: np.ndarray | cupy.ndarray, w_seg: np.ndarray | cupy.ndarray,
                     xp: ModuleType) -> np.ndarray | cupy.ndarray | None:
    """Weighted degree-1 local linear fit evaluated across ``y_seg`` (None if under-determined)."""
    m = y_seg.shape[0]
    u = xp.arange(m, dtype=xp.float64) - 0.5 * (m - 1)
    sw = w_seg.sum()
    if float(sw) < 2.0:
        return None
    u_mean = (w_seg * u).sum() / sw
    y_mean = (w_seg * y_seg).sum() / sw
    du = u - u_mean
    denom = (w_seg * du * du).sum()
    if float(denom) <= 1e-12:
        return None
    slope = (w_seg * du * (y_seg - y_mean)).sum() / denom
    return y_mean + slope * (u - u_mean)


def _moving_mean_1d(v: np.ndarray | cupy.ndarray, size: int,
                    idx: np.ndarray | cupy.ndarray, xp: ModuleType) -> np.ndarray | cupy.ndarray:
    """Exact O(N) 1D moving average matching ``uniform_filter1d(..., mode='constant', cval=0.0)``."""
    n = v.shape[0]
    s = int(min(max(size, 1), n))
    if s <= 1:
        return v
    cs = xp.empty(n + 1, dtype=xp.float64)
    cs[0] = 0.0
    xp.cumsum(v, out=cs[1:])
    half = s // 2
    lo = xp.clip(idx - half, 0, n)
    hi = xp.clip(idx - half + s, 0, n)
    return (cs[hi] - cs[lo]) / float(s)


def moving_average_bandpass(spec: np.ndarray | cupy.ndarray, window: int,
                            mask: np.ndarray | cupy.ndarray | None = None,
                            n_iter: int = 3, clip_sigma: float = 5.0) -> np.ndarray | cupy.ndarray:
    """Robust moving-average bandpass estimate of a 1D spectrum.

    The bandpass is a masked moving mean of the spectrum. Where fewer than 10% of the
    samples in a window are unmasked, an 8x wider window (then the global mean) is used
    instead. The half-window at each end is replaced by a weighted linear fit, so that
    sloped roll-off at the band edges is followed without boundary bias. After each pass,
    channels more than clip_sigma robust standard deviations (1.4826 * MAD) from the
    estimate are down-weighted to zero and the mean is recomputed.

    Args:
        spec (np.ndarray or cp.ndarray): 1D spectrum (n_chan,).
        window (int): moving-average window, in channels (clipped to [1, n_chan]).
        mask (np.ndarray or cp.ndarray or None): boolean mask (n_chan,), True = flagged
            channel to exclude. None means no channels are flagged.
        n_iter (int): number of sigma-clipping passes.
        clip_sigma (float): clipping threshold, in robust standard deviations of the residual.

    Returns:
        np.ndarray or cp.ndarray: bandpass estimate (float64, n_chan,), same backend as spec.
    """
    xp = array_module(spec)
    spec = spec.astype(xp.float64)
    if mask is None:
        w = xp.ones_like(spec)
    else:
        w = (~xp.asarray(mask, dtype=bool)).astype(xp.float64)
    n = spec.shape[0]
    w_eff = int(min(max(window, 1), n)) if n > 0 else 0
    if n == 0:
        return spec
    idx = xp.arange(n, dtype=xp.int64)
    smooth = lambda v, size: _moving_mean_1d(v, size, idx, xp)
    half_left = w_eff // 2
    half_right = w_eff - 1 - half_left

    def masked_mean(w_cur: np.ndarray | cupy.ndarray) -> np.ndarray | cupy.ndarray:
        """Weighted moving mean of spec with weights w_cur, with linear fits at the edges.

        Args:
            w_cur (np.ndarray or cp.ndarray): per-channel weights (0 = excluded).

        Returns:
            np.ndarray or cp.ndarray: bandpass estimate (n_chan,).
        """
        spec_w = spec * w_cur
        num, den = smooth(spec_w, w_eff), smooth(w_cur, w_eff)
        need_wide = den <= 0.1
        if not bool(need_wide.any()):
            out = num / den
        else:
            # Where < 10% of a window is unmasked, fall back to an 8x wider window, then global mean
            num_w, den_w = smooth(spec_w, 8 * w_eff), smooth(w_cur, 8 * w_eff)
            glob = spec_w.sum() / xp.maximum(w_cur.sum(), 1)
            wide = xp.where(den_w > 1e-3, num_w / xp.maximum(den_w, 1e-3), glob)
            out = xp.where(need_wide, wide, num / xp.maximum(den, 0.1))

        # Track sloped PFB roll-off edges without boundary-clamping bias
        if half_left > 0 and n >= 2:
            m_left = int(min(max(w_eff, 4), n))
            fit_l = _edge_linear_fit(spec[:m_left], w_cur[:m_left], xp)
            if fit_l is not None:
                out[:half_left] = fit_l[:half_left]
        if half_right > 0 and n >= 2:
            m_right = int(min(max(w_eff, 4), n))
            fit_r = _edge_linear_fit(spec[n - m_right:], w_cur[n - m_right:], xp)
            if fit_r is not None:
                out[n - half_right:] = fit_r[m_right - half_right:]
        return out

    for ii in range(n_iter + 1):
        bp = masked_mean(w)
        if ii == n_iter:
            break
        resid = spec - bp
        good = w > 0
        if int(good.sum()) < 2:
            break
        med = xp.median(resid[good])
        sig = MAD_TO_STD * xp.median(xp.abs(resid[good] - med))
        sig = xp.maximum(sig, 1e-6 * xp.abs(xp.median(spec[good])) + 1e-30)
        w = w * (xp.abs(resid - med) <= clip_sigma * sig)
    return bp


def _linear_fit_eval(x_fit: np.ndarray | cupy.ndarray, y_fit: np.ndarray | cupy.ndarray,
                     x_eval: np.ndarray | cupy.ndarray) -> np.ndarray | cupy.ndarray:
    """Unweighted degree-1 fit to ``(x_fit, y_fit)`` (at least 2 distinct x) evaluated at ``x_eval``."""
    x_mean = x_fit.mean()
    y_mean = y_fit.mean()
    dx = x_fit - x_mean
    slope = (dx * (y_fit - y_mean)).sum() / (dx * dx).sum()
    return y_mean + slope * (x_eval - x_mean)


def _fill_and_extrapolate(bp_good: np.ndarray | cupy.ndarray, good_idx: np.ndarray | cupy.ndarray | None,
                          n: int, window: int) -> np.ndarray | cupy.ndarray:
    """Turn the moving median of the unflagged channels into a bandpass for all channels.

    Flagged channels are filled by linear interpolation. The outer half-windows, where the
    median filter repeats the edge value, are replaced by a line fitted to the nearest
    ``window`` interior points.

    Args:
        bp_good (np.ndarray or cp.ndarray): Moving median of the unflagged channels, float64.
        good_idx (np.ndarray, cp.ndarray or None): Channel index of each element of
            ``bp_good``. None means no channel is flagged.
        n (int): Number of channels.
        window (int): Median window, in unflagged channels.

    Returns:
        np.ndarray or cp.ndarray: Bandpass, float64, shape (n,).
    """
    xp = array_module(bp_good)
    channels = xp.arange(n, dtype=xp.float64)
    if good_idx is None:
        x_good, out = channels, bp_good.copy()
    else:
        x_good = good_idx.astype(xp.float64)
        out = xp.interp(channels, x_good, bp_good)

    n_good = int(bp_good.shape[0])
    half_left = window // 2
    half_right = window - 1 - half_left
    n_interior = n_good - half_left - half_right
    if n_interior < 2:
        return out
    n_fit = min(max(window, 4), n_interior)

    if half_left > 0:
        fit = slice(half_left, half_left + n_fit)
        edge = slice(0, half_left if good_idx is None else int(good_idx[half_left]))
        out[edge] = _linear_fit_eval(x_good[fit], bp_good[fit], channels[edge])
    if half_right > 0:
        first = n_good - half_right
        fit = slice(first - n_fit, first)
        edge = slice(first if good_idx is None else int(good_idx[first]), n)
        out[edge] = _linear_fit_eval(x_good[fit], bp_good[fit], channels[edge])
    return out


def moving_median_bandpass(spec: np.ndarray | cupy.ndarray, window: int,
                           mask: np.ndarray | cupy.ndarray | None = None) -> np.ndarray | cupy.ndarray:
    """Robust moving-median bandpass estimate of a 1D spectrum.

    On GPU float32 inputs with window <= 8192, runs an exact warp-level radix-select CUDA
    kernel (``median_filter_1d_gpu``) matching ``scipy.ndimage.median_filter(...,
    mode='nearest')`` bit for bit without host transfers; otherwise falls back to
    ``scipy.ndimage.median_filter`` on the host. Flagged channels (``mask == True``) are
    excluded before filtering and filled by linear interpolation across gaps. The
    half-window at each end (and any masked edge channels) is replaced by a linear fit to
    the un-clamped interior median-filtered points, so sloped roll-off at the band edges
    is followed without boundary-clamping noise bias or sensitivity to unmasked edge spikes.

    Args:
        spec (np.ndarray or cp.ndarray): 1D spectrum (n_chan,).
        window (int): moving-median window, in channels (clipped to [1, n_chan]).
        mask (np.ndarray or cp.ndarray or None): boolean mask (n_chan,), True = flagged
            channel to exclude. None means no channels are flagged.

    Returns:
        np.ndarray or cp.ndarray: bandpass estimate (float64, n_chan,), same backend as spec.
    """
    xp = array_module(spec)
    n = int(spec.shape[0])
    if n == 0:
        return xp.empty(0, dtype=xp.float64)

    if mask is None:
        good_idx, good_vals = None, spec
    else:
        good_idx = xp.flatnonzero(~xp.asarray(mask, dtype=bool))
        good_vals = spec[good_idx]
    n_good = int(good_vals.shape[0])
    if n_good == 0:
        return xp.zeros(n, dtype=xp.float64)

    window = max(int(window), 1)
    if window >= n_good:
        return xp.full(n, float(xp.median(good_vals.astype(xp.float64))), dtype=xp.float64)

    if is_cupy_array(spec) and spec.dtype == xp.float32 and window <= MAX_GPU_MEDIAN_WINDOW:
        from ...kernels.median_filter import median_filter_1d_gpu
        bp_good = median_filter_1d_gpu(good_vals, window).astype(xp.float64)
    else:
        from scipy.ndimage import median_filter
        host_vals = to_numpy(good_vals).astype(np.float64, copy=False)
        bp_good = xp.asarray(median_filter(host_vals, size=window, mode='nearest'))
    return _fill_and_extrapolate(bp_good, good_idx, n, window)
