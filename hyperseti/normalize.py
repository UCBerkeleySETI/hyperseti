from __future__ import annotations

import time
from types import ModuleType
from typing import TYPE_CHECKING, Callable

import numpy as np

from .data_array import DataArray
from .gpu import array_module, is_cupy_array, to_numpy, uniform_filter1d_for
from .log import get_logger

logger = get_logger('hyperseti.normalize')

if TYPE_CHECKING:
    import cupy
    import pandas as pd

# Scale factor converting median absolute deviation to Gaussian standard deviation
MAD_TO_STD = 1.4826

# Multiplicative local bandpass estimators sharing window/centre/spread metadata
_LOCAL_BANDPASS_METHODS = ('moving_average', 'moving_median')


def _robust_stats(x: np.ndarray | cupy.ndarray, noise: str) -> tuple:
    """Return (centre, spread) of x using 'std' (mean/std) or 'mad' (median/1.4826*MAD)."""
    xp = array_module(x)
    if noise == 'mad':
        med = xp.median(x)
        return med, MAD_TO_STD * xp.median(xp.abs(x - med))
    elif noise == 'std':
        return xp.mean(x), xp.std(x)
    raise ValueError(f"Unknown noise estimator '{noise}': use 'std' or 'mad'")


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


_GPU_FUSED_KERNELS = None


def _get_gpu_fused_kernels():
    """Lazily compile fused CuPy elementwise helpers (keeps module CPU-only safe)."""
    global _GPU_FUSED_KERNELS
    if _GPU_FUSED_KERNELS is None:
        from .gpu import cp

        @cp.fuse()
        def _rel_all_good(d, safe_bp):
            return d / safe_bp - cp.float32(1.0)

        @cp.fuse()
        def _scale_all_good(rel, shift_t, inv_spread):
            return (rel - shift_t) * inv_spread

        _GPU_FUSED_KERNELS = (_rel_all_good, _scale_all_good)
    return _GPU_FUSED_KERNELS


def _linear_fit_eval(x_fit: np.ndarray | cupy.ndarray, y_fit: np.ndarray | cupy.ndarray,
                     x_eval: np.ndarray | cupy.ndarray) -> np.ndarray | cupy.ndarray | None:
    """Unweighted degree-1 linear fit on ``(x_fit, y_fit)`` evaluated at ``x_eval``."""
    if x_fit.shape[0] < 2:
        return None
    xp = array_module(x_fit)
    x_mean = x_fit.mean()
    y_mean = y_fit.mean()
    dx = x_fit - x_mean
    denom = (dx * dx).sum()
    if xp is np:
        if float(denom) <= 1e-12:
            return None
        slope = (dx * (y_fit - y_mean)).sum() / denom
        return y_mean + slope * (x_eval - x_mean)
    safe_denom = xp.where(denom > 1e-12, denom, 1.0)
    slope = (dx * (y_fit - y_mean)).sum() / safe_denom
    return xp.where(denom > 1e-12, y_mean + slope * (x_eval - x_mean), y_mean)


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
    on_gpu = is_cupy_array(spec)
    xp = array_module(spec)
    n = int(spec.shape[0])
    if n == 0:
        return xp.empty(0, dtype=xp.float64)

    w_eff = int(min(max(window, 1), n))

    # Fast GPU path for float32 spectra (exact match to scipy.ndimage.median_filter)
    if on_gpu and spec.dtype == xp.float32:
        from .kernels.median_filter import MAX_SHARED_MEDIAN_WINDOW, median_filter_1d_gpu

        if mask is None:
            n_good = n
            good_idx = None
            good_vals = spec
        else:
            mask_g = xp.asarray(mask, dtype=bool)
            good_idx = xp.flatnonzero(~mask_g)
            n_good = int(good_idx.shape[0])
            if n_good == 0:
                return xp.zeros(n, dtype=xp.float64)
            good_vals = spec[good_idx]

        w_good = int(min(max(w_eff, 1), n_good))
        if n_good <= w_good:
            return xp.full(n, float(xp.median(good_vals)), dtype=xp.float64)

        if w_good <= MAX_SHARED_MEDIAN_WINDOW:
            bp_good = median_filter_1d_gpu(good_vals, w_good).astype(xp.float64)
            hl = w_good // 2
            hr = w_good - 1 - hl
            n_int = n_good - hl - hr

            if good_idx is None:
                out = bp_good
                if n_int >= 2:
                    m = int(min(max(w_good, 4), n_int))
                    if hl > 0:
                        x_l = xp.arange(hl, hl + m, dtype=xp.float64)
                        fit_l = _linear_fit_eval(x_l, bp_good[hl:hl + m], xp.arange(hl, dtype=xp.float64))
                        if fit_l is not None:
                            out[:hl] = fit_l
                    if hr > 0:
                        r0 = n_good - hr - m
                        x_r = xp.arange(r0, n_good - hr, dtype=xp.float64)
                        fit_r = _linear_fit_eval(
                            x_r, bp_good[r0:n_good - hr], xp.arange(n_good - hr, n_good, dtype=xp.float64)
                        )
                        if fit_r is not None:
                            out[n_good - hr:] = fit_r
            else:
                all_idx = xp.arange(n, dtype=xp.float64)
                good_idx_f = good_idx.astype(xp.float64)
                out = xp.interp(all_idx, good_idx_f, bp_good)
                if n_int >= 2:
                    m = int(min(max(w_good, 4), n_int))
                    left_end = int(good_idx[hl])
                    if hl > 0 and left_end > 0:
                        fit_l = _linear_fit_eval(good_idx_f[hl:hl + m], bp_good[hl:hl + m], all_idx[:left_end])
                        if fit_l is not None:
                            out[:left_end] = fit_l
                    right_start = int(good_idx[n_good - hr]) if hr > 0 else n
                    if hr > 0 and right_start < n:
                        r0 = n_good - hr - m
                        fit_r = _linear_fit_eval(
                            good_idx_f[r0:n_good - hr], bp_good[r0:n_good - hr], all_idx[right_start:]
                        )
                        if fit_r is not None:
                            out[right_start:] = fit_r
            return out

    from scipy.ndimage import median_filter

    spec_np = to_numpy(spec).astype(np.float64, copy=False)
    if mask is None:
        n_good = n
        good_idx = None
        good_vals = spec_np
    else:
        mask_np = to_numpy(mask).astype(bool, copy=False)
        good_idx = np.flatnonzero(~mask_np)
        n_good = int(good_idx.shape[0])
        if n_good == 0:
            out_zero = np.zeros(n, dtype=np.float64)
            return xp.asarray(out_zero) if on_gpu else out_zero
        good_vals = spec_np[good_idx]

    w_good = int(min(max(w_eff, 1), n_good))
    if n_good <= w_good:
        out_const = np.full(n, float(np.median(good_vals)), dtype=np.float64)
        return xp.asarray(out_const) if on_gpu else out_const

    bp_good = median_filter(good_vals, size=w_good, mode='nearest')
    hl = w_good // 2
    hr = w_good - 1 - hl
    n_int = n_good - hl - hr

    if good_idx is None:
        out = bp_good.astype(np.float64, copy=True)
        if n_int >= 2:
            m = int(min(max(w_good, 4), n_int))
            if hl > 0:
                x_l = np.arange(hl, hl + m, dtype=np.float64)
                fit_l = _linear_fit_eval(x_l, bp_good[hl:hl + m], np.arange(hl, dtype=np.float64))
                if fit_l is not None:
                    out[:hl] = fit_l
            if hr > 0:
                r0 = n_good - hr - m
                x_r = np.arange(r0, n_good - hr, dtype=np.float64)
                fit_r = _linear_fit_eval(x_r, bp_good[r0:n_good - hr], np.arange(n_good - hr, n_good, dtype=np.float64))
                if fit_r is not None:
                    out[n_good - hr:] = fit_r
    else:
        all_idx = np.arange(n, dtype=np.float64)
        good_idx_f = good_idx.astype(np.float64)
        out = np.interp(all_idx, good_idx_f, bp_good)
        if n_int >= 2:
            m = int(min(max(w_good, 4), n_int))
            left_end = int(good_idx[hl])
            if hl > 0 and left_end > 0:
                fit_l = _linear_fit_eval(good_idx_f[hl:hl + m], bp_good[hl:hl + m], all_idx[:left_end])
                if fit_l is not None:
                    out[:left_end] = fit_l
            right_start = int(good_idx[n_good - hr]) if hr > 0 else n
            if hr > 0 and right_start < n:
                r0 = n_good - hr - m
                fit_r = _linear_fit_eval(
                    good_idx_f[r0:n_good - hr], bp_good[r0:n_good - hr], all_idx[right_start:]
                )
                if fit_r is not None:
                    out[right_start:] = fit_r

    return xp.asarray(out) if on_gpu else out


def normalize(data_array: DataArray, mask: np.ndarray | cupy.ndarray | None = None,
              poly_fit: int = 0, bandpass: str | None = None, bandpass_n_points: int = 10000,
              bandpass_window: int | None = None, noise: str = 'mad',
              bandpass_n_iter: int = 3, bandpass_clip_sigma: float = 5.0) -> DataArray:
    """Apply normalization (on GPU for CuPy arrays, or CPU for NumPy arrays).

    Converts data into units of S/N: normalized = (data - level(f)) / scale(f) - time_offset(t).
    ``time_offset`` is the per-integration baseline that the moving bandpasses remove
    (zero for the polynomial / constant models), so the raw data are recovered exactly by
    ``(normalized + time_offset[:, t]) * scale + level``.
    Supports 1D (n_chan,) or 2D (n_ifs, n_chan) boolean RFI channel masks.

    The data are modified in place. Non-finite samples are set to 0 and their channels
    are masked. If more than 98% of a beam's channels are masked, its mask is ignored.
    The per-beam level and scale (n_ifs, n_chan), time_offset (n_ifs, n_time) and fit
    parameters are stored in ``data_array.attrs['preprocess']``, so that later steps can
    recover raw power and cutouts can be normalized the same way.

    Args:
        data_array (DataArray): data with shape (time, beam_id, frequency).
        mask (np.ndarray or cp.ndarray or None): boolean channel mask (True = flagged),
            either (n_chan,) for all beams or (n_ifs, n_chan) per beam. Flagged channels
            are left out of the bandpass and noise estimates. None means no mask.
        poly_fit (int): degree of a polynomial fitted to the time-averaged spectrum and
            subtracted before estimating the noise. 0 means no fit. Ignored when
            bandpass is 'moving_average' or 'moving_median'.
        bandpass (str or None): bandpass model: None or 'poly' (polynomial of degree
            poly_fit, or a constant level if poly_fit is 0), 'moving_average'
            (moving_average_bandpass), or 'moving_median' (moving_median_bandpass).
            For the moving estimators, the data are divided by the bandpass, so the
            scale follows it.
        bandpass_n_points (int): for 'moving_average' and 'moving_median', the target
            number of samples (time steps x channels) per window; the window is
            ceil(bandpass_n_points / n_time) channels.
        bandpass_window (int or None): for 'moving_average' and 'moving_median', window
            in channels, overriding bandpass_n_points. Either way the window is clipped
            to [3, n_chan].
        noise (str): noise estimator: 'mad' (median and 1.4826 * median absolute
            deviation, default) or 'std' (mean and standard deviation).

    Returns:
        DataArray: the same data_array, normalized in place.

    Raises:
        ValueError: for an unknown bandpass method or noise estimator, or a mask of
            the wrong shape.
    """
    logger.debug(f"normalize: poly_fit={poly_fit}, bandpass={bandpass}, noise={noise}")
    if bandpass not in (None, 'poly', *_LOCAL_BANDPASS_METHODS):
        raise ValueError(
            f"Unknown bandpass method '{bandpass}': use None, 'poly', 'moving_average' or 'moving_median'"
        )
    if noise not in ('std', 'mad'):
        raise ValueError(f"Unknown noise estimator '{noise}': use 'std' or 'mad'")
    t0 = time.time()

    xp = array_module(data_array.data)
    finite_mask = xp.isfinite(data_array.data)
    nonfinite_2d = ~xp.all(finite_mask, axis=0)
    has_nonfinite = bool(xp.any(nonfinite_2d))
    if has_nonfinite:
        data_array.data[~finite_mask] = 0.0

    n_int, n_ifs, n_chan = data_array.data.shape

    if mask is None:
        mask_2d = xp.zeros((n_ifs, n_chan), dtype='bool')
    else:
        mask_arr = xp.asarray(mask, dtype='bool')
        if mask_arr.ndim == 1:
            if mask_arr.shape[0] != n_chan:
                raise ValueError(f"1D mask length {mask_arr.shape[0]} does not match n_chan={n_chan}")
            mask_2d = xp.broadcast_to(mask_arr[None, :], (n_ifs, n_chan))
        elif mask_arr.ndim == 2:
            if mask_arr.shape != (n_ifs, n_chan):
                raise ValueError(f"2D mask shape {mask_arr.shape} does not match ({n_ifs}, {n_chan})")
            mask_2d = mask_arr
        else:
            raise ValueError(f"normalize: mask must be 1D or 2D, got ndim={mask_arr.ndim}")

    if has_nonfinite:
        mask_2d = mask_2d | nonfinite_2d

    flag_fraction_ifs = [float(v) for v in to_numpy(mask_2d.mean(axis=1))]
    flag_fraction = float(np.mean(flag_fraction_ifs)) if n_ifs > 0 else 0.0
    logger.debug(f"Flagged fraction: {flag_fraction:2.4f}")
    if flag_fraction > 0.2:
        logger.warning(f"High flagged fraction: {flag_fraction:2.3f}")

    level = xp.zeros((n_ifs, n_chan), dtype=xp.float32)
    scale = xp.ones((n_ifs, n_chan), dtype=xp.float32)
    d_mean_ifs = xp.zeros(n_ifs)
    d_std_ifs = xp.zeros(n_ifs)
    bp_window = None
    bp_centre = np.zeros(n_ifs)
    bp_spread = np.ones(n_ifs)
    # Per-integration baseline removed by the moving bandpasses, in units of scale:
    # raw = (normalized + time_offset[beam, t]) * scale + level
    time_offset = np.zeros((n_ifs, n_int), dtype='float32')

    use_poly = (poly_fit > 0 and bandpass not in _LOCAL_BANDPASS_METHODS)
    if use_poly:
        d_poly_ifs = xp.zeros((n_ifs, poly_fit + 1))
        x_scale = float(max(n_chan - 1, 1))
        u_grid = 2.0 * (xp.arange(n_chan, dtype='float64') / x_scale) - 1.0

    t0p = time.time()
    for ii in range(n_ifs):
        mask_b = mask_2d[ii]
        if flag_fraction_ifs[ii] > 0.98:
            logger.critical(f"Too much data flagged (beam {ii}: {flag_fraction_ifs[ii]:2.3f}). Ignoring flags for this gulp.")
            mask_b = xp.zeros(n_chan, dtype='bool')

        d = data_array.data[:, ii]
        spec = d.mean(axis=0)

        if bandpass in _LOCAL_BANDPASS_METHODS:
            window = bandpass_window if bandpass_window is not None else int(np.ceil(bandpass_n_points / n_int))
            window = int(min(max(window, 3), n_chan))
            if bandpass == 'moving_median':
                bp = moving_median_bandpass(spec, window, mask=mask_b)
            else:
                bp = moving_average_bandpass(
                    spec, window, mask=mask_b,
                    n_iter=bandpass_n_iter, clip_sigma=bandpass_clip_sigma,
                )
            good_bp = xp.isfinite(bp) & (bp > 0)
            n_good_bp = int(good_bp.sum())
            if n_good_bp == 0:
                logger.critical("normalize: bandpass estimate is non-positive everywhere; using unity")
                bp = xp.ones_like(bp)
                good_bp = xp.ones_like(bp, dtype=bool)
                all_good_bp = True
            else:
                all_good_bp = (n_good_bp == n_chan)

            if all_good_bp:
                safe_bp = bp.astype(xp.float32)
                mask_eff = mask_b
                if xp is np:
                    rel = d / safe_bp[None, :] - xp.float32(1.0)
                else:
                    rel_fn, _ = _get_gpu_fused_kernels()
                    rel = rel_fn(d, safe_bp[None, :])
            else:
                safe_bp = xp.where(good_bp, bp, 1.0).astype(xp.float32)
                mask_eff = mask_b | (~good_bp)
                if bool(xp.all(mask_eff)):
                    mask_eff = mask_b
                rel = xp.where(good_bp[None, :], d / safe_bp[None, :] - xp.float32(1.0), xp.float32(0.0))

            # Remove per-timestep baseline drift on unflagged channels so edge-truncated
            # drift paths average to zero rather than accumulating a positive or negative bias.
            unflagged_rel = xp.compress(~mask_eff, rel, axis=1)
            if unflagged_rel.shape[1] > 0:
                t_mean = xp.mean(unflagged_rel, axis=1, keepdims=True)
                t_mean = xp.where(xp.isfinite(t_mean), t_mean, xp.float32(0.0))
            else:
                t_mean = xp.zeros((n_int, 1), dtype=xp.float32)
            unflagged_rel = unflagged_rel - t_mean
            centre, spread = _robust_stats(unflagged_rel, noise)

            # Single batched D2H read for (centre, spread, t_mean) on GPU
            stats_np = to_numpy(xp.concatenate([
                xp.asarray([centre, spread], dtype=xp.float64),
                t_mean[:, 0].astype(xp.float64),
            ]))
            centre_val = float(stats_np[0])
            spread_val = float(stats_np[1])
            if spread_val == 0.0 or not np.isfinite(spread_val):
                logger.critical("normalize: zero noise estimate, leaving data unscaled")
                spread_val = 1.0

            if all_good_bp:
                bp_out = bp
            else:
                med_bp = xp.median(bp[good_bp])
                bp_out = xp.where(good_bp, bp, med_bp)

            level[ii] = bp_out * (1.0 + centre_val)
            scale[ii] = bp_out * spread_val
            bp_window = window
            bp_centre[ii] = centre_val
            bp_spread[ii] = spread_val
            time_offset[ii] = (stats_np[2:] / spread_val).astype('float32')
            bp_mean = xp.mean(bp_out)
            d_mean_ifs[ii] = bp_mean
            d_std_ifs[ii] = bp_mean * spread_val

            shift_t = t_mean + xp.float32(centre_val)
            inv_spread = xp.float32(1.0 / spread_val)
            if all_good_bp:
                if xp is np:
                    data_array.data[:, ii] = (rel - shift_t) * inv_spread
                else:
                    _, scale_fn = _get_gpu_fused_kernels()
                    data_array.data[:, ii] = scale_fn(rel, shift_t, inv_spread)
            else:
                data_array.data[:, ii] = xp.where(good_bp[None, :], (rel - shift_t) * inv_spread, xp.float32(0.0))
        else:
            fit = 0.0
            if use_poly:
                uc = xp.compress(~mask_b, u_grid)
                dfit = xp.compress(~mask_b, spec)
                try:
                    # Fit in well-conditioned [-1, 1] coordinates, then convert coeffs to raw channel index
                    poly_coeffs_u = xp.polyfit(uc, dfit, poly_fit)
                    fit = xp.polyval(poly_coeffs_u, u_grid)
                    raw_coeffs = np.polynomial.Polynomial(
                        to_numpy(poly_coeffs_u)[::-1], domain=[0.0, x_scale], window=[-1.0, 1.0]
                    ).convert().coef[::-1]
                    if len(raw_coeffs) < poly_fit + 1:
                        raw_coeffs = np.pad(raw_coeffs, (poly_fit + 1 - len(raw_coeffs), 0))
                    poly_coeffs = xp.asarray(raw_coeffs[:poly_fit + 1])
                except (TypeError, ValueError, np.linalg.LinAlgError):
                    logger.critical("Error encountered in poly fitting!")
                    poly_coeffs = xp.zeros(poly_fit + 1)
                    fit = xp.zeros(n_chan, dtype='float64')
                d_poly_ifs[ii] = poly_coeffs
                d = (d - fit).astype(xp.float32)

            if noise == 'mad':
                dmean, dstd = _robust_stats(xp.compress(~mask_b, d, axis=1), noise)
                d_centered = d - dmean
            else:
                spec_resid = (spec - fit).astype(xp.float32) if use_poly else spec.astype(xp.float32, copy=False)
                dmean = xp.nanmean(xp.compress(~mask_b, spec_resid))
                d_centered = d - dmean
                dvar = xp.nanmean(xp.compress(~mask_b, xp.nanmean(d_centered * d_centered, axis=0)))
                dstd = xp.sqrt(dvar)

            if float(dstd) == 0 or not np.isfinite(float(dstd)):
                logger.critical("normalize: zero noise estimate (constant data?), leaving data unscaled")
                dstd = xp.asarray(1.0)
            d_mean_ifs[ii] = dmean
            d_std_ifs[ii] = dstd
            level[ii] = fit + dmean
            scale[ii] = dstd
            data_array.data[:, ii] = d_centered / dstd

    t1p = time.time()
    logger.debug(f"Mean+Std time: {(t1p - t0p) * 1e3:2.2f}ms")

    pp_dict = {
        'mean': d_mean_ifs,
        'std': d_std_ifs,
        'level': level,
        'scale': scale,
        'time_offset': time_offset,
        'flagged_fraction': flag_fraction,
        'flagged_fraction_per_beam': flag_fraction_ifs,
        'bandpass': bandpass or 'poly',
        'noise': noise,
    }
    if bandpass in _LOCAL_BANDPASS_METHODS:
        # Enough to reproduce the normalisation of a cutout (HitBrowser.extract_hit)
        pp_dict['bandpass_window'] = bp_window
        pp_dict['bp_centre'] = bp_centre
        pp_dict['bp_spread'] = bp_spread
    if use_poly:
        pp_dict['n_poly'] = poly_fit
        pp_dict['poly_coeffs'] = d_poly_ifs

    data_array.attrs['preprocess'] = pp_dict

    t1 = time.time()
    logger.debug(f"Normalisation time: {(t1 - t0) * 1e3:2.2f}ms")

    return data_array


def normalize_cutout(
    cutout_data: np.ndarray,
    hit: pd.Series,
    chan0: int,
    chanX: int,
    gulp_chan0: int,
    beam_start: int = 0,
    full_data_array: DataArray | None = None,
    fallback_stamp_stats: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray] | None, str]:
    """Normalize a cutout ``(time, beam, chan)`` using the pipeline's hit-row parameters.

    Supports both moving-average bandpass searches (recomputing the bandpass over the
    cutout widened by ``bandpass_window`` inside the hit's gulp when ``full_data_array``
    is supplied, then applying ``b{b}_bp_centre`` / ``b{b}_bp_spread``) and
    polynomial/constant gulp statistics (``b{b}_gulp_mean``, ``b{b}_gulp_std``,
    ``b{b}_gulp_poly_c*``). Also returns ``{'level': ..., 'scale': ...}`` matching
    ``normalize()`` so downstream DDSK computations can reconstruct raw power.

    Args:
        cutout_data (np.ndarray): Raw cutout array of shape ``(n_time, n_beam, n_chan)``.
        hit (pd.Series): Hit row with pipeline normalisation metadata columns.
        chan0 (int): Local start channel of the cutout in ``full_data_array`` (or 0).
        chanX (int): Local stop channel of the cutout in ``full_data_array`` (or ``n_chan``).
        gulp_chan0 (int): Cutout start channel relative to the hit's gulp.
        beam_start (int): First beam index in ``cutout_data`` (0 when all beams are cut out).
        full_data_array (DataArray or None): Backing DataArray used to widen moving-average
            bandpass cutouts to avoid edge bias.
        fallback_stamp_stats (bool): If True, fall back to per-stamp median / ``1.4826 * MAD``
            for beams lacking stored gulp statistics.

    Returns:
        tuple[np.ndarray, dict | None, str]: ``(normalized_float32, preprocess_dict, method)``
        where ``method`` is ``'gulp'``, ``'stamp'``, ``'gulp+stamp'``, or ``'none'``.
    """
    import pandas as pd

    raw = np.asarray(cutout_data, dtype='float32')
    _, n_beam, n_chan = raw.shape
    out = np.empty_like(raw, dtype='float32')
    level = np.zeros((n_beam, n_chan), dtype='float32')
    scale = np.ones((n_beam, n_chan), dtype='float32')

    hit_beam = int(hit['beam_idx']) if ('beam_idx' in hit.index and pd.notna(hit['beam_idx'])) else beam_start
    spread_key = f'b{hit_beam}_bp_spread'
    if (
        spread_key in hit.index
        and pd.notna(hit[spread_key])
        and 'bandpass_window' in hit.index
        and pd.notna(hit['bandpass_window'])
    ):
        window = int(hit['bandpass_window'])
        gulp_start = chan0 - gulp_chan0
        if 'gulp_size' in hit.index and pd.notna(hit['gulp_size']):
            gulp_size = int(hit['gulp_size'])
        elif full_data_array is not None:
            gulp_size = full_data_array.shape[2]
        else:
            gulp_size = n_chan

        if full_data_array is not None:
            g_lo, g_hi = gulp_start, gulp_start + gulp_size
            w0 = max(chan0 - window, g_lo, 0)
            w1 = min(chanX + window, g_hi, full_data_array.shape[2])
            wide = to_numpy(
                full_data_array.sel({'frequency': slice(w0, w1)}, space='cpu').data
            )[:, beam_start:beam_start + n_beam, :].astype('float32', copy=False)
        else:
            w0 = chan0
            wide = raw

        c_lo_rel = chan0 - w0
        c_hi_rel = chanX - w0
        bp_mode = str(hit['bandpass']) if ('bandpass' in hit.index and pd.notna(hit['bandpass'])) else 'moving_average'
        bp_fn = moving_median_bandpass if bp_mode == 'moving_median' else moving_average_bandpass
        for jj in range(n_beam):
            b = beam_start + jj
            spec = wide[:, jj].mean(axis=0)
            bp = bp_fn(spec, int(min(max(window, 3), max(len(spec), 1))))
            pos = bp > 0
            fill_bp = np.nanmedian(bp[pos]) if np.any(pos) else 1.0
            bp = np.where(pos, bp, fill_bp).astype('float32')

            ckey, skey = f'b{b}_bp_centre', f'b{b}_bp_spread'
            if (
                ckey not in hit.index
                or pd.isna(hit[ckey])
                or skey not in hit.index
                or pd.isna(hit[skey])
            ):
                ckey, skey = f'b{hit_beam}_bp_centre', f'b{hit_beam}_bp_spread'
            centre = np.float32(hit[ckey]) if (ckey in hit.index and pd.notna(hit[ckey])) else np.float32(0.0)
            spread = np.float32(hit[skey]) if (skey in hit.index and pd.notna(hit[skey])) else np.float32(1.0)
            if not np.isfinite(spread) or spread == 0:
                spread = np.float32(1.0)

            bp_slice = bp[c_lo_rel:c_hi_rel]
            out[:, jj] = (wide[:, jj, c_lo_rel:c_hi_rel] / bp_slice[None, :] - 1.0 - centre) / spread
            level[jj] = bp_slice * (np.float32(1.0) + centre)
            scale[jj] = bp_slice * spread
        return out, {'level': level, 'scale': scale}, 'gulp'

    n_poly = int(hit['n_poly']) if ('n_poly' in hit.index and pd.notna(hit['n_poly'])) else 0
    xs = np.arange(gulp_chan0, gulp_chan0 + n_chan, dtype='float64')
    if 'gulp_size' in hit.index and pd.notna(hit['gulp_size']) and int(hit['gulp_size']) > 0:
        xs = np.clip(xs, 0.0, float(int(hit['gulp_size']) - 1))
    else:
        xs = np.maximum(xs, 0.0)

    methods: set[str] = set()
    for jj in range(n_beam):
        b = beam_start + jj
        mean_key = f'b{b}_gulp_mean'
        std_key = f'b{b}_gulp_std'
        if (
            mean_key in hit.index
            and std_key in hit.index
            and pd.notna(hit[mean_key])
            and pd.notna(hit[std_key])
        ):
            poly_keys = [f'b{b}_gulp_poly_c{pc}' for pc in range(n_poly + 1)]
            if n_poly >= 1 and all(k in hit.index and pd.notna(hit[k]) for k in poly_keys):
                coeffs = np.array([float(hit[k]) for k in poly_keys], dtype='float64')
                pfit = np.poly1d(coeffs)(xs).astype('float32')
            else:
                pfit = np.zeros(n_chan, dtype='float32')
            g_mean = np.float32(hit[mean_key])
            g_std = np.float32(hit[std_key])
            if not np.isfinite(g_std) or g_std == 0:
                g_std = np.float32(1.0)
            out[:, jj] = (raw[:, jj] - pfit - g_mean) / g_std
            level[jj] = pfit + g_mean
            scale[jj] = g_std
            methods.add('gulp')
        elif fallback_stamp_stats:
            med = np.float32(np.median(raw[:, jj]))
            mad = np.float32(MAD_TO_STD * np.median(np.abs(raw[:, jj] - med)))
            if not np.isfinite(mad) or mad == 0:
                mad = np.float32(1.0)
            out[:, jj] = (raw[:, jj] - med) / mad
            level[jj] = med
            scale[jj] = mad
            methods.add('stamp')
        else:
            out[:, jj] = raw[:, jj]
            level[jj] = 0.0
            scale[jj] = 1.0

    if not methods:
        return out, None, 'none'
    return out, {'level': level, 'scale': scale}, '+'.join(sorted(methods))
