from __future__ import annotations

import time
from types import ModuleType
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.ndimage import uniform_filter1d as _cpu_uniform_filter1d

from .data_array import DataArray
from .gpu import cp, is_cupy_array, to_numpy
from .log import get_logger

logger = get_logger('hyperseti.normalize')

if TYPE_CHECKING:
    import cupy

# Scale factor converting median absolute deviation to Gaussian standard deviation
MAD_TO_STD = 1.4826


def _array_backend(arr: np.ndarray | cupy.ndarray) -> tuple[ModuleType, Callable]:
    """Return (array_module, uniform_filter1d_fn) matching `arr` (CuPy or NumPy)."""
    if is_cupy_array(arr):
        from cupyx.scipy.ndimage import uniform_filter1d
        return cp, uniform_filter1d
    return np, _cpu_uniform_filter1d


def _robust_stats(x: np.ndarray | cupy.ndarray, noise: str) -> tuple:
    """Return (centre, spread) of x using 'std' (mean/std) or 'mad' (median/1.4826*MAD)."""
    xp, _ = _array_backend(x)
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
    xp, uf1d = _array_backend(spec)
    spec = spec.astype(xp.float64)
    if mask is None:
        w = xp.ones_like(spec)
    else:
        w = (~xp.asarray(mask, dtype=bool)).astype(xp.float64)
    n = spec.shape[0]
    w_eff = int(min(max(window, 1), n)) if n > 0 else 0
    if n == 0:
        return spec
    smooth = lambda v, size: uf1d(v, size=int(min(max(size, 1), n)), mode='constant', cval=0.0)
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


def normalize(data_array: DataArray, mask: np.ndarray | cupy.ndarray | None = None,
              poly_fit: int = 0, bandpass: str | None = None, bandpass_n_points: int = 10000,
              bandpass_window: int | None = None, noise: str = 'std') -> DataArray:
    """Apply normalization (on GPU for CuPy arrays, or CPU for NumPy arrays).

    Converts data into units of S/N: normalized = (data - level(f)) / scale(f).
    Supports 1D (n_chan,) or 2D (n_ifs, n_chan) boolean RFI channel masks.

    The data are modified in place. Non-finite samples are set to 0 and their channels
    are masked. If more than 98% of a beam's channels are masked, its mask is ignored.
    The per-beam level, scale and fit parameters are stored in
    ``data_array.attrs['preprocess']``, so that cutouts can be normalized the same way
    later.

    Args:
        data_array (DataArray): data with shape (time, beam_id, frequency).
        mask (np.ndarray or cp.ndarray or None): boolean channel mask (True = flagged),
            either (n_chan,) for all beams or (n_ifs, n_chan) per beam. Flagged channels
            are left out of the bandpass and noise estimates. None means no mask.
        poly_fit (int): degree of a polynomial fitted to the time-averaged spectrum and
            subtracted before estimating the noise. 0 means no fit. Ignored when
            bandpass is 'moving_average'.
        bandpass (str or None): bandpass model: None or 'poly' (polynomial of degree
            poly_fit, or a constant level if poly_fit is 0), or 'moving_average'
            (moving_average_bandpass; the data are divided by the bandpass, so the scale
            follows it).
        bandpass_n_points (int): for 'moving_average', the target number of samples
            (time steps x channels) per window; the window is ceil(bandpass_n_points /
            n_time) channels.
        bandpass_window (int or None): for 'moving_average', window in channels,
            overriding bandpass_n_points. Either way the window is clipped to [3, n_chan].
        noise (str): noise estimator: 'std' (mean and standard deviation) or 'mad'
            (median and 1.4826 * median absolute deviation).

    Returns:
        DataArray: the same data_array, normalized in place.

    Raises:
        ValueError: for an unknown bandpass method or a mask of the wrong shape, or an
            unknown noise method when bandpass is 'moving_average' (otherwise any noise
            value other than 'mad' is treated as 'std').
    """
    logger.debug(f"normalize: poly_fit={poly_fit}, bandpass={bandpass}, noise={noise}")
    if bandpass not in (None, 'poly', 'moving_average'):
        raise ValueError(f"Unknown bandpass method '{bandpass}': use None, 'poly' or 'moving_average'")
    t0 = time.time()

    xp, _ = _array_backend(data_array.data)
    finite_mask = xp.isfinite(data_array.data)
    nonfinite_2d = ~xp.all(finite_mask, axis=0)
    if bool(xp.any(nonfinite_2d)):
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

    if bool(xp.any(nonfinite_2d)):
        mask_2d = mask_2d | nonfinite_2d

    flag_fraction = float(mask_2d.mean())
    logger.debug(f"Flagged fraction: {flag_fraction:2.4f}")
    if flag_fraction > 0.2:
        logger.warning(f"High flagged fraction: {flag_fraction:2.3f}")

    level = xp.zeros((n_ifs, n_chan), dtype=xp.float32)
    scale = xp.ones((n_ifs, n_chan), dtype=xp.float32)
    d_mean_ifs = xp.zeros(n_ifs)
    d_std_ifs = xp.zeros(n_ifs)
    flag_fraction_ifs = [float(mask_2d[ii].mean()) for ii in range(n_ifs)]
    bp_window = None
    bp_centre = np.zeros(n_ifs)
    bp_spread = np.ones(n_ifs)

    use_poly = (poly_fit > 0 and bandpass != 'moving_average')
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

        if bandpass == 'moving_average':
            window = bandpass_window or int(np.ceil(bandpass_n_points / n_int))
            window = int(min(max(window, 3), n_chan))
            bp = moving_average_bandpass(spec, window, mask=mask_b)
            good_bp = xp.isfinite(bp) & (bp > 0)
            if not bool(good_bp.any()):
                logger.critical("normalize: bandpass estimate is non-positive everywhere; using unity")
                bp = xp.ones_like(bp)
                good_bp = xp.ones_like(bp, dtype=bool)
            safe_bp = xp.where(good_bp, bp, 1.0).astype(xp.float32)
            mask_eff = mask_b | (~good_bp)
            if bool(xp.all(mask_eff)):
                mask_eff = mask_b

            rel = xp.where(good_bp[None, :], d / safe_bp[None, :] - 1.0, xp.float32(0.0))
            centre, spread = _robust_stats(xp.compress(~mask_eff, rel, axis=1), noise)
            if float(spread) == 0 or not np.isfinite(float(spread)):
                logger.critical("normalize: zero noise estimate, leaving data unscaled")
                spread = xp.asarray(1.0)
            med_bp = xp.median(bp[good_bp])
            bp_out = xp.where(good_bp, bp, med_bp)
            level[ii] = bp_out * (1.0 + centre)
            scale[ii] = bp_out * spread
            bp_window = window
            bp_centre[ii] = float(centre)
            bp_spread[ii] = float(spread)
            d_mean_ifs[ii] = xp.mean(bp_out)
            d_std_ifs[ii] = xp.mean(bp_out) * spread
            norm_b = (rel - centre) / spread
            if not bool(good_bp.all()):
                norm_b = xp.where(good_bp[None, :], norm_b, xp.float32(0.0))
            data_array.data[:, ii] = norm_b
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
                except (TypeError, np.linalg.LinAlgError):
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

            if float(dstd) == 0:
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
        'flagged_fraction': flag_fraction,
        'flagged_fraction_per_beam': flag_fraction_ifs,
        'bandpass': bandpass or 'poly',
        'noise': noise,
    }
    if bandpass == 'moving_average':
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
