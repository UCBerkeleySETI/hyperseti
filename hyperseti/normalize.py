import cupy as cp
import numpy as np
import time

from cupyx.scipy.ndimage import uniform_filter1d

from .data_array import DataArray

#logging
from .log import get_logger
logger = get_logger('hyperseti.normalize')

# Scale factor converting median absolute deviation to Gaussian standard deviation
MAD_TO_STD = 1.4826


def _robust_stats(x: cp.ndarray, noise: str) -> (float, float):
    """ Return (centre, spread) of x using 'std' (mean/std) or 'mad' (median/1.4826*MAD) """
    if noise == 'mad':
        med = cp.median(x)
        return med, MAD_TO_STD * cp.median(cp.abs(x - med))
    elif noise == 'std':
        return cp.mean(x), cp.std(x)
    raise ValueError(f"Unknown noise estimator '{noise}': use 'std' or 'mad'")


def moving_average_bandpass(spec: cp.ndarray, window: int, mask: cp.ndarray=None,
                            n_iter: int=3, clip_sigma: float=5.0) -> cp.ndarray:
    """ Robust moving-average bandpass estimate of a 1D spectrum

    A masked moving mean is computed, outliers (narrowband signals, RFI) more than
    clip_sigma robust standard deviations from it are masked, and the moving mean
    is recomputed (n_iter times).

    Args:
        spec (cp.ndarray): 1D time-averaged spectrum
        window (int): Moving average width in channels
        mask (cp.ndarray): Boolean channel mask (True = flagged, excluded)
        n_iter (int): Number of clip-and-refit iterations
        clip_sigma (float): Clipping threshold in robust std of the residual

    Returns:
        bandpass (cp.ndarray): Bandpass estimate, same shape as spec
    """
    spec = spec.astype(cp.float64)
    w = cp.ones_like(spec) if mask is None else (~mask).astype(cp.float64)
    n = spec.shape[0]
    smooth = lambda v, size: uniform_filter1d(v, size=int(min(size, n)), mode='nearest')

    def masked_mean(w):
        num, den = smooth(spec * w, window), smooth(w, window)
        # Where < 10% of a window is unmasked, use an 8x wider window, then the global mean
        num_w, den_w = smooth(spec * w, 8 * window), smooth(w, 8 * window)
        glob = (spec * w).sum() / cp.maximum(w.sum(), 1)
        wide = cp.where(den_w > 1e-3, num_w / cp.maximum(den_w, 1e-3), glob)
        return cp.where(den > 0.1, num / cp.maximum(den, 0.1), wide)

    for ii in range(n_iter + 1):
        bp = masked_mean(w)
        if ii == n_iter:
            break
        resid = spec - bp
        good = w > 0
        if int(good.sum()) < 2:
            break
        med = cp.median(resid[good])
        sig = MAD_TO_STD * cp.median(cp.abs(resid[good] - med))
        # Floor for (near) noise-free data, where the MAD can be exactly zero
        sig = cp.maximum(sig, 1e-6 * cp.abs(cp.median(spec[good])) + 1e-30)
        w = w * (cp.abs(resid - med) <= clip_sigma * sig)
    return bp


def normalize(data_array: DataArray, mask: cp.ndarray=None, poly_fit: int=0,
              bandpass: str=None, bandpass_n_points: int=10000, bandpass_window: int=None,
              noise: str='std'):
    """ Apply normalization on GPU

    Converts data into units of S/N: normalized = (data - level(f)) / scale(f).

    Bandpass options:
        None / 'poly' (default): subtract a polynomial of degree poly_fit (0 = no fit)
            fitted to the time-averaged spectrum, then subtract the mean and divide by
            the std. Works well when a gulp is small compared to a coarse channel.
        'moving_average': divide by a robust moving average of the time-averaged
            spectrum, then normalise by the noise of the flattened data. Because the
            data are divided by the bandpass, the noise is uniform across the band even
            where the gain varies. The window holds bandpass_n_points data points
            (window = bandpass_n_points / N_time channels), so the fractional error on
            the bandpass estimate is ~1/sqrt(bandpass_n_points) of the noise
            (1% for the default 10,000).

    Noise options:
        'std': mean and standard deviation (legacy)
        'mad': median and 1.4826 * median absolute deviation (robust to RFI)

    Args:
        data (DataArray): Data to preprocess (time, beam_id, frequency)
        mask (cp.array): 1D Channel mask for RFI flagging (True = flagged)
        poly_fit (int): Fit polynomial of degree N, 0 = no fit ('poly' bandpass only)
        bandpass (str): None/'poly' or 'moving_average'
        bandpass_n_points (int): Data points per moving-average window ('moving_average' only)
        bandpass_window (int): Moving-average window in channels; overrides bandpass_n_points
        noise (str): 'std' or 'mad'

    Returns: data_array (DataArray): Normalized data. data_array.attrs['preprocess'] holds
        'mean', 'std': per-beam level and noise in input units (scalars)
        'level', 'scale': per-beam, per-channel arrays such that
                          input = normalized * scale + level
        'flagged_fraction', and 'n_poly'/'poly_coeffs' when a polynomial was fitted.
    """
    logger.debug(f"normalize: poly_fit={poly_fit}, bandpass={bandpass}, noise={noise}")
    if bandpass not in (None, 'poly', 'moving_average'):
        raise ValueError(f"Unknown bandpass method '{bandpass}': use None, 'poly' or 'moving_average'")
    t0 = time.time()

    # Get rid of NaNs - TODO: figure out why there are NaNs ...
    data_array.data = cp.nan_to_num(data_array.data)

    n_int, n_ifs, n_chan = data_array.data.shape

    # Setup 1D channel mask -- used for polynomial fitting
    if mask is None:
        mask = cp.zeros(n_chan, dtype='bool')

    N_masked = mask.sum()
    N_flagged = N_masked * n_ifs * n_int
    N_tot     = np.prod(data_array.data.shape)
    flag_fraction = float(N_flagged / N_tot)
    logger.debug(f"Flagged fraction: {flag_fraction:2.4f}")
    if flag_fraction > 0.2:
        logger.warning(f"High flagged fraction: {flag_fraction:2.3f}")
    if flag_fraction > 0.98:
        # Too little data left for statistics: ignore the mask rather than fail
        logger.critical(f"Too much data flagged: {flag_fraction:2.3f}. Ignoring flags for this gulp.")
        mask = cp.zeros(n_chan, dtype='bool')

    level = cp.zeros((n_ifs, n_chan), dtype=cp.float32)
    scale = cp.ones((n_ifs, n_chan), dtype=cp.float32)
    d_mean_ifs, d_std_ifs = cp.zeros(n_ifs), cp.zeros(n_ifs)
    if poly_fit > 0 and bandpass != 'moving_average':
        d_poly_ifs = cp.zeros((n_ifs, poly_fit + 1))

    t0p = time.time()
    x  = cp.arange(n_chan, dtype='float64')
    xc = cp.compress(~mask, x)
    for ii in range(n_ifs):
        d    = data_array.data[:, ii]
        spec = d.mean(axis=0)

        if bandpass == 'moving_average':
            # Window in channels so that each bandpass value averages ~bandpass_n_points samples
            window = bandpass_window or int(np.ceil(bandpass_n_points / n_int))
            window = int(min(max(window, 3), n_chan))
            bp = moving_average_bandpass(spec, window, mask=mask)
            bp = cp.where(bp > 0, bp, cp.nan)       # guard against zero / negative gain
            if bool(cp.isnan(bp).all()):
                logger.critical("normalize: bandpass estimate is non-positive everywhere; using unity")
                bp = cp.ones_like(bp)
            bp = cp.nan_to_num(bp, nan=float(cp.nanmedian(bp)))

            rel = d / bp.astype(cp.float32) - 1.0          # fractional deviation from bandpass
            centre, spread = _robust_stats(cp.compress(~mask, rel, axis=1), noise)
            if float(spread) == 0:
                logger.critical("normalize: zero noise estimate, leaving data unscaled")
                spread = cp.asarray(1.0)
            level[ii] = bp * (1.0 + centre)
            scale[ii] = bp * spread
            d_mean_ifs[ii] = cp.mean(bp)
            d_std_ifs[ii]  = cp.mean(bp) * spread
            data_array.data[:, ii] = (rel - centre) / spread
        else:
            fit = cp.zeros(n_chan, dtype='float64')
            if poly_fit > 0:
                dfit = cp.compress(~mask, spec)
                try:
                    poly_coeffs = cp.polyfit(xc, dfit, poly_fit)
                    fit = cp.poly1d(poly_coeffs)(x)
                except TypeError:
                    # WAR for TypeError: expected non-empty vector for x
                    logger.critical(f"Error encountered in poly fitting!")
                    poly_coeffs = cp.zeros(poly_fit + 1)
                d_poly_ifs[ii] = poly_coeffs
                # Subtract in float64 then store float32, as the original implementation did
                d = (d - fit).astype(cp.float32)

            if noise == 'mad':
                dmean, dstd = _robust_stats(cp.compress(~mask, d, axis=1), noise)
            else:
                # Legacy estimate: mean of time-averaged spectrum, variance about it
                # (float32 time-mean minus fit, as the original in-place float32 subtraction)
                dmean = cp.nanmean(cp.compress(~mask, (spec - fit).astype(cp.float32)))
                dvar  = cp.nanmean(cp.compress(~mask, cp.nanmean((d - dmean)**2, axis=0)))
                dstd  = cp.sqrt(dvar)
            if float(dstd) == 0:
                logger.critical("normalize: zero noise estimate (constant data?), leaving data unscaled")
                dstd = cp.asarray(1.0)
            d_mean_ifs[ii] = dmean
            d_std_ifs[ii]  = dstd
            level[ii] = fit + dmean
            scale[ii] = dstd
            data_array.data[:, ii] = (d - dmean) / dstd

    t1p = time.time()
    logger.debug(f"Mean+Std time: {(t1p-t0p)*1e3:2.2f}ms")

    # Add means and STDEV as attributes to data array
    pp_dict = {'mean': d_mean_ifs,
               'std': d_std_ifs,
               'level': level,
               'scale': scale,
               'flagged_fraction': flag_fraction,
               'bandpass': bandpass or 'poly',
               'noise': noise,
               }
    if poly_fit > 0 and bandpass != 'moving_average':
        pp_dict['n_poly'] = poly_fit
        pp_dict['poly_coeffs'] = d_poly_ifs

    # Attach preprocessing data to data array
    data_array.attrs['preprocess'] = pp_dict

    t1 = time.time()
    logger.debug(f"Normalisation time: {(t1-t0)*1e3:2.2f}ms")

    return data_array
