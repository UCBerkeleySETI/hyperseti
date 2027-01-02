"""Normalization to S/N units, with optional bandpass flattening (``preprocess.normalize``)."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from ...core.data_array import DataArray
from ...utils.cutout import normalize_cutout
from ...utils.gpu import array_module, to_numpy
from ...utils.log import get_logger
from ...utils.stats import MAD_TO_STD, n_accumulations, robust_stats
from .bandpass import moving_average_bandpass, moving_median_bandpass

logger = get_logger('hyperseti.normalize')

if TYPE_CHECKING:
    import cupy

# Multiplicative local bandpass estimators sharing window/centre/spread metadata
_LOCAL_BANDPASS_METHODS = ('moving_average', 'moving_median')


def _mean_above_median(level: float, spread: float) -> float:
    """Mean minus median of noise with the given level and standard deviation, in the same units.

    Noise power averaged over N_acc spectra follows a gamma distribution, which is skewed: its mean lies
    ``level / (3 N_acc)`` above its median, and N_acc is ``(level / spread)**2``. The difference is small
    (0.033 standard deviations for N_acc = 102) but adds up along drift paths, to an S/N of 0.7 for
    16 x 26 pixels. The median itself is still the better estimate to start from, as interference
    hardly moves it.

    Returns 0 if the spread is not below the level. Noise power always has a smaller one, so such data
    are something else (already normalized, for example), and nothing is known about their skew.
    """
    return spread * spread / (3.0 * level) if 0 < spread < level else 0.0


# Blocks used to find the noise of the quiet parts of a gulp. They are small to fit between interfering signals.
# With 1024 samples each, such a low quantile of them lies about 8% below the noise, within a noise_cap of 1.1;
# data with few time steps need wider blocks for that.
_QUIET_BLOCK_CHANNELS = 64
_QUIET_BLOCK_SAMPLES = 1024
_QUIET_MIN_BLOCKS = 64
_QUIET_QUANTILE = 0.02


def _limit_spread(rel: np.ndarray | cupy.ndarray, spread: float, radiometer: float, noise_cap: float) -> float:
    """Noise spread of a gulp, limited to ``noise_cap`` times that of its quiet parts.

    One spread is used for a whole gulp. Where interference fills much of the gulp it raises even the median
    absolute deviation, by up to 3 times in GBT L-band data, and lowers the S/N of every signal by as much.
    The noise itself is found in the quietest short blocks of channels.

    The limit is never below the radiometer value, so blocks that are quiet for another reason (such as lost
    data) do not raise the S/N. The blocks in turn protect data whose noise is above the radiometer value
    throughout, such as a single polarization, for which N_acc is half of what ``n_accumulations`` gives.

    Args:
        rel (np.ndarray or cp.ndarray): Unflagged data divided by the bandpass, shape (time, channel).
        spread (float): Spread of all of ``rel``.
        radiometer (float): Spread expected from the radiometer equation, 1 / sqrt(N_acc).
        noise_cap (float): Largest spread, relative to that of the quiet parts.

    Returns:
        float: The limited spread; ``spread`` itself if there are too few channels to tell.
    """
    if not spread > noise_cap * radiometer:     # the limit cannot be lower than this: nothing to measure
        return spread
    n_time, n_chan = rel.shape
    width = max(_QUIET_BLOCK_CHANNELS, -(-_QUIET_BLOCK_SAMPLES // n_time))
    n_block = n_chan // width
    if n_block < _QUIET_MIN_BLOCKS:
        return spread
    xp = array_module(rel)
    blocks = rel[:, :n_block * width].reshape(n_time, n_block, width)
    blocks = blocks.transpose(1, 0, 2).reshape(n_block, -1)
    centre = xp.median(blocks, axis=1, keepdims=True)
    block_spread = MAD_TO_STD * to_numpy(xp.median(xp.abs(blocks - centre), axis=1))
    quiet = float(np.quantile(block_spread, _QUIET_QUANTILE))
    return min(spread, noise_cap * max(quiet, radiometer))


_GPU_FUSED_KERNELS = None


def _get_gpu_fused_kernels():
    """Lazily compile fused CuPy elementwise helpers (keeps module CPU-only safe)."""
    global _GPU_FUSED_KERNELS
    if _GPU_FUSED_KERNELS is None:
        from ...utils.gpu import cp

        @cp.fuse()
        def _rel_all_good(d, safe_bp):
            return d / safe_bp - cp.float32(1.0)

        @cp.fuse()
        def _scale_all_good(rel, shift_t, inv_spread):
            return (rel - shift_t) * inv_spread

        _GPU_FUSED_KERNELS = (_rel_all_good, _scale_all_good)
    return _GPU_FUSED_KERNELS


def normalize(data_array: DataArray, mask: np.ndarray | cupy.ndarray | None = None,
              poly_fit: int = 0, bandpass: str | None = None, bandpass_n_points: int = 10000,
              bandpass_window: int | None = None, noise: str = 'mad',
              bandpass_n_iter: int = 3, bandpass_clip_sigma: float = 5.0,
              noise_cap: float | None = 1.1) -> DataArray:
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
            deviation, default) or 'std' (mean and standard deviation). With 'mad', the
            level is the median plus the amount by which the mean of noise power exceeds
            it (_mean_above_median), so that noise sums to zero along drift paths.
        bandpass_n_iter (int): for 'moving_average', number of sigma-clipping passes.
        bandpass_clip_sigma (float): for 'moving_average', clipping threshold in robust
            standard deviations.
        noise_cap (float or None): for 'moving_average' and 'moving_median' with 'mad', the
            largest noise scale of a gulp relative to that of its quiet parts, which keeps
            crowded interference from lowering the S/N of everything else (_limit_spread).
            None means no limit.

    Returns:
        DataArray: the same data_array, normalized in place.

    Raises:
        ValueError: for an unknown bandpass method or noise estimator, an invalid
            noise_cap, or a mask of the wrong shape.
    """
    logger.debug(f"normalize: poly_fit={poly_fit}, bandpass={bandpass}, noise={noise}")
    if bandpass not in (None, 'poly', *_LOCAL_BANDPASS_METHODS):
        raise ValueError(
            f"Unknown bandpass method '{bandpass}': use None, 'poly', 'moving_average' or 'moving_median'"
        )
    if noise not in ('std', 'mad'):
        raise ValueError(f"Unknown noise estimator '{noise}': use 'std' or 'mad'")
    if noise_cap is not None and (isinstance(noise_cap, bool) or not np.isfinite(noise_cap) or noise_cap < 1):
        raise ValueError(f"noise_cap must be a finite number >= 1 or None, got {noise_cap!r}")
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
            logger.warning(f"Too much data flagged (beam {ii}: {flag_fraction_ifs[ii]:2.3f}). Ignoring flags for this gulp.")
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
                logger.warning("normalize: bandpass estimate is non-positive everywhere; using unity")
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
            centre, spread = robust_stats(unflagged_rel, noise)

            # Single batched D2H read for (centre, spread, t_mean) on GPU
            stats_np = to_numpy(xp.concatenate([
                xp.asarray([centre, spread], dtype=xp.float64),
                t_mean[:, 0].astype(xp.float64),
            ]))
            centre_val = float(stats_np[0])
            spread_val = float(stats_np[1])
            if spread_val == 0.0 or not np.isfinite(spread_val):
                logger.warning("normalize: zero noise estimate, leaving data unscaled")
                spread_val = 1.0
            elif noise == 'mad' and noise_cap is not None:
                limited = _limit_spread(unflagged_rel, spread_val, n_accumulations(data_array) ** -0.5,
                                        float(noise_cap))
                if limited < spread_val:
                    logger.debug(f"normalize: noise of beam {ii} limited from {spread_val:.4f} to {limited:.4f}")
                    spread_val = limited
            if noise == 'mad':
                centre_val += _mean_above_median(1.0 + centre_val, spread_val)      # rel has a level of 1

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
                    logger.error("Error encountered in poly fitting!")
                    poly_coeffs = xp.zeros(poly_fit + 1)
                    fit = xp.zeros(n_chan, dtype='float64')
                d_poly_ifs[ii] = poly_coeffs
                d = (d - fit).astype(xp.float32)

            if noise == 'mad':
                dmean, dstd = robust_stats(xp.compress(~mask_b, d, axis=1), noise)
                # The fit has been subtracted from d, so it is part of the level
                dmean = dmean + xp.float32(_mean_above_median(float(xp.mean(fit) if use_poly else 0.0) + float(dmean),
                                                              float(dstd)))
                d_centered = d - dmean
            else:
                spec_resid = (spec - fit).astype(xp.float32) if use_poly else spec.astype(xp.float32, copy=False)
                dmean = xp.nanmean(xp.compress(~mask_b, spec_resid))
                d_centered = d - dmean
                dvar = xp.nanmean(xp.compress(~mask_b, xp.nanmean(d_centered * d_centered, axis=0)))
                dstd = xp.sqrt(dvar)

            if float(dstd) == 0 or not np.isfinite(float(dstd)):
                logger.warning("normalize: zero noise estimate (constant data?), leaving data unscaled")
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


__all__ = ['normalize', 'normalize_cutout']
