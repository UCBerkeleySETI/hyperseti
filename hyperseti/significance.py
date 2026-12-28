"""Significance of dedoppler scores in gamma-distributed noise.

A pixel of a power spectrogram is a mean of N_acc squared magnitudes, so noise follows a gamma
distribution of shape N_acc and not a Gaussian. Sums along a drift path keep some of the skew: at
S/N 10 a path of 16 GBT high-resolution pixels has the false-alarm probability of 9.3 Gaussian
sigma. The functions here turn scores into that equivalent sigma. This puts two different
statistics on one scale, so that one threshold can be used for both:

* the *path sum*, the S/N that hyperseti has always used, which is best for steady tones;
* the *burst score*, ``sum_t max(z_t - cut, 0) / sqrt(T)`` over the T samples z_t of a path (in
  units of the noise). It counts only the samples that stand out, so a tone that is on for part
  of the scan is not diluted by the noise of the samples where it is off.

The burst score, its cut and quoting false-alarm probabilities as sigma follow octodrift (MIT
licence, Copyright (c) 2026 torlakciksahin). The calculation is hyperseti's own: it convolves the
distribution of one sample directly, for any number of samples.

This module needs only NumPy and SciPy.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import special

BURST_CUT = 2.2         # near the optimum for tones that are on in 2 to 8 of 16 samples
_MAX_BINS = 1 << 14     # length of the tabulated burst distribution
_LUT_MIN, _LUT_MAX = 0.25, 2.0**20      # range of the burst scores tabulated for the GPU


def _log_sf_gamma(x: np.ndarray, shape: np.ndarray | float) -> np.ndarray:
    """log P(X > x) for a gamma variable of the given shape and unit scale."""
    x, shape = np.broadcast_arrays(np.asarray(x, dtype='float64'), np.asarray(shape, dtype='float64'))
    x = np.clip(x, 1e-300, 1e200)       # an infinite S/N gives a very large sigma
    sf = special.gammaincc(shape, x)
    # Where the probability underflows, x is far above the shape and the first term of the
    # continued fraction of the incomplete gamma function is enough
    tail = shape * np.log(x) - x - special.gammaln(shape) - np.log(np.maximum(x + 1.0 - shape, 1.0))
    return np.where(sf > 1e-290, np.log(np.maximum(sf, 1e-300)), tail)


def median_offset(n_acc: float) -> float:
    """Mean minus median of a noise pixel, in units of its standard deviation.

    It is the mean of the noise that adds up in sums of pixels. For GBT high-resolution data
    (n_acc = 102) the difference is 0.033, so noise with a median of zero has a mean S/N of 0.13 in a
    path of 16 pixels, and of 0.7 in one of 16 x 26 pixels. ``normalize`` corrects for this.
    """
    return 1.0 / (3.0 * np.sqrt(n_acc))


def sum_sigma(snr: np.ndarray | float, n_acc: float, n_pixels: np.ndarray | float) -> np.ndarray:
    """Gaussian sigma with the false-alarm probability of a path-sum S/N.

    Args:
        snr (array or float): Sum of ``n_pixels`` normalized pixels over ``sqrt(n_pixels)``.
        n_acc (float): Accumulations per pixel (``rfi.n_accumulations``), the gamma shape of a pixel.
        n_pixels (array or float): Pixels in the sum, with equal weights: time samples times
            the width of the filter in channels.

    Returns:
        np.ndarray: Equivalent sigma (one-sided), for one trial.
    """
    shape = np.asarray(n_acc * np.asarray(n_pixels, dtype='float64'))
    return -special.ndtri_exp(np.minimum(_log_sf_gamma(shape + np.asarray(snr) * np.sqrt(shape), shape), -1e-12))


@lru_cache(maxsize=256)
def _burst_table(n_acc: float, n_time: int, cut: float) -> tuple[np.ndarray, np.ndarray]:
    """Burst scores and their equivalent sigma in gamma noise, up to 1.25 * cut * sqrt(n_time)."""
    # Bin width in units of the pixel noise: 0.02, or coarser if there are very many samples
    top = 1.25 * cut * n_time
    dv = max(0.02, top / _MAX_BINS)
    n_bin = int(np.ceil(top / dv)) + 1
    # Probability that max(z - cut, 0) of one sample rounds to each bin; bin 0 holds the rest
    edges = cut + (np.arange(1, n_bin + 1) - 0.5) * dv
    sf = np.exp(_log_sf_gamma(n_acc + edges * np.sqrt(n_acc), n_acc))
    one = np.concatenate([[1.0 - sf[0]], sf[:-1] - sf[1:]])
    # Distribution of the sum of n_time samples. Every term is positive, so direct convolution keeps
    # its relative precision however small the probability; an FFT would stop at about 1e-16.
    total, power, n = None, one, int(n_time)
    while n:
        if n & 1:
            total = power if total is None else np.convolve(total, power)[:n_bin]
        n >>= 1
        if n:
            power = np.convolve(power, power)[:n_bin]
    # Tail within the table; what lies beyond it is negligible except in the last bins, left out below
    tail = np.cumsum(total[::-1])[::-1]
    # P(score >= bin) includes the bin itself, so it belongs to the lower edge of the bin
    score = np.maximum(np.arange(n_bin) - 0.5, 0.0) * dv / np.sqrt(n_time)
    ok = tail > 1e-300
    ok[int(0.95 * n_bin):] = False
    sigma = -special.ndtri_exp(np.minimum(np.log(tail[ok]), -1e-12))
    return score[ok], np.maximum.accumulate(sigma)


def burst_sigma(score: np.ndarray | float, n_acc: float, n_time: int, cut: float = BURST_CUT) -> np.ndarray:
    """Gaussian sigma with the false-alarm probability of a burst score.

    For a very bright signal the burst score is the path sum less a constant (every sample is above
    the cut), and the most likely way for noise to reach it is the same. Beyond the table, sigma
    therefore follows that of the path sum with S/N ``score + cut * sqrt(n_time)``, joined to the
    end of the table.

    Args:
        score (array or float): ``sum_t max(z_t - cut, 0) / sqrt(n_time)``.
        n_acc (float): Gamma shape of a sample z_t: accumulations per pixel times pixels per sample.
        n_time (int): Number of time samples in the path.
        cut (float): Level that a sample must exceed to count, in units of its noise.

    Returns:
        np.ndarray: Equivalent sigma (one-sided), for one trial.
    """
    s = np.asarray(score, dtype='float64')
    x, y = _burst_table(float(n_acc), int(n_time), float(cut))
    offset = cut * np.sqrt(n_time)
    join = y[-1] - sum_sigma(x[-1] + offset, n_acc, n_time)
    beyond = s > x[-1]
    out = np.interp(s, x, y)
    if np.any(beyond):
        out = np.where(beyond, sum_sigma(np.maximum(s, x[-1]) + offset, n_acc, n_time) + join, out)
    return out


@lru_cache(maxsize=256)
def burst_lut(n_acc: float, n_time: int, cut: float, size: int = 512) -> np.ndarray:
    """``burst_sigma`` at ``size`` scores evenly spaced in log2 from 2**-2 to 2**20, for the GPU (float32)."""
    scores = np.exp2(np.linspace(np.log2(_LUT_MIN), np.log2(_LUT_MAX), size))
    return burst_sigma(scores, n_acc, n_time, cut).astype('float32')
