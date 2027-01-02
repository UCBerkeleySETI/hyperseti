"""Bandpass estimators for ``preprocess.normalize.bandpass``: moving average and moving median."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...utils.bandpass import (
    fill_and_extrapolate,
    moving_average_bandpass,
    moving_median_bandpass_cpu,
)
from ...utils.gpu import array_module, is_cupy_array

if TYPE_CHECKING:
    import cupy

# Widest window of the GPU moving median (kernels.median_filter.MAX_SHARED_MEDIAN_WINDOW)
MAX_GPU_MEDIAN_WINDOW = 8192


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

    window_eff = max(int(window), 1)
    if is_cupy_array(spec) and spec.dtype == xp.float32 and window_eff <= MAX_GPU_MEDIAN_WINDOW:
        if mask is None:
            good_idx, good_vals = None, spec
        else:
            good_idx = xp.flatnonzero(~xp.asarray(mask, dtype=bool))
            good_vals = spec[good_idx]
        n_good = int(good_vals.shape[0])
        if n_good == 0:
            return xp.zeros(n, dtype=xp.float64)
        if window_eff >= n_good:
            return xp.full(n, float(xp.median(good_vals.astype(xp.float64))), dtype=xp.float64)
        from ...kernels.median_filter import median_filter_1d_gpu
        bp_good = median_filter_1d_gpu(good_vals, window_eff).astype(xp.float64)
        return fill_and_extrapolate(bp_good, good_idx, n, window_eff)

    return moving_median_bandpass_cpu(spec, window_eff, mask=mask)


__all__ = [
    'MAX_GPU_MEDIAN_WINDOW',
    'moving_average_bandpass',
    'moving_median_bandpass',
]
