""" SumThreshold flagging (Offringa et al. 2010), reduced to a channel mask

SumThreshold looks for runs of samples whose mean is high, with a threshold that falls as
the run gets longer: for window M = 1, 2, 4, ... the threshold is
``chi_M = threshold / rho ** log2(M)``. Each pass leaves the samples flagged by earlier
passes out of the window means, and flags all M samples of a window whose mean exceeds
chi_M in absolute value (as AOFlagger does).

Here it runs on the residual of each (time, channel) sample from a smooth bandpass, in
robust sigma, so steady narrowband tones, broadband bursts and drop-outs all stand out.
Flagging in hyperseti makes a *channel* mask for the normalization statistics, so the 2D
flags are reduced to channels: a channel is flagged when more than ``max_frac_chan`` of
its samples are flagged. A steady tone (flagged in every integration) is masked; a burst
in one integration across the band is not, because it covers only 1 / N_time of each
channel.

``axes`` chooses the direction of the windows. 'frequency' (the default) sums across
channels at each time; 'time' sums along each channel, and 'both' does both. Summing
along time also flags channels crossed by a slowly drifting signal, which then gets
``flag_frac`` near 1 (``hyperseti_check_config`` warns about it).

On the GPU each pass is one CUDA kernel (``hyperseti.kernels.sumthreshold``); on NumPy
arrays it uses ``sumthreshold_pass_numpy``, which gives the same flags.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ....utils.gpu import array_module
from ....utils.log import get_logger
from ....utils.stats import MAD_TO_STD

if TYPE_CHECKING:
    import cupy as cp

    from ....core.data_array import DataArray

logger = get_logger('hyperseti.flagging.sumthreshold')

AXES = ('frequency', 'time', 'both')


def sumthreshold_pass_numpy(z: np.ndarray, mask_in: np.ndarray, window: int, chi: float) -> np.ndarray:
    """One SumThreshold pass along the last axis of a 2D NumPy array (reference version).

    Args:
        z (np.ndarray): (n_rows, n_cols) data in units of the noise.
        mask_in (np.ndarray): (n_rows, n_cols) boolean flags from earlier passes; their
            samples are left out of the window means.
        window (int): Window length M (samples).
        chi (float): Threshold on the absolute window mean.

    Returns:
        np.ndarray: New boolean mask: ``mask_in`` plus every window whose mean exceeds chi.
    """
    z = np.asarray(z, dtype='float64')
    mask_in = np.asarray(mask_in, dtype=bool)
    n_rows, n_cols = z.shape
    m = int(window)
    if m > n_cols or n_rows == 0:
        return mask_in.copy()
    # Window sums of the unflagged samples and their counts, from cumulative sums
    zero = np.zeros((n_rows, 1))
    cs = np.concatenate([zero, np.cumsum(np.where(mask_in, 0.0, z), axis=1)], axis=1)
    cc = np.concatenate([zero, np.cumsum(~mask_in, axis=1)], axis=1)
    s = cs[:, m:] - cs[:, :-m]
    c = cc[:, m:] - cc[:, :-m]
    hit = (c > 0) & (np.abs(s) > chi * c)               # (n_rows, n_cols - m + 1) window starts
    # Sample p is flagged if any window starting in [p - m + 1, p] hit
    hc = np.concatenate([zero, np.cumsum(hit, axis=1)], axis=1)
    p = np.arange(n_cols)
    lo = np.clip(p - m + 1, 0, hit.shape[1])
    hi = np.clip(p + 1, 0, hit.shape[1])
    return mask_in | ((hc[:, hi] - hc[:, lo]) > 0)


def _pass(z, mask, window: int, chi: float):
    """One pass on the data's backend."""
    if array_module(z) is np:
        return sumthreshold_pass_numpy(z, mask, window, chi)
    from ....kernels.sumthreshold import sumthreshold_pass_gpu
    return sumthreshold_pass_gpu(z, mask, window, chi)


def sumthreshold_mask(z: np.ndarray | cp.ndarray, mask: np.ndarray | cp.ndarray | None = None,
                      window_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32),
                      threshold: float = 6.0, rho: float = 1.5, axes: str = 'frequency') -> np.ndarray | cp.ndarray:
    """SumThreshold flags of a 2D (time, channel) array in units of the noise.

    Args:
        z (np.ndarray or cp.ndarray): (n_time, n_chan) residuals in units of the noise.
        mask (np.ndarray or cp.ndarray): Initial boolean flags (same shape), or None.
        window_sizes (sequence of int): Window lengths M, run in this order.
        threshold (float): chi_1, the threshold for M = 1.
        rho (float): Threshold decay: chi_M = threshold / rho ** log2(M).
        axes (str): 'frequency' (windows across channels), 'time' (along channels) or 'both'.

    Returns:
        Boolean (n_time, n_chan) mask on the backend of ``z``.

    Raises:
        ValueError: unknown ``axes``.
    """
    if axes not in AXES:
        raise ValueError(f"sumthreshold: axes must be one of {list(AXES)}, got {axes!r}")
    xp = array_module(z)
    z = xp.ascontiguousarray(z, dtype=xp.float32)
    mask = xp.zeros(z.shape, dtype=bool) if mask is None else xp.asarray(mask, dtype=bool).copy()
    for m in window_sizes:
        chi = float(threshold) / float(rho) ** math.log2(int(m))
        if axes in ('frequency', 'both'):
            mask = _pass(z, mask, int(m), chi)
        if axes in ('time', 'both'):
            mask = xp.ascontiguousarray(_pass(xp.ascontiguousarray(z.T), xp.ascontiguousarray(mask.T),
                                              int(m), chi).T)
    return mask


def sumthreshold(data_array: DataArray, axes: str = 'frequency', threshold: float = 6.0, rho: float = 1.5,
                 window_sizes: Sequence[int] = (1, 2, 4, 8, 16, 32), window_size: int | str = 'auto',
                 max_frac_chan: float = 0.5) -> np.ndarray | cp.ndarray:
    """SumThreshold channel flags (a ``preprocess.flagging`` method).

    For each beam, the residual ``data / bandpass - 1`` is taken from a moving-median
    bandpass of the time-averaged spectrum (``window_size`` channels), scaled to robust
    sigma (1.4826 x MAD), and passed to sumthreshold_mask. Channels with more than
    ``max_frac_chan`` of their samples flagged are returned as flagged.

    Args:
        data_array (DataArray): Data with shape (N_timestep, N_beam, N_channel).
        axes (str): 'frequency', 'time' or 'both' (see the module notes).
        threshold (float): chi_1 in robust sigma.
        rho (float): Threshold decay per doubling of the window.
        window_sizes (sequence of int): SumThreshold windows, in samples.
        window_size (int or 'auto'): Moving-median bandpass window in channels
            ('auto': ceil(10000 / N_timestep), as for normalization).
        max_frac_chan (float): Flag a channel when more than this fraction of its samples
            is flagged.

    Returns:
        Boolean channel mask (True = flagged): (N_channel,) for one beam, else
        (N_beam, N_channel), on the data's backend.
    """
    from ..bandpass import moving_median_bandpass

    data = data_array.data
    xp = array_module(data)
    n_time, n_beam, n_chan = data.shape
    if window_size == 'auto' or window_size is None:
        window_size = int(math.ceil(10000 / max(n_time, 1)))
    window = int(min(max(int(window_size), 3), n_chan))
    out = xp.zeros((n_beam, n_chan), dtype=bool)
    for b in range(n_beam):
        d = data[:, b, :].astype(xp.float32)
        bp = moving_median_bandpass(d.mean(axis=0), window)
        good = xp.isfinite(bp) & (bp > 0)
        r = d / xp.where(good, bp, 1.0)[None, :].astype(xp.float32) - 1.0
        bad = ~xp.isfinite(r) | ~good[None, :]
        vals = r[~bad]
        if vals.size == 0:
            out[b] = True
            continue
        med = xp.median(vals)
        sigma = MAD_TO_STD * xp.median(xp.abs(vals - med))
        if not bool(sigma > 0):
            logger.warning("sumthreshold: zero noise estimate; no channels flagged")
            continue
        z = xp.where(bad, 0.0, (r - med) / sigma).astype(xp.float32)
        flags = sumthreshold_mask(z, bad, window_sizes=window_sizes, threshold=threshold, rho=rho, axes=axes)
        out[b] = flags.mean(axis=0) > float(max_frac_chan)
    return out[0] if n_beam == 1 else out


__all__ = ['AXES', 'sumthreshold', 'sumthreshold_mask', 'sumthreshold_pass_numpy']
