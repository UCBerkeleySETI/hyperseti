from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .data_array import DataArray
from .gpu import require_cupy
from .log import get_logger
from .rfi import n_accumulations

logger = get_logger('hyperseti.kurtosis')

if TYPE_CHECKING:
    import cupy as cp


def spectral_kurtosis(x: DataArray) -> cp.ndarray:
    """GPU Generalized Spectral Kurtosis estimator.

    Computes the generalized SK estimator of Nita & Gary (2010) along the time axis,
    with the number of accumulations per sample taken from ``rfi.n_accumulations``.

    Args:
        x (DataArray): Data to compute SK on, shape (time, beam_id, frequency). Must be
            CuPy-backed.

    Returns:
        cp.ndarray: SK estimate per channel, shape (beam_id, frequency) with length-1 axes
        squeezed. NaN where the channel sums to zero, or everywhere if there is only one
        time step.
    """
    cp = require_cupy("spectral_kurtosis")
    N_acc = n_accumulations(x)
    logger.debug(f'rescaling SK by {N_acc}')

    n = x.data.shape[0]
    if n <= 1:
        out = cp.full(x.data.shape[1:], cp.nan, dtype=cp.float64)
        return out.squeeze()

    d64 = x.data.astype(cp.float64, copy=False)
    x_sum = cp.sum(d64, axis=0)
    x2_sum = cp.sum(d64 * d64, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        sk = (N_acc * n + 1.0) / (n - 1.0) * (n * (x2_sum / (x_sum * x_sum)) - 1.0)
    sk = cp.where(x_sum != 0, sk, cp.nan)
    return sk.squeeze()


def sk_flag(data_array: DataArray, n_sigma: float | None = None,
            n_sigma_upper: float = 10, n_sigma_lower: float = 10,
            flag_upper: bool = True, flag_lower: bool = True,
            pad_mask: bool = True) -> cp.ndarray:
    """Apply spectral kurtosis flagging.

    Thresholds are set in log2(SK), using the Nita & Gary (2010) variance of the
    generalized SK estimator for the number of time steps and accumulations.

    Args:
        data_array (DataArray): Data with shape (N_timestep, N_beam, N_channel), CuPy-backed.
        n_sigma (float or None): Number of std above/below to flag; if set, overrides
            n_sigma_upper and n_sigma_lower.
        n_sigma_upper (float): Number of stdev above SK estimate to flag (upper bound).
        n_sigma_lower (float): Number of stdev below SK estimate to flag (lower bound).
        flag_upper (bool): Flag channels with large SK (highly variable signals).
        flag_lower (bool): Flag channels with small SK (very stable signals). Channels
            with a non-finite or non-positive SK are also flagged when this is set.
        pad_mask (bool): Mask either side of a masked value along frequency (e.g. 00100 -> 01110).

    Returns:
        cp.ndarray: Boolean mask (True = flagged), 1D (N_channel,) for single beam,
        2D (N_beam, N_channel) for multi-beam.

    Raises:
        ValueError: if the data have fewer than 2 time steps.
        RuntimeError: if both flag_upper and flag_lower are False.
    """
    cp = require_cupy("sk_flag")
    if n_sigma is not None:
        n_sigma_lower = n_sigma
        n_sigma_upper = n_sigma

    M = data_array.data.shape[0]
    if M <= 1:
        raise ValueError("sk_flag requires at least 2 timesteps")
    if not flag_upper and not flag_lower:
        raise RuntimeError("No flags to process: need to flag upper and/or lower!")

    N_acc = n_accumulations(data_array)
    sk = spectral_kurtosis(data_array)

    # Nita & Gary (2010) generalized SK variance -> log2 mean and stdev
    mu2 = (4.0 * M * M * N_acc * (N_acc + 1.0)) / (
        (M - 1.0) * (M * N_acc + 2.0) * (M * N_acc + 3.0)
    )
    std_log = np.sqrt(mu2) / np.log(2.0)
    mean_log = -mu2 / (2.0 * np.log(2.0))

    log_sk = cp.log2(cp.where(sk > 0, sk, cp.nan))
    mask = cp.zeros(sk.shape, dtype=cp.bool_)
    if flag_upper:
        mask |= log_sk > mean_log + (std_log * n_sigma_upper)
    if flag_lower:
        mask |= (log_sk < mean_log - (std_log * n_sigma_lower)) | (~cp.isfinite(log_sk))

    if pad_mask and mask.shape[-1] > 1:
        # Copy before ORing to avoid overlapping-slice GPU data races, and pad only along frequency (-1)
        padded = mask.copy()
        padded[..., 1:] |= mask[..., :-1]
        padded[..., :-1] |= mask[..., 1:]
        mask = padded
    return mask
