""" IQRM flagging (Morello et al. 2022), vectorised for CuPy and NumPy

IQRM (inter-quartile range mitigation) flags channels whose value of a per-channel
statistic is high compared with their neighbours. For each lag k in +-1, +-2, ... up to
``radius`` (geometric steps of 1.5), it forms the lagged differences x[i] - x[i - k] and
marks the high outliers by Tukey's rule (more than ``threshold`` sigma above the median,
with sigma = IQR / 1.349). Each outlier is a vote cast by channel j = i - k (clipped to
the band) against channel i. Channel i is flagged when one of the channels that voted
against it cast fewer votes in total than i received.

This module follows the reference implementation (``iqrm`` package by V. Morello, MIT
licence, version 0.2.0) step for step, including how lags, band edges and duplicate votes
are handled, but replaces its Python vote loop by array operations, so it runs on the GPU
for millions of channels.

The statistic is per channel and gain invariant, so lags can span the bandpass shape:

* ``sk``: log2 of the spectral kurtosis over time. IQRM only flags high values, but SK is
  high for intermittent RFI and low for steady tones, so IQRM runs twice, on +log2 SK and
  on -log2 SK, and the flags are combined. (Folding to |log2 SK| instead skews the lagged
  differences and raises the false-flag rate.)
* ``cv``: the coefficient of variation, std / mean over time (one-sided).

On Gaussian noise, IQRM at the default threshold of 3 flags about 0.7% of channels per
run, so about 1.5% with ``sk``. Flags only keep channels out of the normalization
statistics, so this costs little.

Channels whose statistic is not finite are flagged and cast no votes (the reference's
``ignorechans``). IQRM puts a locally adaptive threshold on the statistic, so with
``statistic: sk`` it is largely redundant next to the ``sk`` method.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import numpy as np

from ....utils.gpu import array_module

if TYPE_CHECKING:
    import cupy as cp

    from ....core.data_array import DataArray

STATISTICS = ('sk', 'cv')


def genlags(radius: int, geofactor: float = 1.5) -> Iterator[int]:
    """Lags +-1, +-2, ... up to ``radius``, growing geometrically by ``geofactor``.

    Args:
        radius (int): Largest lag.
        geofactor (float): Growth factor between successive lags (at least +1).

    Yields:
        int: lag, then -lag.
    """
    lag = 1
    while lag <= radius:
        yield lag
        yield -lag
        lag = max(int(geofactor * lag), lag + 1)


def iqrm_mask(x: np.ndarray | cp.ndarray, radius: int = 5, threshold: float = 3.0,
              ignorechans: np.ndarray | cp.ndarray | None = None) -> np.ndarray | cp.ndarray:
    """IQRM mask of a 1D per-channel statistic (CPU or GPU).

    Args:
        x (np.ndarray or cp.ndarray): Statistic per channel; high values are bad.
        radius (int): Largest lag, in channels.
        threshold (float): Outlier threshold in Gaussian sigma (IQR / 1.349).
        ignorechans (array or None): Boolean mask or indices of channels to leave out;
            they cast no votes and are flagged.

    Returns:
        Boolean mask (True = flagged) on the backend of ``x``.

    Raises:
        ValueError: if radius or threshold is not positive.
    """
    if radius <= 0:
        raise ValueError(f"iqrm: radius must be > 0, got {radius}")
    if threshold <= 0:
        raise ValueError(f"iqrm: threshold must be > 0, got {threshold}")
    xp = array_module(x)
    x = xp.array(x, dtype=xp.float64)
    if ignorechans is not None:
        x[ignorechans] = np.nan
    n = int(x.shape[0])
    idx = xp.arange(n, dtype=xp.int64)

    keys = []
    for lag in genlags(int(radius)):
        # x[i] - x[i - lag], with indices outside the band clamped to its first / last channel
        j = xp.clip(idx - lag, 0, n - 1)
        d = x - x[j]
        finite = d[xp.isfinite(d)]
        if finite.size == 0:
            continue
        q1, med, q3 = (float(v) for v in xp.percentile(finite, xp.asarray([25.0, 50.0, 75.0])))
        outlier = (d - med) > threshold * (q3 - q1) / 1.349      # False for NaN
        # Vote by channel j against channel i, as one int64 key per (i, j) pair
        keys.append(idx[outlier] * n + j[outlier])

    mask = xp.zeros(n, dtype=bool)
    if keys:
        pairs = xp.unique(xp.concatenate(keys))                 # each (i, j) vote counted once
        i_vote, j_vote = pairs // n, pairs % n
        cast = xp.bincount(j_vote, minlength=n)                 # votes cast by each channel
        received = xp.bincount(i_vote, minlength=n)             # votes received by each channel
        flagged = cast[j_vote] < received[i_vote]
        mask[i_vote[flagged]] = True
    if ignorechans is not None:
        mask[ignorechans] = True
    return mask


def channel_statistic(data_array: DataArray, statistic: str = 'sk') -> np.ndarray | cp.ndarray:
    """Per-channel IQRM statistic, shape (N_beam, N_channel) on the data's backend.

    Args:
        data_array (DataArray): Data with shape (N_timestep, N_beam, N_channel), N_timestep >= 2.
        statistic (str): 'sk' (log2 SK) or 'cv' (std / mean over time).

    Returns:
        Float array (N_beam, N_channel); NaN where the statistic is undefined.

    Raises:
        ValueError: unknown statistic.
    """
    from .kurtosis import spectral_kurtosis

    xp = array_module(data_array.data)
    if statistic == 'sk':
        sk = xp.asarray(spectral_kurtosis(data_array), dtype=xp.float64)
        sk = sk.reshape(-1, sk.shape[-1])
        return xp.log2(xp.where(sk > 0, sk, np.nan))
    if statistic == 'cv':
        d = data_array.data.astype(xp.float64)
        mean = d.mean(axis=0)
        std = d.std(axis=0, ddof=1)
        return xp.where(mean > 0, std / xp.where(mean > 0, mean, 1.0), np.nan)
    raise ValueError(f"iqrm: statistic must be one of {list(STATISTICS)}, got {statistic!r}")


def iqrm(data_array: DataArray, statistic: str = 'sk', radius: int | str = 'auto',
         threshold: float = 3.0) -> np.ndarray | cp.ndarray:
    """IQRM channel flags (a ``preprocess.flagging`` method).

    Args:
        data_array (DataArray): Data with shape (N_timestep, N_beam, N_channel); needs
            N_timestep >= 2.
        statistic (str): Per-channel statistic: 'sk' or 'cv' (see the module notes).
        radius (int or 'auto'): Largest lag in channels ('auto': N_channel // 10).
        threshold (float): Outlier threshold in Gaussian sigma.

    Returns:
        Boolean channel mask (True = flagged): (N_channel,) for one beam, else
        (N_beam, N_channel), on the data's backend.

    Raises:
        ValueError: fewer than 2 time steps, or an unknown statistic.
    """
    if data_array.data.shape[0] < 2:
        raise ValueError("iqrm requires at least 2 timesteps")
    xp = array_module(data_array.data)
    stat = channel_statistic(data_array, statistic)
    n_beam, n_chan = stat.shape
    if radius == 'auto' or radius is None:
        radius = max(n_chan // 10, 1)
    out = xp.zeros((n_beam, n_chan), dtype=bool)
    signs = (1.0, -1.0) if statistic == 'sk' else (1.0,)     # SK is bad when high or low
    for b in range(n_beam):
        ignore = ~xp.isfinite(stat[b])
        for sign in signs:
            out[b] |= iqrm_mask(sign * stat[b], radius=int(radius), threshold=float(threshold),
                                ignorechans=ignore)
    return out[0] if n_beam == 1 else out


__all__ = ['STATISTICS', 'channel_statistic', 'genlags', 'iqrm', 'iqrm_mask']
