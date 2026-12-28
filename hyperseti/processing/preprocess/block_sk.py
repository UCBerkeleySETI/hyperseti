"""Block spectral kurtosis and broadband detection (``preprocess.block_sk``)

These follow seticore2 (broadband_detector.cpp, K. Houston). They work on normalized data, using the per-channel 'level' and 'scale'
arrays and the per-integration 'time_offset' that normalize() stores in
data_array.attrs['preprocess'], so that
    raw = (normalized + time_offset[beam, t]) * scale + level
Spectral kurtosis is scale invariant, so raw / scale = normalized + level / scale +
time_offset is used in place of the raw data.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import binary_dilation

from ...core.data_array import DataArray
from ...utils.gpu import array_module, to_numpy
from ...utils.log import get_logger
from ...utils.stats import n_accumulations

logger = get_logger('hyperseti.rfi')

if TYPE_CHECKING:
    import cupy as cp


def _clipped_mean_std(x: np.ndarray | cp.ndarray, n_pass: int = 3,
                      n_sigma: float = 3.0) -> tuple[np.ndarray | cp.ndarray, np.ndarray | cp.ndarray]:
    """Mean / std along last axis with one-sided (upper) sigma clipping, as seticore2."""
    xp = array_module(x)
    keep = xp.ones(x.shape, dtype=bool)
    for _ in range(n_pass):
        n = xp.maximum(keep.sum(axis=-1), 1)
        mean = (x * keep).sum(axis=-1) / n
        var = (((x - mean[:, None]) ** 2) * keep).sum(axis=-1) / xp.maximum(n - 1, 1)
        std = xp.sqrt(var)
        keep = x <= (mean + n_sigma * std)[:, None]
    return mean, std


def block_sk(data_array: DataArray, n_chan_subband: int = 8192, n_dilate: int = 3,
             z_det: float = 5.0) -> dict:
    """Block spectral kurtosis and broadband RFI detection per subband (seticore2 style).

    Works on both CPU (NumPy) and GPU (CuPy) arrays. Must be called after
    normalize(). For each beam, the time-averaged spectrum is converted back to
    raw / level units and split into subbands of ``n_chan_subband`` channels (the last
    subband overlaps the previous one if n_chan is not a multiple). A subband is
    flagged as broadband when its clipped std / mean exceeds
    ``1.02 * std_nominal * (1 + z_det / sqrt(nf))``, where nf is the subband width and
    std_nominal is ``1 / sqrt(N_acc * n_time)``.

    Args:
        data_array (DataArray): normalized data (time, beam, frequency), with
            ``attrs['preprocess']['level']`` and ``['scale']`` from normalize().
        n_chan_subband (int): Channels per subband (capped at the number of channels).
        n_dilate (int): Subbands either side of each detection also flagged (0 for none).
        z_det (float): Detection threshold, in sigma of the std / mean estimate.

    Returns:
        dict: ``'blk_sk'`` (np.ndarray, (n_beam, n_subband), block SK with upper sigma
        clipping), ``'blk_sk_noclip'`` (same, without clipping), ``'bb_flag'``
        (np.ndarray of bool, (n_beam, n_subband), broadband detections) and
        ``'n_chan_subband'`` (int, subband width actually used).

    Raises:
        RuntimeError: If there is no complete subband.
    """
    xp = array_module(data_array.data)
    pp = data_array.attrs['preprocess']
    level = xp.asarray(pp['level'])
    scale = xp.asarray(pp['scale'])
    n_time, n_beam, n_chan = data_array.shape
    # Mean over time of the per-integration offset (raw = (norm + time_offset) * scale + level)
    t_off = np.asarray(pp.get('time_offset', np.zeros((n_beam, 1))), dtype='float64').mean(axis=1)
    nf = int(min(n_chan_subband, n_chan))
    if n_chan <= 0 or nf <= 0:
        raise RuntimeError("block_sk: no complete subbands")
    n_full = n_chan // nf
    if n_full == 0:
        raise RuntimeError("block_sk: no complete subbands")
    has_tail = (n_chan % nf) != 0
    n_sb = n_full + (1 if has_tail else 0)

    n_avg_x2 = n_accumulations(data_array) * n_time
    std_nominal = 1.0 / np.sqrt(n_avg_x2)
    threshold = 1.02 * std_nominal * (1.0 + z_det / np.sqrt(nf))
    sk_pre = (nf * n_avg_x2 + 1.0) / nf

    blk_sk = np.zeros((n_beam, n_sb), dtype='float32')
    blk_sk_nc = np.zeros((n_beam, n_sb), dtype='float32')
    bb_flag = np.zeros((n_beam, n_sb), dtype=bool)
    for b in range(n_beam):
        spec = data_array.data[:, b].mean(axis=0) + float(t_off[b])
        pos = xp.isfinite(level[b]) & (level[b] > 0) & xp.isfinite(scale[b])
        safe_lvl = xp.where(pos, level[b], 1.0)
        raw_flat = xp.where(pos, 1.0 + spec * scale[b] / safe_lvl, 1.0)
        raw_flat = xp.nan_to_num(raw_flat, nan=1.0, posinf=1.0, neginf=1.0)
        flat = raw_flat[:n_full * nf].reshape(n_full, nf)
        if has_tail:
            flat = xp.concatenate([flat, raw_flat[n_chan - nf:][None, :]], axis=0)

        mean, std = _clipped_mean_std(flat)
        mean_nc, std_nc = flat.mean(axis=-1), flat.std(axis=-1, ddof=1)
        if xp is np:
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(mean != 0, std / mean, 0.0)
                ratio_nc = np.where(mean_nc != 0, std_nc / mean_nc, 0.0)
        else:
            ratio = xp.where(mean != 0, std / mean, 0.0)
            ratio_nc = xp.where(mean_nc != 0, std_nc / mean_nc, 0.0)
        blk_sk[b] = to_numpy(sk_pre * ratio ** 2)
        blk_sk_nc[b] = to_numpy(sk_pre * ratio_nc ** 2)

        det = to_numpy(ratio > threshold)
        if n_dilate > 0 and det.any():
            det = binary_dilation(det, iterations=n_dilate)
        bb_flag[b] = det

    return {'blk_sk': blk_sk, 'blk_sk_noclip': blk_sk_nc, 'bb_flag': bb_flag, 'n_chan_subband': nf}
