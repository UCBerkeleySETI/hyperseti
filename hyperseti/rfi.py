""" RFI features: block spectral kurtosis / broadband detection, and per-hit features

Block SK and broadband detection follow seticore2 (broadband_detector.cpp,
K. Houston). Per-hit features (SK along the drift path, flagged fraction along the
path, raw power) follow seticore2 (StampAnalyzer::computeSk) and bliss
(per-drift-path RFI flag counts).

All functions work on normalized data, using the per-channel 'level' and 'scale'
arrays that normalize() stores in data_array.attrs['preprocess'], so that
    raw = normalized * scale + level
Spectral kurtosis is scale invariant, so raw / scale = normalized + level / scale
is used in place of the raw data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_array import DataArray
from .gpu import cp, require_cupy
from .dedoppler import drift_offsets, drift_to_shift
from .log import get_logger

logger = get_logger('hyperseti.rfi')


def n_accumulations(data_array: DataArray) -> int:
    """Number of accumulations per time sample, N_acc = max(1, round(2 * tsamp * |foff|)).

    Same convention as kurtosis.sk_flag and the DDSK kernel (and seticore2's
    n_dof = 2 * n_sti). For Gaussian noise, SK computed with this N_acc is ~1.

    Args:
        data_array (DataArray): data with a frequency dimension. tsamp is the time step
            (s) if there is a ``time`` dimension, else ``attrs['integration_time'] /
            attrs['n_integration']``; foff is the frequency step (Hz).

    Returns:
        int: N_acc, at least 1.
    """
    if 'time' in data_array.dims:
        tsamp = float(data_array.time.step.to('s').value)
    else:
        tsamp = float(data_array.attrs['integration_time'].to('s').value) / data_array.attrs['n_integration']
    df = abs(float(data_array.frequency.step.to('Hz').value))
    return max(1, int(round(2.0 * tsamp * df)))


def _clipped_mean_std(x: cp.ndarray, n_pass: int = 3, n_sigma: float = 3.0) -> tuple[cp.ndarray, cp.ndarray]:
    """Mean / std along last axis with one-sided (upper) sigma clipping, as seticore2."""
    keep = cp.ones(x.shape, dtype=bool)
    for _ in range(n_pass):
        n = cp.maximum(keep.sum(axis=-1), 1)
        mean = (x * keep).sum(axis=-1) / n
        var = (((x - mean[:, None]) ** 2) * keep).sum(axis=-1) / cp.maximum(n - 1, 1)
        std = cp.sqrt(var)
        keep = x <= (mean + n_sigma * std)[:, None]
    return mean, std


def block_sk(data_array: DataArray, n_chan_subband: int = 8192, n_dilate: int = 3,
             z_det: float = 5.0) -> dict:
    """Block spectral kurtosis and broadband RFI detection per subband (seticore2 style).

    Must be called after normalize(). For each beam, the time-averaged spectrum is
    converted back to raw / level units and split into subbands of ``n_chan_subband``
    channels (the last subband overlaps the previous one if n_chan is not a multiple).
    A subband is flagged as broadband when its clipped std / mean exceeds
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
    cupy = require_cupy("block_sk")
    pp = data_array.attrs['preprocess']
    level, scale = pp['level'], pp['scale']
    n_time, n_beam, n_chan = data_array.shape
    nf = int(min(n_chan_subband, n_chan))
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
        spec = data_array.data[:, b].mean(axis=0)
        pos = cupy.isfinite(level[b]) & (level[b] > 0) & cupy.isfinite(scale[b])
        safe_lvl = cupy.where(pos, level[b], 1.0)
        raw_flat = cupy.where(pos, 1.0 + spec * scale[b] / safe_lvl, 1.0)
        raw_flat = cupy.nan_to_num(raw_flat, nan=1.0, posinf=1.0, neginf=1.0)
        flat = raw_flat[:n_full * nf].reshape(n_full, nf)
        if has_tail:
            flat = cupy.concatenate([flat, raw_flat[n_chan - nf:][None, :]], axis=0)

        mean, std = _clipped_mean_std(flat)
        mean_nc, std_nc = flat.mean(axis=-1), flat.std(axis=-1, ddof=1)
        ratio = cupy.where(mean != 0, std / mean, 0.0)
        ratio_nc = cupy.where(mean_nc != 0, std_nc / mean_nc, 0.0)
        blk_sk[b] = cupy.asnumpy(sk_pre * ratio ** 2)
        blk_sk_nc[b] = cupy.asnumpy(sk_pre * ratio_nc ** 2)

        det = cupy.asnumpy(ratio > threshold)
        if n_dilate > 0 and det.any():
            k = np.ones(2 * n_dilate + 1)
            det = np.convolve(det.astype(float), k, mode='same') > 0
        bb_flag[b] = det

    return {'blk_sk': blk_sk, 'blk_sk_noclip': blk_sk_nc, 'bb_flag': bb_flag, 'n_chan_subband': nf}


def hit_features(hits: pd.DataFrame, data_array: DataArray, mask: cp.ndarray | np.ndarray | None = None,
                 blk: dict | None = None, blank_mask: cp.ndarray | None = None,
                 batch_size: int = 16384) -> pd.DataFrame:
    """Compute per-hit RFI features along each hit's drift path.

    Args:
        hits (pd.DataFrame): Hits from hitsearch() for this gulp (gulp_channel_idx etc.)
        data_array (DataArray): normalized data the hits were found in (time, beam, freq)
        mask (cp.ndarray): 1D (n_chan,) or 2D (n_beam, n_chan) channel mask (True = flagged)
        blk (dict): output of block_sk(), optional
        blank_mask (cp.ndarray): Optional boolean mask (time, beam, freq) of previously
                                 blanked samples to exclude from hit_sk calculation.
        batch_size (int): Maximum number of hits evaluated per GPU batch.

    Returns:
        pd.DataFrame: ``hits``, modified in place, with columns ``hit_sk`` (SK along the
        drift path), ``flag_frac`` (fraction of on-band path samples flagged in mask; 0
        without a mask), ``power`` (raw power estimate, only if normalize() stored
        ``scale``) and, if blk is given, ``blk_sk`` and ``in_bb_segment``. An empty or
        None ``hits`` is returned unchanged.
    """
    if hits is None or len(hits) == 0:
        return hits

    cupy = require_cupy("hit_features")
    pp = data_array.attrs.get('preprocess', None)
    n_time, n_beam, n_chan = data_array.shape
    df = float(data_array.frequency.step.to('Hz').value)
    dt = float(data_array.time.step.to('s').value)
    n_acc = n_accumulations(data_array)

    chan0_all = hits['gulp_channel_idx'].to_numpy(dtype='int64')
    beam_all = hits['beam_idx'].to_numpy(dtype='int64')
    shift_all = drift_to_shift(hits['drift_rate'].to_numpy(), n_time, dt, df)
    n_hits = len(hits)
    boxcar_all = (
        np.maximum(hits['boxcar_size'].to_numpy(dtype='float64'), 1.0)
        if 'boxcar_size' in hits.columns
        else np.ones(n_hits, dtype='float64')
    )
    snr_all = hits['snr'].to_numpy(dtype='float64')

    t = cupy.arange(n_time, dtype='int64')
    hit_sk_out = np.empty(n_hits, dtype='float32')
    flag_frac_out = np.zeros(n_hits, dtype='float32')
    power_out = np.empty(n_hits, dtype='float32') if (pp is not None and 'scale' in pp) else None

    mask_gpu = cupy.asarray(mask, dtype=bool) if mask is not None else None

    for start in range(0, n_hits, batch_size):
        stop = min(start + batch_size, n_hits)
        chan0 = cupy.asarray(chan0_all[start:stop])
        beam = cupy.asarray(beam_all[start:stop])
        shift = cupy.asarray(shift_all[start:stop])

        # Same drift-path offsets as the dedoppler kernel
        chan = chan0[:, None] + drift_offsets(shift[:, None], t[None, :], n_time, xp=cupy)
        on_band = (chan >= 0) & (chan < n_chan)
        chan_c = cupy.clip(chan, 0, n_chan - 1)
        bb = cupy.broadcast_to(beam[:, None], chan.shape)
        tt = cupy.broadcast_to(t[None, :], chan.shape)

        if blank_mask is not None:
            on_band = on_band & (~blank_mask[tt, bb, chan_c])

        x = data_array.data[tt, bb, chan_c].astype(cupy.float64)
        if pp is not None and 'level' in pp:
            x = x + (pp['level'][bb, chan_c] / pp['scale'][bb, chan_c])
        x = cupy.where(on_band, x, 0.0)

        n = on_band.sum(axis=1)
        s1 = x.sum(axis=1)
        s2 = (x * x).sum(axis=1)
        denom_n = cupy.where(n > 1, n - 1.0, cupy.nan)
        denom_s = cupy.where(s1 != 0, s1 * s1, cupy.nan)
        sk = (n * n_acc + 1.0) / denom_n * (n * s2 / denom_s - 1.0)
        hit_sk_out[start:stop] = cupy.asnumpy(sk).astype('float32')

        if mask_gpu is not None:
            if mask_gpu.ndim == 2:
                flagged = mask_gpu[bb, chan_c] & on_band
            else:
                flagged = mask_gpu[chan_c] & on_band
            flag_frac_out[start:stop] = cupy.asnumpy(flagged.sum(axis=1) / cupy.maximum(n, 1)).astype('float32')

        if power_out is not None:
            sc_path = cupy.where(on_band, pp['scale'][bb, chan_c].astype(cupy.float64), 0.0)
            n_pos = cupy.maximum(n, 1)
            sc_mean = cupy.asnumpy(sc_path.sum(axis=1) / n_pos)
            denom = np.sqrt(cupy.asnumpy(n_pos) * boxcar_all[start:stop])
            power_out[start:stop] = (snr_all[start:stop] * sc_mean / denom).astype('float32')

    hits['hit_sk'] = hit_sk_out
    hits['flag_frac'] = flag_frac_out
    if power_out is not None:
        hits['power'] = power_out

    if blk is not None:
        sb = np.clip(chan0_all // blk['n_chan_subband'], 0, blk['blk_sk'].shape[1] - 1)
        hits['blk_sk'] = blk['blk_sk'][beam_all, sb]
        hits['in_bb_segment'] = blk['bb_flag'][beam_all, sb]
    return hits
