""" RFI features: block spectral kurtosis / broadband detection, and per-hit features

Block SK and broadband detection follow seticore2 (broadband_detector.cpp,
K. Houston). Per-hit features (SK along the drift path, flagged fraction along the
path, raw power) follow seticore2 (StampAnalyzer::computeSk) and bliss
(per-drift-path RFI flag counts).

All functions work on normalized data, using the per-channel 'level' and 'scale'
arrays and the per-integration 'time_offset' that normalize() stores in
data_array.attrs['preprocess'], so that
    raw = (normalized + time_offset[beam, t]) * scale + level
Spectral kurtosis is scale invariant, so raw / scale = normalized + level / scale +
time_offset is used in place of the raw data.
"""
from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from .data_array import DataArray
from .dedoppler import drift_offsets, drift_to_shift
from .gpu import array_module, to_numpy
from .log import get_logger

logger = get_logger('hyperseti.rfi')

if TYPE_CHECKING:
    import cupy as cp


def sk_offset(data_array: DataArray, xp: ModuleType | None = None) -> np.ndarray | cp.ndarray | None:
    """Return per-channel ``level / scale`` offset from ``attrs['preprocess']``, or ``None``.

    Divides safely (0 where ``scale == 0`` or non-finite) so normalized data can be
    reconstructed up to scale as ``normalized + sk_offset`` for spectral kurtosis.

    Args:
        data_array (DataArray): DataArray whose ``attrs.get('preprocess')`` may contain
            ``'level'`` and ``'scale'``.
        xp (module, optional): Target array module (``numpy`` or ``cupy``). Defaults to
            ``array_module(data_array.data)``.

    Returns:
        np.ndarray | cp.ndarray | None: Contiguous float32 array of shape ``(B, F)``
        (or matching ``level``), or ``None`` if preprocess level/scale are absent.
    """
    pp = data_array.attrs.get('preprocess', None)
    if pp is None or 'level' not in pp or 'scale' not in pp:
        return None
    if xp is None:
        xp = array_module(data_array.data)
    lvl_raw, scl_raw = pp['level'], pp['scale']
    cached = pp.get('_sk_offset_cache')
    if cached is not None:
        # Compare the arrays themselves: an id() can be reused once an array is freed
        cached_xp, cached_level, cached_scale, cached_offset = cached
        if cached_xp == xp.__name__ and cached_level is lvl_raw and cached_scale is scl_raw:
            return cached_offset
    lvl = xp.asarray(lvl_raw, dtype=xp.float32)
    scl = xp.asarray(scl_raw, dtype=xp.float32)
    if xp is np:
        with np.errstate(divide='ignore', invalid='ignore'):
            off = np.where(scl != 0, lvl / scl, np.float32(0.0))
    else:
        off = xp.where(scl != 0, lvl / scl, xp.float32(0.0))
    off = xp.nan_to_num(off, nan=0.0, posinf=0.0, neginf=0.0)
    off = xp.ascontiguousarray(off, dtype=xp.float32)
    pp['_sk_offset_cache'] = (xp.__name__, lvl_raw, scl_raw, off)
    return off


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


def hit_features(hits: pd.DataFrame, data_array: DataArray, mask: cp.ndarray | np.ndarray | None = None,
                 blk: dict | None = None, blank_mask: cp.ndarray | np.ndarray | None = None,
                 batch_size: int = 16384) -> pd.DataFrame:
    """Compute per-hit RFI features along each hit's drift path (CPU or GPU).

    Args:
        hits (pd.DataFrame): Hits from hitsearch() for this gulp (gulp_channel_idx etc.)
        data_array (DataArray): normalized data the hits were found in (time, beam, freq)
        mask (np.ndarray or cp.ndarray): 1D (n_chan,) or 2D (n_beam, n_chan) channel mask (True = flagged)
        blk (dict): output of block_sk(), optional
        blank_mask (np.ndarray or cp.ndarray): Optional boolean mask (time, beam, freq) of
            previously blanked samples to exclude from hit_sk calculation.
        batch_size (int): Maximum number of hits evaluated per batch.

    Returns:
        pd.DataFrame: ``hits``, modified in place, with columns ``hit_sk`` (SK along the
        drift path), ``flag_frac`` (fraction of on-band path samples flagged in mask; 0
        without a mask), ``power`` (raw power estimate, only if normalize() stored
        ``scale``) and, if blk is given, ``blk_sk`` and ``in_bb_segment``. An empty or
        None ``hits`` is returned unchanged.
    """
    if hits is None or len(hits) == 0:
        return hits

    xp = array_module(data_array.data)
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

    t = xp.arange(n_time, dtype='int64')
    hit_sk_out = np.empty(n_hits, dtype='float32')
    flag_frac_out = np.zeros(n_hits, dtype='float32')
    has_scale = pp is not None and 'scale' in pp
    scale_arr = xp.asarray(pp['scale']) if has_scale else None
    power_out = np.empty(n_hits, dtype='float32') if has_scale else None
    sk_off_arr = sk_offset(data_array, xp=xp)
    t_off = pp.get('time_offset') if pp is not None else None
    t_off_arr = xp.asarray(t_off, dtype=xp.float64) if t_off is not None else None
    mask_arr = xp.asarray(mask, dtype=bool) if mask is not None else None
    bm_arr = xp.asarray(blank_mask, dtype=bool) if blank_mask is not None else None

    # Cap batch size by total (hits * n_time) samples so GPU temporaries stay <= ~16 MiB
    # even for high-time-resolution observations with large n_time.
    eff_batch = max(1, min(int(batch_size), 262144 // max(n_time, 1)))

    for start in range(0, n_hits, eff_batch):
        stop = min(start + eff_batch, n_hits)
        chan0 = xp.asarray(chan0_all[start:stop])
        beam = xp.asarray(beam_all[start:stop])
        shift = xp.asarray(shift_all[start:stop])

        # Same drift-path offsets as the dedoppler kernel
        chan = chan0[:, None] + drift_offsets(shift[:, None], t[None, :], n_time, xp=xp)
        on_band = (chan >= 0) & (chan < n_chan)
        chan_c = xp.clip(chan, 0, n_chan - 1)
        bb = xp.broadcast_to(beam[:, None], chan.shape)
        tt = xp.broadcast_to(t[None, :], chan.shape)

        if bm_arr is not None:
            on_band = on_band & (~bm_arr[tt, bb, chan_c])

        x = data_array.data[tt, bb, chan_c].astype(xp.float64)
        if sk_off_arr is not None:
            x = x + sk_off_arr[bb, chan_c]
        if t_off_arr is not None:
            x = x + t_off_arr[bb, tt]          # raw / scale = norm + level / scale + time_offset
        x = xp.where(on_band, x, 0.0)

        n = on_band.sum(axis=1)
        s1 = x.sum(axis=1)
        s2 = (x * x).sum(axis=1)
        denom_n = xp.where(n > 1, n - 1.0, xp.nan)
        denom_s = xp.where(s1 != 0, s1 * s1, xp.nan)
        if xp is np:
            with np.errstate(divide='ignore', invalid='ignore'):
                sk = (n * n_acc + 1.0) / denom_n * (n * s2 / denom_s - 1.0)
        else:
            sk = (n * n_acc + 1.0) / denom_n * (n * s2 / denom_s - 1.0)

        # Stack per-hit outputs into one D2H transfer per batch
        n_pos = xp.maximum(n, 1)
        packed = [sk.astype(xp.float64)]
        if mask_arr is not None:
            if mask_arr.ndim == 2:
                flagged = mask_arr[bb, chan_c] & on_band
            else:
                flagged = mask_arr[chan_c] & on_band
            packed.append((flagged.sum(axis=1) / n_pos).astype(xp.float64))
        if power_out is not None:
            sc_path = xp.where(on_band, scale_arr[bb, chan_c].astype(xp.float64), 0.0)
            packed.append(sc_path.sum(axis=1) / n_pos)
            packed.append(n_pos.astype(xp.float64))

        packed_np = to_numpy(xp.stack(packed, axis=0))
        row_idx = 0
        hit_sk_out[start:stop] = packed_np[row_idx].astype('float32')
        row_idx += 1
        if mask_arr is not None:
            flag_frac_out[start:stop] = packed_np[row_idx].astype('float32')
            row_idx += 1
        if power_out is not None:
            sc_mean = packed_np[row_idx]
            n_pos_np = packed_np[row_idx + 1]
            denom = np.sqrt(n_pos_np * boxcar_all[start:stop])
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
