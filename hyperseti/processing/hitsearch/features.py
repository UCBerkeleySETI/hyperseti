"""Per-hit features measured along the drift path

Spectral kurtosis, flagged fraction and raw power follow seticore2 (StampAnalyzer::computeSk)
and bliss (per-drift-path RFI flag counts). See ``preprocess.block_sk`` for how the raw data are
recovered from normalized data.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ...core.data_array import DataArray
from ...utils.drift import drift_offsets, drift_to_shift
from ...utils.gpu import array_module, to_numpy
from ...utils.stats import n_accumulations, sk_offset

if TYPE_CHECKING:
    import cupy as cp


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
