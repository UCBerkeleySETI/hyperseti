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
import cupy as cp
import numpy as np
import pandas as pd

from .data_array import DataArray
from .log import get_logger
logger = get_logger('hyperseti.rfi')


def n_accumulations(data_array: DataArray) -> int:
    """ Number of accumulations per time sample, N_acc = 2 * tsamp * |foff|

    Same convention as kurtosis.sk_flag and the DDSK kernel (and seticore2's
    n_dof = 2 * n_sti). For Gaussian noise, SK computed with this N_acc is ~1.
    """
    if 'time' in data_array.dims:
        tsamp = data_array.time.step.to('s').value
    else:
        tsamp = data_array.attrs['integration_time'].to('s').value / data_array.attrs['n_integration']
    df = np.abs(data_array.frequency.step.to('Hz').value)
    return int(tsamp / (1.0 / df / 2))


def _clipped_mean_std(x: cp.ndarray, n_pass: int=3, n_sigma: float=3.0):
    """ Mean / std along last axis with one-sided (upper) sigma clipping, as seticore2

    Args:
        x (cp.ndarray): (n_subband, n_chan_subband) array
    Returns:
        mean, std (cp.ndarray): per-subband clipped statistics
    """
    keep = cp.ones(x.shape, dtype=bool)
    for _ in range(n_pass):
        n = cp.maximum(keep.sum(axis=-1), 1)
        mean = (x * keep).sum(axis=-1) / n
        var = (((x - mean[:, None]) ** 2) * keep).sum(axis=-1) / cp.maximum(n - 1, 1)
        std = cp.sqrt(var)
        keep = x <= (mean + n_sigma * std)[:, None]
    return mean, std


def block_sk(data_array: DataArray, n_chan_subband: int=8192, n_dilate: int=3,
             z_det: float=5.0) -> dict:
    """ Block spectral kurtosis and broadband RFI detection per subband (seticore2 style)

    The time-averaged spectrum is flattened by the bandpass level, split into subbands
    and the clipped std/mean of each subband is compared with that expected for noise,
    1 / sqrt(N_acc * N_time). Subbands with elevated std are flagged as broadband RFI,
    then the flags are dilated by n_dilate subbands either side.

    Must be called after normalize().

    Args:
        data_array (DataArray): normalized data (time, beam_id, frequency)
        n_chan_subband (int): Channels per subband (reduced to the gulp size if larger)
        n_dilate (int): Subbands to dilate broadband detections by
        z_det (float): Detection threshold (sigma) on the subband std

    Returns:
        dict with (n_beam, n_subband) arrays 'blk_sk' (clipped), 'blk_sk_noclip',
        'bb_flag' (bool), and 'n_chan_subband'
    """
    pp = data_array.attrs['preprocess']
    level, scale = pp['level'], pp['scale']
    n_time, n_beam, n_chan = data_array.shape
    nf = int(min(n_chan_subband, n_chan))
    n_sb = n_chan // nf
    if n_sb == 0:
        raise RuntimeError("block_sk: no complete subbands")

    # Expected fractional std of time-averaged spectrum for noise
    n_avg_x2 = n_accumulations(data_array) * n_time          # = 2 * n_avg in seticore2
    std_nominal = 1.0 / np.sqrt(n_avg_x2)
    threshold = 1.02 * std_nominal * (1.0 + z_det / np.sqrt(nf))
    sk_pre = (nf * n_avg_x2 + 1.0) / nf

    blk_sk = np.zeros((n_beam, n_sb), dtype='float32')
    blk_sk_nc = np.zeros((n_beam, n_sb), dtype='float32')
    bb_flag = np.zeros((n_beam, n_sb), dtype=bool)
    for b in range(n_beam):
        # Flattened, time-averaged spectrum: mean_t(raw) / level, ~1 for noise
        spec = data_array.data[:, b].mean(axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            flat = 1.0 + spec * scale[b] / level[b]
        flat = cp.nan_to_num(flat, nan=1.0)[:n_sb * nf].reshape(n_sb, nf)

        mean, std = _clipped_mean_std(flat)
        mean_nc, std_nc = flat.mean(axis=-1), flat.std(axis=-1, ddof=1)
        ratio = std / mean
        blk_sk[b] = cp.asnumpy(sk_pre * ratio ** 2)
        blk_sk_nc[b] = cp.asnumpy(sk_pre * (std_nc / mean_nc) ** 2)

        det = cp.asnumpy(ratio > threshold)
        if n_dilate > 0 and det.any():
            k = np.ones(2 * n_dilate + 1)
            det = np.convolve(det.astype(float), k, mode='same') > 0
        bb_flag[b] = det

    return {'blk_sk': blk_sk, 'blk_sk_noclip': blk_sk_nc, 'bb_flag': bb_flag, 'n_chan_subband': nf}


def hit_features(hits: pd.DataFrame, data_array: DataArray, mask: cp.ndarray=None,
                 blk: dict=None) -> pd.DataFrame:
    """ Compute per-hit RFI features along each hit's drift path

    Columns added:
        power (float32): mean excess power per time sample along the path, in input
                         data units (snr * scale / sqrt(N_time))
        hit_sk (float32): spectral kurtosis of the raw data along the drift path
                          (~1 for noise, ~0 for a steady tone, >>1 for bursty RFI)
        flag_frac (float32): fraction of path samples on flagged (masked) channels
        blk_sk (float32), in_bb_segment (bool): block SK and broadband flag of the
                         hit's subband (only if blk is given)

    Args:
        hits (pd.DataFrame): Hits from hitsearch() for this gulp (gulp_channel_idx etc.)
        data_array (DataArray): normalized data the hits were found in (time, beam, freq)
        mask (cp.ndarray): 1D channel mask (True = flagged), e.g. from sk_flag
        blk (dict): output of block_sk(), optional
    """
    if hits is None or len(hits) == 0:
        return hits
    pp = data_array.attrs.get('preprocess', None)
    n_time, n_beam, n_chan = data_array.shape
    df = data_array.frequency.step.to('Hz').value
    dt = data_array.time.step.to('s').value

    chan0 = cp.asarray(hits['gulp_channel_idx'].to_numpy(dtype='int64'))
    beam = cp.asarray(hits['beam_idx'].to_numpy(dtype='int64'))
    # Total channel shift over N_time steps, as used by the dedoppler kernel
    shift = cp.asarray(np.round(hits['drift_rate'].to_numpy() * n_time * dt / df).astype('int64'))
    t = cp.arange(n_time, dtype='int64')
    chan = chan0[:, None] + cp.trunc(shift[:, None] * t[None, :] / n_time).astype('int64')
    on_band = (chan >= 0) & (chan < n_chan)
    chan_c = cp.clip(chan, 0, n_chan - 1)
    bb = cp.broadcast_to(beam[:, None], chan.shape)

    # Path values in raw / scale units (scale-invariant for SK)
    x = data_array.data[cp.broadcast_to(t[None, :], chan.shape), bb, chan_c].astype(cp.float64)
    if pp is not None and 'level' in pp:
        x = x + (pp['level'][bb, chan_c] / pp['scale'][bb, chan_c])
    x = cp.where(on_band, x, 0)
    n = on_band.sum(axis=1)
    s1, s2 = x.sum(axis=1), (x * x).sum(axis=1)
    n_acc = n_accumulations(data_array)
    with np.errstate(divide='ignore', invalid='ignore'):
        sk = (n * n_acc + 1.0) / (n - 1.0) * (n * s2 / (s1 * s1) - 1.0)
    hits['hit_sk'] = cp.asnumpy(sk).astype('float32')

    if mask is not None:
        flagged = cp.asarray(mask)[chan_c] & on_band
        hits['flag_frac'] = cp.asnumpy(flagged.sum(axis=1) / cp.maximum(n, 1)).astype('float32')
    else:
        hits['flag_frac'] = np.float32(0)

    if pp is not None and 'scale' in pp:
        sc = pp['scale'][beam, cp.clip(chan0, 0, n_chan - 1)]
        hits['power'] = (hits['snr'].to_numpy() * cp.asnumpy(sc) / np.sqrt(n_time)).astype('float32')

    if blk is not None:
        sb = np.clip(hits['gulp_channel_idx'].to_numpy() // blk['n_chan_subband'], 0, blk['blk_sk'].shape[1] - 1)
        b = hits['beam_idx'].to_numpy()
        hits['blk_sk'] = blk['blk_sk'][b, sb]
        hits['in_bb_segment'] = blk['bb_flag'][b, sb]
    return hits
