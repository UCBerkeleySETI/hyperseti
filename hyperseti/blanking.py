import numpy as np
import pandas as pd

from astropy import units as u

from .data_array import DataArray
from .gpu import cp, is_cupy_array, require_cupy
from .log import get_logger

logger = get_logger('hyperseti.blanking')


def edge_channel_mask(data_array: DataArray, n_chan: int,
                      coarse_only: bool = False, nfpc: int = None):
    """Return a 1D boolean mask (True = edge channel) for ``data_array``.

    When ``coarse_only=False``, marks the outer ``n_chan`` channels at both
    ends of the gulp. When ``coarse_only=True`` and coarse-channel width ``nfpc``
    is known, marks only the outer ``n_chan`` channels at true coarse-channel
    boundaries so interior gulp seams remain unmasked.
    """
    n_total = data_array.data.shape[-1]
    xp = cp if is_cupy_array(data_array.data) else np
    mask = xp.zeros(n_total, dtype=bool)
    if n_chan <= 0 or n_total == 0:
        return mask

    if coarse_only:
        from .coarse_channel import get_nfpc, gulp_channel_offset
        if nfpc is None:
            nfpc = get_nfpc(data_array)
        if nfpc is not None and nfpc > 0:
            offset = gulp_channel_offset(data_array)
            k_min = offset // nfpc
            k_max = (offset + n_total - 1) // nfpc
            for k in range(k_min, k_max + 1):
                c0 = k * nfpc - offset
                c1 = (k + 1) * nfpc - offset
                if c0 + n_chan > 0 and c0 < n_total:
                    mask[max(0, c0):min(n_total, c0 + n_chan)] = True
                if c1 > 0 and c1 - n_chan < n_total:
                    mask[max(0, c1 - n_chan):min(n_total, c1)] = True
            return mask
        logger.debug("edge_channel_mask: nfpc unknown with coarse_only=True; masking gulp edges")

    mask[:n_chan] = True
    mask[max(0, n_total - n_chan):] = True
    return mask


def blank_edges(data_array: DataArray, n_chan: int,
                coarse_only: bool = False, nfpc: int = None) -> DataArray:
    """Blank ``n_chan`` channels at edges of data array (or coarse-channel edges if ``coarse_only=True``)."""
    if n_chan <= 0:
        return data_array
    if coarse_only:
        mask = edge_channel_mask(data_array, n_chan, coarse_only=True, nfpc=nfpc)
        if bool(mask.any()):
            data_array.data[..., mask] = 0
        return data_array
    data_array.data[..., :n_chan] = 0
    data_array.data[..., max(0, data_array.data.shape[-1] - n_chan):] = 0
    return data_array


def remove_dc_spike(data_array: DataArray, n_chan: int = 1, n_avg: int = 4,
                    nfpc: int = None, dc_bin: int = None) -> DataArray:
    """Replace the DC spike at the centre of each coarse channel.

    FFT-based fine channelisation (e.g. rawspec) leaves a spike in the centre bin of
    every coarse channel. The ``n_chan`` bins centred on ``dc_bin`` (default ``nfpc // 2``,
    or ``nfpc - 1 - nfpc // 2`` on frequency-flipped ``foff > 0`` files when power peaks
    there) are replaced, separately for each timestep and beam, by the mean of ``n_avg``
    neighbouring bins on either side.
    """
    from .coarse_channel import get_nfpc, gulp_channel_offset
    if nfpc is None:
        nfpc = get_nfpc(data_array)
    if nfpc is None:
        logger.warning("remove_dc_spike: fine channels per coarse channel unknown "
                       "(set 'nfpc' in the file header or pass nfpc); skipping")
        return data_array

    d = data_array.data
    n_total = d.shape[-1]
    offset = gulp_channel_offset(data_array)
    half = n_chan // 2

    if dc_bin is None:
        dc_fwd = nfpc // 2
        dc_rev = nfpc - 1 - dc_fwd
        dc_off = dc_fwd
        foff = float(data_array.frequency.step.to('Hz').value)
        if foff > 0 and dc_rev != dc_fwd and dc_rev >= 0:
            k_start = (offset // nfpc) * nfpc
            fwd_sum, rev_sum, n_chk = 0.0, 0.0, 0
            for base in range(k_start, offset + n_total, nfpc):
                lf = base + dc_fwd - offset
                lr = base + dc_rev - offset
                if 0 <= lf < n_total and 0 <= lr < n_total:
                    fwd_sum += float(d[..., lf].mean())
                    rev_sum += float(d[..., lr].mean())
                    n_chk += 1
            if n_chk > 0 and rev_sum > 1.5 * fwd_sum:
                dc_off = dc_rev
    else:
        dc_off = int(dc_bin)

    first_dc = (offset // nfpc) * nfpc + dc_off
    for dc_abs in range(first_dc, offset + n_total + half, nfpc):
        dc = dc_abs - offset
        lo, hi = dc - half, dc - half + n_chan
        if hi <= 0 or lo >= n_total:
            continue
        nb_lo = d[..., max(lo - n_avg, 0):max(lo, 0)]
        nb_hi = d[..., min(hi, n_total):min(hi + n_avg, n_total)]
        n_nb = nb_lo.shape[-1] + nb_hi.shape[-1]
        if n_nb == 0:
            continue
        fill = (nb_lo.sum(axis=-1) + nb_hi.sum(axis=-1)) / n_nb
        d[..., max(lo, 0):min(hi, n_total)] = fill[..., None]
    return data_array


def blank_extrema(data_array: DataArray, threshold: float, do_neg: bool = False) -> DataArray:
    """Blank really bright signals above threshold (and optionally below -threshold)."""
    to_blank = data_array.data > threshold
    data_array.data[to_blank] = 0
    if do_neg:
        to_blank = data_array.data < -threshold
        data_array.data[to_blank] = 0
    return data_array


def blank_hit(data_array: DataArray, f0: u.Quantity, drate: u.Quantity, padding: int = 4) -> DataArray:
    """Blank a hit in an array by setting its drift path (plus padding) to zero."""
    n_time, n_pol, n_chans = data_array.data.shape

    if isinstance(drate, u.Quantity):
        drate = drate.to('Hz/s').value

    f_step = data_array.frequency.step.to('Hz').value
    t_step = data_array.time.step.to('s').value

    i0 = data_array.frequency.index(f0)
    i_step = t_step * drate / f_step

    xp = cp if is_cupy_array(data_array.data) else np
    i_off = (i_step * xp.arange(n_time) + i0).astype('int64')

    min_padding = int(abs(i_step) + 1)
    padding += min_padding
    i_time = xp.arange(n_time, dtype='int64')
    for p_off in range(-padding + 1, padding):
        idx = i_off + p_off
        valid = (idx >= 0) & (idx < n_chans)
        if bool(xp.any(valid)):
            data_array.data[i_time[valid], :, idx[valid]] = 0
    return data_array


def blank_hits(data_array: DataArray, df_hits: pd.DataFrame, padding: int = 4) -> DataArray:
    """Blank all hits in a data_array by calling blank_hit() iteratively."""
    for _, row in df_hits.iterrows():
        f0 = float(row['f_start']) * u.MHz
        drate = float(row['drift_rate']) * (u.Hz / u.s)
        box_width = int(row['boxcar_size'])
        data_array = blank_hit(data_array, f0, drate, padding=padding + box_width)
    return data_array


def blank_hits_gpu(data_array: DataArray, df_hits: pd.DataFrame, padding: int = 4, mm=None) -> DataArray:
    """Blank all hits in a data_array in place on the GPU."""
    if df_hits is None or len(df_hits) == 0:
        return data_array

    cupy = require_cupy("blank_hits_gpu")
    from .kernels.blank_hits import BlankHitsMan

    N_blank = len(df_hits)
    d_gpu = cupy.ascontiguousarray(cupy.asarray(data_array.data), dtype=cupy.float32)
    N_time, N_beam, N_chan = d_gpu.shape

    cidxs_gpu = cupy.asarray(df_hits['gulp_channel_idx'], dtype='int32')
    N_pad_lower = cupy.asarray(df_hits['extent_lower'], dtype='int32') - padding
    N_pad_upper = cupy.asarray(df_hits['extent_upper'], dtype='int32') + padding

    df = data_array.frequency.step.to('Hz').value
    dt = data_array.time.step.to('s').value
    dd_shift_gpu = cupy.asarray(
        np.round(df_hits['drift_rate'].to_numpy() * N_time * dt / df),
        dtype='int32',
    )

    if isinstance(mm, BlankHitsMan):
        bm = mm
    else:
        bm = BlankHitsMan()
    bm.init(N_time, N_beam, N_chan, N_blank)

    if 'beam_idx' in df_hits.columns:
        beam_gpu = cupy.asarray(df_hits['beam_idx'], dtype='int32')
    else:
        beam_gpu = cupy.zeros(N_blank, dtype='int32')
    bm.execute(d_gpu, cidxs_gpu, dd_shift_gpu, N_pad_lower, N_pad_upper, beam_gpu)

    data_array.data = d_gpu
    return data_array
