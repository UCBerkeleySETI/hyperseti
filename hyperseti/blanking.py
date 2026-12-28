from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from astropy import units as u

from .core.data_array import DataArray
from .utils.gpu import array_module, require_cupy
from .utils.log import get_logger

logger = get_logger('hyperseti.blanking')

if TYPE_CHECKING:
    import cupy as cp
    from .kernels.blank_hits import BlankHitsMan


def edge_channel_mask(data_array: DataArray, n_chan: int,
                      coarse_only: bool = False, nfpc: int | None = None) -> np.ndarray | cp.ndarray:
    """Return a 1D boolean mask (True = edge channel) for ``data_array``.

    When ``coarse_only=False``, marks the outer ``n_chan`` channels at both ends of the
    gulp. When ``coarse_only=True``, marks only the outer ``n_chan`` channels at true
    coarse-channel boundaries, located by absolute channel index, so interior gulp seams
    stay unmasked. If the coarse-channel width ``nfpc`` is unknown, the whole file is
    treated as one band and only its two outer edges are marked.

    Args:
        data_array (DataArray): Data, possibly a gulp sliced from a larger array; the
            last axis is frequency.
        n_chan (int): Channels to mark at each edge. If <= 0, nothing is marked.
        coarse_only (bool): Mark coarse-channel edges (True) or gulp edges (False).
        nfpc (int): Fine channels per coarse channel (only used when
            ``coarse_only=True``). ``None`` means inferred with ``get_nfpc``.

    Returns:
        np.ndarray | cp.ndarray: Boolean mask with one entry per channel of
        ``data_array``, on the same backend as its data.
    """
    n_local = data_array.data.shape[-1]
    xp = array_module(data_array.data)
    mask = xp.zeros(n_local, dtype=bool)
    if n_chan <= 0 or n_local == 0:
        return mask

    if not coarse_only:
        mask[:n_chan] = True
        mask[max(0, n_local - n_chan):] = True
        return mask

    from .observation.coarse_channel import get_nfpc, gulp_channel_offset
    offset = gulp_channel_offset(data_array)
    n_total = data_array.parent_shape[-1] if data_array.parent_shape is not None else n_local
    if nfpc is None:
        nfpc = get_nfpc(data_array)
    if nfpc is None or nfpc <= 0:
        nfpc = n_total
    for cc in range(offset // nfpc, (offset + n_local - 1) // nfpc + 1):
        lo_edge = cc * nfpc
        hi_edge = min((cc + 1) * nfpc, n_total)
        for a, b in ((lo_edge, lo_edge + n_chan), (hi_edge - n_chan, hi_edge)):
            a_l, b_l = max(a - offset, 0), min(b - offset, n_local)
            if a_l < b_l:
                mask[a_l:b_l] = True
    return mask


def blank_edges(data_array: DataArray, n_chan: int, mode: str = 'coarse', nfpc: int | None = None,
                coarse_only: bool | None = None) -> DataArray:
    """Blank n_chan channels at band edges.

    Args:
        data_array (DataArray): data, possibly a gulp sliced from a larger array
        n_chan (int): channels to blank at each edge
        mode (str): 'coarse' (default) blanks the edges of every coarse channel, located by
                    absolute channel index, so gulps inside a coarse channel are untouched.
                    If the number of fine channels per coarse channel is unknown, the whole
                    file is treated as one band and only its two outer edges are blanked.
                    'gulp' blanks the edges of this array (the old behaviour).
        nfpc (int): fine channels per coarse channel (default: inferred with get_nfpc)
        coarse_only (bool): alias for mode ('coarse' if True, 'gulp' if False)
    """
    if n_chan <= 0:
        return data_array
    if coarse_only is not None:
        mode = 'coarse' if coarse_only else 'gulp'
    if mode not in ('coarse', 'gulp'):
        raise ValueError(f"blank_edges: mode must be 'coarse' or 'gulp', got {mode!r}")
    mask = edge_channel_mask(data_array, n_chan, coarse_only=(mode == 'coarse'), nfpc=nfpc)
    if bool(mask.any()):
        data_array.data[..., mask] = 0
    return data_array


def remove_dc_spike(data_array: DataArray, n_chan: int | str = 'auto', n_avg: int = 4,
                    padding: int = 2, threshold: float = 3.0, max_extent: int = 128,
                    nfpc: int | None = None, dc_bin: int | None = None) -> DataArray:
    """Replace the DC spike at the centre of each coarse channel.

    FFT-based fine channelisation (e.g. rawspec) leaves a spike in the centre bin of
    every coarse channel, which can leak into neighbouring bins. When ``n_chan`` is
    ``'auto'`` (the default), leakage around each DC bin is measured on the locally
    MAD-normalized time-averaged profile using ``get_signal_extent`` (scanning outward
    until the first channel at or below ``threshold``), and ``padding`` channels are
    added on each side. When ``n_chan`` is an integer, exactly ``n_chan`` bins centred
    on ``dc_bin`` are replaced. Replaced bins are filled, separately for each timestep
    and beam, with the mean of ``n_avg`` neighbouring bins on either side.

    Args:
        data_array (DataArray): Data, possibly a gulp sliced from a larger array.
            Modified in place.
        n_chan (int | str): Number of bins to replace around each DC bin, or ``'auto'``
            to measure leakage extent adaptively per coarse channel.
        n_avg (int): Number of neighbouring bins on each side to average (truncated
            at the array edges).
        padding (int): Extra channels added on each side of the measured DC leakage
            extent when ``n_chan`` is ``'auto'``.
        threshold (float): Local S/N threshold (MAD units) used to measure DC leakage
            when ``n_chan`` is ``'auto'``.
        max_extent (int): Maximum channels scanned on each side of the DC bin when
            measuring leakage.
        nfpc (int): Fine channels per coarse channel. ``None`` means inferred with
            ``get_nfpc``; if that also fails, a warning is logged and the data are
            returned unchanged.
        dc_bin (int): Offset of the DC bin within each coarse channel. ``None`` means
            chosen automatically as ``nfpc // 2`` (or ``nfpc - 1 - nfpc // 2`` on
            frequency-flipped ``foff > 0`` files when power peaks there).

    Returns:
        DataArray: ``data_array``, with DC bins replaced.
    """
    from .observation.coarse_channel import get_nfpc, gulp_channel_offset
    from .utils.gpu import to_numpy
    from .utils.extent import get_signal_extent
    if nfpc is None:
        nfpc = get_nfpc(data_array)
    if nfpc is None:
        logger.warning("remove_dc_spike: fine channels per coarse channel unknown "
                       "(set 'nfpc' in the file header or pass nfpc); skipping")
        return data_array

    d = data_array.data
    n_total = d.shape[-1]
    offset = gulp_channel_offset(data_array)
    adaptive = (n_chan == 'auto' or n_chan is None)
    padding = int(padding)
    half = (max_extent + padding) if adaptive else (int(n_chan) // 2)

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

    bg_half = max(256, 4 * int(max_extent))
    first_dc = max(0, (offset - half) // nfpc) * nfpc + dc_off
    for dc_abs in range(first_dc, offset + n_total + half, nfpc):
        dc = dc_abs - offset
        if adaptive:
            if not (0 <= dc < n_total):
                continue
            w_lo = max(0, dc - bg_half)
            w_hi = min(n_total, dc + bg_half + 1)
            prof = np.asarray(to_numpy(d[..., w_lo:w_hi].mean(axis=(0, 1))), dtype=np.float64)
            med = float(np.median(prof))
            mad = float(np.median(np.abs(prof - med))) * 1.4826
            c = dc - w_lo
            if mad > 0.0 and (prof[c] - med) / mad > threshold:
                snr_prof = (prof - med) / mad
                edge_l, edge_u = get_signal_extent(
                    snr_prof[None, None, :], 0, 0, c,
                    threshold=threshold, max_extent=max_extent,
                )
                # edge_l is the first channel <= threshold on the left (unless scan hit boundary)
                above_l = edge_l + 1 if (c + edge_l >= 0 and snr_prof[c + edge_l] <= threshold) else edge_l
                lo = dc + above_l - padding
                hi = dc + edge_u + padding
            else:
                lo = dc - padding
                hi = dc + 1 + padding
        else:
            lo, hi = dc - half, dc - half + int(n_chan)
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
    """Blank really bright signals above threshold (and optionally below -threshold).

    Args:
        data_array (DataArray): Data to blank. Modified in place.
        threshold (float): Values above this are set to zero.
        do_neg (bool): Also set values below -threshold to zero.

    Returns:
        DataArray: ``data_array``, with extrema set to zero.
    """
    to_blank = data_array.data > threshold
    data_array.data[to_blank] = 0
    if do_neg:
        to_blank = data_array.data < -threshold
        data_array.data[to_blank] = 0
    return data_array


def blank_hit(data_array: DataArray, f0: u.Quantity, drate: u.Quantity, padding: int = 4) -> DataArray:
    """Blank a hit in an array by setting its drift path (plus padding) to zero.

    The path is the one the dedoppler and GPU blanking kernels use: it starts at the
    channel closest to ``f0`` and is offset by ``round(shift * t / (n_time - 1))``
    channels at time step t (rounded half away from zero), where ``shift`` is the hit's
    total drift in channels (``drift_to_shift``). All beams are blanked. Channels
    within ``-(padding + int(|channels per step| + 1)) + 1`` .. ``+(padding +
    int(|channels per step| + 1)) - 1`` around the path are zeroed, clipped to the band
    edges.

    Args:
        data_array (DataArray): Data, shape (time, beam, frequency). Modified in place.
        f0 (u.Quantity): Start frequency of the hit (at the first time step).
        drate (u.Quantity): Drift rate; a float is taken to be in Hz/s.
        padding (int): Extra channels to blank either side of the path.

    Returns:
        DataArray: ``data_array``, with the hit blanked.
    """
    n_time, _, n_chans = data_array.data.shape

    if isinstance(drate, u.Quantity):
        drate = drate.to('Hz/s').value

    f_step = data_array.frequency.step.to('Hz').value
    t_step = data_array.time.step.to('s').value

    i0 = data_array.frequency.index(f0)
    i_step = t_step * drate / f_step

    from .utils.drift import drift_offsets, drift_to_shift
    xp = array_module(data_array.data)
    # Same integer path as blank_hits_gpu and the dedoppler kernels
    shift = int(drift_to_shift(drate, n_time, t_step, f_step))
    i_off = drift_offsets(shift, xp.arange(n_time), n_time, xp=xp) + int(i0)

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
    """Blank all hits in a data_array by calling blank_hit() iteratively.

    Args:
        data_array (DataArray): Data, shape (time, beam, frequency). Modified in place.
        df_hits (pd.DataFrame): Hits, with columns ``f_start`` (MHz), ``drift_rate``
            (Hz/s) and ``boxcar_size`` (channels).
        padding (int): Extra channels to blank either side of each path; each hit's
            ``boxcar_size`` is added to it.

    Returns:
        DataArray: ``data_array``, with the hits blanked.
    """
    for _, row in df_hits.iterrows():
        f0 = float(row['f_start']) * u.MHz
        drate = float(row['drift_rate']) * (u.Hz / u.s)
        box_width = int(row['boxcar_size'])
        data_array = blank_hit(data_array, f0, drate, padding=padding + box_width)
    return data_array


def blank_hits_gpu(data_array: DataArray, df_hits: pd.DataFrame, padding: int = 4,
                   mm: BlankHitsMan | None = None,
                   blank_mask: cp.ndarray | None = None) -> DataArray:
    """Blank all hits in a data_array in place on the GPU.

    Each hit is blanked along its drift path from ``extent_lower - padding`` to
    ``extent_upper + padding`` channels around the path (see ``BlankHitsMan``).
    If ``data_array.data`` is not already a C-contiguous float32 CuPy array it is
    replaced by one.

    Args:
        data_array (DataArray): Data, shape (time, beam, frequency).
        df_hits (pd.DataFrame): Hits, with columns ``gulp_channel_idx`` (start channel
            within this array), ``drift_rate`` (Hz/s), ``extent_lower`` and
            ``extent_upper`` (signal extent in channels relative to the path, as from
            ``get_signal_extents``), and optionally ``beam_idx`` (default 0). If
            ``None`` or empty, ``data_array`` is returned unchanged.
        padding (int): Extra channels to blank beyond each side of the extent.
        mm (BlankHitsMan): Optional kernel manager to reuse; a new one is created if
            ``None``.
        blank_mask (cp.ndarray): Optional bool/uint8 GPU mask of shape ``(time, beam,
            frequency)``; blanked pixels are marked True/1 in place.

    Returns:
        DataArray: ``data_array``, with the hits blanked.
    """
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
    from .utils.drift import drift_to_shift
    dd_shift_gpu = cupy.asarray(drift_to_shift(df_hits['drift_rate'].to_numpy(), N_time, dt, df), dtype='int32')

    bm = mm if isinstance(mm, BlankHitsMan) else BlankHitsMan()
    bm.init(N_time, N_beam, N_chan, N_blank)

    beam_gpu = cupy.asarray(df_hits['beam_idx'], dtype='int32') if 'beam_idx' in df_hits.columns else None
    bm.execute(d_gpu, cidxs_gpu, dd_shift_gpu, N_pad_lower, N_pad_upper, beam_gpu, blank_mask=blank_mask)

    data_array.data = d_gpu
    return data_array
