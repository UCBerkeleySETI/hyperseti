"""Blanking of found signals along their drift path (``hitsearch.iterative_blanking``)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from astropy import units as u

from ...core.data_array import DataArray
from ...utils.drift import drift_offsets, drift_to_shift
from ...utils.gpu import array_module, require_cupy
from ...utils.log import get_logger

logger = get_logger('hyperseti.blanking')

if TYPE_CHECKING:
    import cupy as cp
    from ...kernels.blank_hits import BlankHitsMan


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
    from ...kernels.blank_hits import BlankHitsMan

    N_blank = len(df_hits)
    d_gpu = cupy.ascontiguousarray(cupy.asarray(data_array.data), dtype=cupy.float32)
    N_time, N_beam, N_chan = d_gpu.shape

    cidxs_gpu = cupy.asarray(df_hits['gulp_channel_idx'], dtype='int32')
    N_pad_lower = cupy.asarray(df_hits['extent_lower'], dtype='int32') - padding
    N_pad_upper = cupy.asarray(df_hits['extent_upper'], dtype='int32') + padding

    df = data_array.frequency.step.to('Hz').value
    dt = data_array.time.step.to('s').value
    dd_shift_gpu = cupy.asarray(drift_to_shift(df_hits['drift_rate'].to_numpy(), N_time, dt, df), dtype='int32')

    bm = mm if isinstance(mm, BlankHitsMan) else BlankHitsMan()
    bm.init(N_time, N_beam, N_chan, N_blank)

    beam_gpu = cupy.asarray(df_hits['beam_idx'], dtype='int32') if 'beam_idx' in df_hits.columns else None
    bm.execute(d_gpu, cidxs_gpu, dd_shift_gpu, N_pad_lower, N_pad_upper, beam_gpu, blank_mask=blank_mask)

    data_array.data = d_gpu
    return data_array
