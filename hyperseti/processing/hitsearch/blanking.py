"""Blanking of found signals along their drift path (``hitsearch.iterative_blanking``)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from ...core.data_array import DataArray
from ...utils.drift import drift_to_shift
from ...utils.gpu import require_cupy
from ...utils.log import get_logger

logger = get_logger('hyperseti.blanking')

if TYPE_CHECKING:
    import cupy as cp
    from ...kernels.blank_hits import BlankHitsMan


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
