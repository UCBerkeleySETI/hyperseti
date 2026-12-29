"""Batch signal extent measurement for hit tables (GPU kernel or CPU loop)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ...utils.extent import get_signal_extent
from ...utils.gpu import is_cupy_array

if TYPE_CHECKING:
    from ...core.data_array import DataArray
    from ...kernels.signal_extent import SignalExtentMan


def get_signal_extents(dedopp_array: DataArray, hits: pd.DataFrame,
                       threshold: float = 10, max_extent: int = 512,
                       mm: SignalExtentMan | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Find lower and upper channel extents for all hits in a single GPU pass (or CPU loop).

    The GPU kernel (``SignalExtentMan``) is used when the data are a CuPy array;
    otherwise ``get_signal_extent`` is called per hit. Both give the same result.

    Args:
        dedopp_array (DataArray): Dedoppler array, shape (drift, beam, frequency).
        hits (pd.DataFrame): Hits with ``driftrate_idx``, ``beam_idx`` and
            ``gulp_channel_idx`` columns.
        threshold (float): S/N level that defines the signal edge.
        max_extent (int): Maximum number of channels to scan on each side.
        mm (SignalExtentMan): Optional kernel manager to reuse; a new one is created
            if ``None``.

    Returns:
        (np.ndarray, np.ndarray): int32 ``(edge_l, edge_u)`` per hit, as in
        ``get_signal_extent``.

    Raises:
        RuntimeError: If any hit's peak value is below ``threshold`` or NaN.
    """
    n_hits = len(hits)
    if n_hits == 0:
        return np.zeros(0, dtype='int32'), np.zeros(0, dtype='int32')

    d_col = hits['driftrate_idx'].to_numpy(dtype='int32')
    p_col = hits['beam_idx'].to_numpy(dtype='int32')
    g_col = hits['gulp_channel_idx'].to_numpy(dtype='int32')
    data = dedopp_array.data

    if is_cupy_array(data):
        from ...kernels.signal_extent import SignalExtentMan
        se = mm if isinstance(mm, SignalExtentMan) else SignalExtentMan()
        se.init(n_hits)
        return se.execute(data, d_col, p_col, g_col, threshold=threshold, max_extent=max_extent)

    edges_l = np.zeros(n_hits, dtype='int32')
    edges_u = np.zeros(n_hits, dtype='int32')
    for ii in range(n_hits):
        e_l, e_u = get_signal_extent(
            data, int(d_col[ii]), int(p_col[ii]), int(g_col[ii]),
            threshold=threshold, max_extent=max_extent,
        )
        edges_l[ii] = e_l
        edges_u[ii] = e_u
    return edges_l, edges_u
