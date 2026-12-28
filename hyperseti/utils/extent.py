"""Signal extents: how many channels around a peak stay above a threshold."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .gpu import is_cupy_array, to_numpy

if TYPE_CHECKING:
    import cupy as cp

    from ..core.data_array import DataArray
    from ..kernels.signal_extent import SignalExtentMan


def get_signal_extent(data: np.ndarray | cp.ndarray, d0: int, p0: int, g0: int,
                      threshold: float = 10, max_extent: int = 512) -> tuple[int, int]:
    """Find the extent (bandwidth) of a signal in channels around (d0, p0, g0).

    Scans along frequency from the peak in each direction until the first channel
    not above ``threshold``.

    Args:
        data (np.ndarray | cp.ndarray): Dedoppler data, shape (drift, beam, frequency).
        d0 (int): Drift-trial index of the peak.
        p0 (int): Beam index of the peak.
        g0 (int): Channel index of the peak within ``data``.
        threshold (float): S/N level that defines the signal edge.
        max_extent (int): Maximum number of channels to scan on each side.

    Returns:
        (int, int): ``(edge_l, edge_u)``, channel offsets from ``g0`` of the first
        channel at or below threshold on each side (``edge_l`` <= 0, ``edge_u`` >= 0).
        If no such channel is found within ``max_extent`` (or the band edge), the
        offset of the scan limit is returned.

    Raises:
        RuntimeError: If the value at the peak is below ``threshold`` or NaN.
    """
    if not (data[d0, p0, g0] >= threshold):
        raise RuntimeError("Signal < threshold. Check indexing is correct")

    N_chan = data.shape[2]
    search_upper = min(g0 + max_extent, N_chan)
    upper_slice = data[d0, p0, g0:search_upper]
    above_thresh_u = to_numpy(upper_slice > threshold)

    if not above_thresh_u.all():
        edge_u = int(np.argmin(above_thresh_u))
    else:
        edge_u = len(upper_slice)

    search_lower = max(g0 - max_extent, 0)
    lower_slice = data[d0, p0, search_lower:g0 + 1]
    above_thresh_l = to_numpy(lower_slice > threshold)

    if not above_thresh_l.all():
        edge_l = len(lower_slice) - 1 - int(np.argmin(above_thresh_l[::-1]))
        edge_l = search_lower + edge_l - g0
    else:
        edge_l = search_lower - g0

    return edge_l, edge_u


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
        from ..kernels.signal_extent import SignalExtentMan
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
