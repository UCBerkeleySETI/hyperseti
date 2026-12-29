"""Signal extents: how many channels around a peak stay above a threshold."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .gpu import to_numpy

if TYPE_CHECKING:
    import cupy as cp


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
