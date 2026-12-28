"""Blanking of extreme samples (``preprocess.blank_extrema``)."""
from __future__ import annotations

from ...core.data_array import DataArray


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
