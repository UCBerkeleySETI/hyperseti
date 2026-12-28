from __future__ import annotations

import os
from typing import Any

import h5py

from ..core.data_array import DataArray
from ..thirdparty import sigproc
from .filterbank import from_fil
from .hdf5 import from_h5


def load_data(filename: str | os.PathLike | DataArray | Any) -> DataArray:
    """ Load file and return data array

    Args:
        filename (str, PathLike, DataArray, or setigen.Frame): Data source to load.

    Returns:
        DataArray: Loaded DataArray object.

    Raises:
        RuntimeError: If the input is not a supported file format or object type.
    """
    if isinstance(filename, DataArray):
        return filename
    if isinstance(filename, (str, os.PathLike)):
        path = os.fspath(filename)
        if h5py.is_hdf5(path):
            return from_h5(path)
        if sigproc.is_filterbank(path):
            return from_fil(path)
        raise RuntimeError("Only HDF5/filterbank files or DataArray/setigen.Frame objects are currently supported")
    if type(filename).__module__.startswith('setigen'):
        from setigen import Frame
        if isinstance(filename, Frame):
            from .setigen import from_setigen
            return from_setigen(filename)
    raise RuntimeError("Only HDF5/filterbank files or DataArray/setigen.Frame objects are currently supported")