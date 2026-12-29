"""Read filterbank-style HDF5 files into a DataArray."""
from __future__ import annotations

import os

from ..core.data_array import DataArray
from ._header import data_array_from_header

# HDF5 reading
import hdf5plugin
import h5py


def from_h5(filename: str | os.PathLike,
            rdcc_nbytes: int = 128 * 1024 * 1024,
            rdcc_nslots: int = 10007) -> DataArray:
    """ Create a DataArray from a HDF5 file 

    The file must hold a 'data' dataset of shape (time, beam_id, frequency) with sigproc
    header values (tstart in MJD, tsamp in s, fch1 and foff in MHz) as attributes. The
    file stays open, as ``DataArray.fh``, until ``DataArray.close()`` is called.
    
    Args:
        filename (str or PathLike): Path to h5 file (in filterbank-style format)
        rdcc_nbytes (int): HDF5 raw data chunk cache size in bytes (default 128 MiB).
            Allocated lazily by HDF5 for chunks actually read; sizing it above one
            coarse channel across all timesteps prevents repeated decompression when
            reading sub-coarse-channel gulps.
        rdcc_nslots (int): Number of chunk-cache hash slots (prime; default 10007).
    
    Returns:
        DataArray: DataArray backed by the h5py dataset (data are read on access), with
        dims ('time', 'beam_id', 'frequency') and units 'counts'.
    """

    filename = os.fspath(filename)
    h5 = h5py.File(filename, mode='r', rdcc_nbytes=rdcc_nbytes, rdcc_nslots=rdcc_nslots)
    try:
        data = h5['data']
        d = data_array_from_header(data, data.attrs, filename, default_source='')
        d.fh = h5
        return d
    except Exception:
        h5.close()
        raise
