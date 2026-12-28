"""Build a DataArray from sigproc-style header values (shared by the .fil and .h5 readers)."""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from ..core.data_array import DataArray
from ..core.dimension_scale import DimensionScale, TimeScale

# Optional header values used for coarse channel / telescope-specific processing
_INT_ATTRS = ('telescope_id', 'machine_id', 'nfpc', 'nbeams', 'ibeam')


def data_array_from_header(data: Any, header: Mapping, filename: str, default_source: str) -> DataArray:
    """Wrap (time, beam_id, frequency) data in a DataArray described by a sigproc-style header.

    Args:
        data (array-like): np.memmap or h5py.Dataset of shape (time, beam_id, frequency).
        header (Mapping): header with tstart (MJD), tsamp (s), fch1 and foff (MHz), and
            optionally source_name, src_raj (hours), src_dej (degrees) and the integer
            values telescope_id, machine_id, nfpc, nbeams and ibeam.
        filename (str): file the data came from.
        default_source (str): source name to use if the header has none.

    Returns:
        DataArray: the data, with units 'counts'.
    """
    source = header.get('source_name', default_source)
    if isinstance(source, bytes):
        source = source.decode('utf-8', errors='replace')
    attrs = {'name': os.path.basename(filename), 'source': source}
    if 'src_raj' in header and 'src_dej' in header:
        from astropy.coordinates import SkyCoord   # slow import, only when needed
        attrs['sky_coord'] = SkyCoord(header['src_raj'], header['src_dej'], unit=('hourangle', 'deg'))
    for key in _INT_ATTRS:
        if key in header:
            attrs[key] = int(header[key])

    n_time, n_beam, n_chan = data.shape
    scales = {
        'time':      TimeScale('time', header['tstart'], header['tsamp'], n_time,
                               time_format='mjd', time_delta_format='sec'),
        'beam_id':   DimensionScale('beam_id', 0, 1, n_beam, units=''),
        'frequency': DimensionScale('frequency', header['fch1'], header['foff'], n_chan, units='MHz'),
    }
    d = DataArray(data, ('time', 'beam_id', 'frequency'), scales, attrs, units='counts')
    d._filename = filename
    return d
