"""Read filterbank-style HDF5 files into a DataArray."""
import os

from ..dimension_scale import TimeScale, DimensionScale
from ..data_array import DataArray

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
        hdr = data.attrs
        source = hdr.get('source_name', '')
        if isinstance(source, bytes):
            source = source.decode('utf-8', errors='replace')
        attrs = {'name': os.path.basename(filename),
                 'source': source}
        if 'src_raj' in hdr and 'src_dej' in hdr:
            from astropy.coordinates import SkyCoord   # slow import, only when needed
            attrs['sky_coord'] = SkyCoord(hdr['src_raj'], hdr['src_dej'], unit=('hourangle', 'deg'))
        # Optional header values used for coarse channel / telescope-specific processing
        for key in ('telescope_id', 'machine_id', 'nfpc', 'nbeams', 'ibeam'):
            if key in hdr:
                attrs[key] = int(hdr[key])
        dims = ('time', 'beam_id', 'frequency')
        scales = {
            'time':      TimeScale('time', hdr['tstart'], hdr['tsamp'], data.shape[0], time_format='mjd', time_delta_format='sec'),
            'beam_id':   DimensionScale('beam_id', 0, 1, data.shape[1], units=''),
            'frequency': DimensionScale('frequency', hdr['fch1'], hdr['foff'], data.shape[2], units='MHz')
        }

        d = DataArray(data, dims, scales, attrs, units='counts')
        d._filename = filename
        d.fh = h5
        return d
    except Exception:
        h5.close()
        raise