import os
import numpy as np
from astropy.coordinates import SkyCoord
# Filterbank reading
from hyperseti.thirdparty import sigproc
from hyperseti.dimension_scale import TimeScale, DimensionScale
from hyperseti.data_array import DataArray

def from_fil(filename: str, mode: str='r') -> DataArray:
    """ Create a DataArray from a sigproc filterbank file

    Args:
        filename (str): Path to filterbank file.
        mode (str): File read mode. Default 'r' (readonly).

    Returns a DataArray object with mem-mapped filterbank data.
    """
    hdr    = sigproc.read_header(filename)
    hdrlen = sigproc.len_header(filename)
    n_int  = sigproc.calc_n_ints_in_file(filename)
    n_beams = hdr.get('nbeams', 1)
    shape  = (n_int,  n_beams, hdr['nchans'])
    data   = np.memmap(filename=filename, dtype='float32', mode=mode, offset=hdrlen, shape=shape)

    attrs = {'name': os.path.basename(filename),
             'source': hdr['source_name'],
             'sky_coord':  SkyCoord(hdr['src_raj'], hdr['src_dej'])}

    dims  = ('time', 'beam_id', 'frequency')
    scales = {
        'time':      TimeScale('time', hdr['tstart'], hdr['tsamp'], data.shape[0], time_format='mjd', time_delta_format='sec'),
        'beam_id':   DimensionScale('beam_id', 0, 0, data.shape[1], units=''),
        'frequency': DimensionScale('frequency', hdr['fch1'], hdr['foff'], data.shape[2], units='MHz')
    }

    d = DataArray(data, dims, scales, attrs, units='counts')
    d._filename = filename
    return d
