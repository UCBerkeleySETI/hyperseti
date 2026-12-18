"""Read sigproc filterbank (.fil) files into a memory-mapped DataArray."""
import os
import numpy as np
from astropy import units as u
# Filterbank reading
from hyperseti.thirdparty import sigproc
from hyperseti.dimension_scale import TimeScale, DimensionScale
from hyperseti.data_array import DataArray

# Map sigproc 'nbits' header value to numpy dtype (same convention as blimpy).
# Sub-byte widths (1, 2, 4 bits) cannot be memory-mapped, so are not supported.
NBITS_TO_DTYPE = {
    8:  'uint8',
    16: 'uint16',
    32: 'float32',
}

def from_fil(filename: str | os.PathLike, mode: str='r') -> DataArray:
    """ Create a DataArray from a sigproc filterbank file

    Args:
        filename (str or PathLike): Path to filterbank file.
        mode (str): np.memmap mode. Default 'r' (readonly).

    Returns:
        DataArray: DataArray with mem-mapped filterbank data, dims ('time', 'beam_id',
        'frequency') and units 'counts'.

    Raises:
        ValueError: if the header's nbits is not 8, 16 or 32.

    Notes:
        Data keep the file's native dtype (uint8, uint16 or float32), as set by
        the 'nbits' header keyword. They are converted to float32 when copied to
        the GPU by the pipeline.

        Sigproc data are ordered (time, IF, channel), so the second ('beam_id') axis
        has 'nifs' entries (default 1). 'nbeams' and 'ibeam' describe the receiver
        (total beams, and which beam this file holds; e.g. ATA and Parkes write one
        beam per file with nbeams > 1) and are stored in attrs, not used for the shape.
    """
    from astropy.coordinates import Angle, SkyCoord   # slow import, only when needed
    filename = os.fspath(filename)
    hdr    = sigproc.read_header(filename)
    hdrlen = sigproc.len_header(filename)
    n_int  = sigproc.calc_n_ints_in_file(filename)
    n_ifs  = hdr.get('nifs', 1)
    shape  = (n_int, n_ifs, hdr['nchans'])

    nbits = hdr.get('nbits', 32)
    if nbits not in NBITS_TO_DTYPE:
        raise ValueError(f"from_fil: nbits={nbits} is not supported "
                         f"(supported: {sorted(NBITS_TO_DTYPE)}): {filename}")
    data   = np.memmap(filename=filename, dtype=NBITS_TO_DTYPE[nbits], mode=mode, offset=hdrlen, shape=shape)

    attrs = {'name': os.path.basename(filename),
             'source': hdr.get('source_name', 'UNKNOWN'),
             'sky_coord': SkyCoord(
                 hdr.get('src_raj', Angle(0, unit=u.hour)),
                 hdr.get('src_dej', Angle(0, unit=u.deg)),
             )}
    # Optional header values used for coarse channel / telescope-specific processing
    for key in ('telescope_id', 'machine_id', 'nfpc', 'nbeams', 'ibeam'):
        if key in hdr:
            attrs[key] = int(hdr[key])

    dims  = ('time', 'beam_id', 'frequency')
    scales = {
        'time':      TimeScale('time', hdr['tstart'], hdr['tsamp'], data.shape[0], time_format='mjd', time_delta_format='sec'),
        'beam_id':   DimensionScale('beam_id', 0, 1, data.shape[1], units=''),
        'frequency': DimensionScale('frequency', hdr['fch1'], hdr['foff'], data.shape[2], units='MHz')
    }

    d = DataArray(data, dims, scales, attrs, units='counts')
    d._filename = filename
    return d
