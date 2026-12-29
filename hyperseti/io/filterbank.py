"""Read sigproc filterbank (.fil) files into a memory-mapped DataArray."""
from __future__ import annotations

import os
import numpy as np

from ..core.data_array import DataArray
from ..thirdparty import sigproc
from ._header import data_array_from_header

# Map sigproc 'nbits' header value to numpy dtype (same convention as blimpy).
# Sub-byte widths (1, 2, 4 bits) cannot be memory-mapped, so are not supported.
NBITS_TO_DTYPE = {
    8:  'uint8',
    16: 'uint16',
    32: 'float32',
}


def _read_header_and_offset(filename: str) -> tuple[dict, int]:
    """Read a sigproc filterbank header and return ``(header_dict, data_byte_offset)``."""
    with open(filename, 'rb') as fh:
        header_dict = {}
        keyword, value, _ = sigproc.read_next_header_keyword(fh)
        if keyword != 'HEADER_START':
            raise RuntimeError(f"Not a valid sigproc filterbank file: {filename}")
        while True:
            keyword, value, _ = sigproc.read_next_header_keyword(fh)
            if keyword == 'HEADER_END':
                return header_dict, fh.tell()
            header_dict[keyword] = value


def from_fil(filename: str | os.PathLike, mode: str='r') -> DataArray:
    """ Create a DataArray from a sigproc filterbank file

    Args:
        filename (str or PathLike): Path to filterbank file.
        mode (str): np.memmap mode. Default 'r' (readonly).

    Returns:
        DataArray: DataArray with mem-mapped filterbank data, dims ('time', 'beam_id',
        'frequency') and units 'counts'.

    Raises:
        ValueError: if the header's nbits is not 8, 16 or 32, or a header keyword is unknown.

    Notes:
        Data keep the file's native dtype (uint8, uint16 or float32), as set by
        the 'nbits' header keyword. They are converted to float32 when copied to
        the GPU by the pipeline.

        Sigproc data are ordered (time, IF, channel), so the second ('beam_id') axis
        has 'nifs' entries (default 1). 'nbeams' and 'ibeam' describe the receiver
        (total beams, and which beam this file holds; e.g. ATA and Parkes write one
        beam per file with nbeams > 1) and are stored in attrs, not used for the shape.
    """
    filename = os.fspath(filename)
    hdr, hdrlen = _read_header_and_offset(filename)

    nbits = hdr.get('nbits', 32)
    if nbits not in NBITS_TO_DTYPE:
        raise ValueError(f"from_fil: nbits={nbits} is not supported "
                         f"(supported: {sorted(NBITS_TO_DTYPE)}): {filename}")

    n_ifs = hdr.get('nifs', 1)
    n_bytes = nbits // 8
    n_bytes_data = os.path.getsize(filename) - hdrlen
    n_int = int(n_bytes_data // (n_bytes * hdr['nchans'] * n_ifs))
    shape = (n_int, n_ifs, hdr['nchans'])

    data = np.memmap(filename=filename, dtype=NBITS_TO_DTYPE[nbits], mode=mode, offset=hdrlen, shape=shape)

    return data_array_from_header(data, hdr, filename, default_source='UNKNOWN')
