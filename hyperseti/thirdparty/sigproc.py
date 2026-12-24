# https://github.com/UCBerkeleySETI/blimpy/blob/master/blimpy/io/sigproc.py
# BSD 3-Clause License
# Author: Danny C. Price 
import struct
import numpy as np
from astropy import units as u
# astropy.coordinates.Angle is imported where used (slow import)
import os

###
# Header parsing
###

# Dictionary of allowed keywords and their types
# Here are the keywordss that a filter bank file may
# contain.  Items marked with "[*]" are not yet # supported.  See docs for
# indivisuabl attribtues for more detailed info.
#
#   * telescope_id (int): 0=fake data; 1=Arecibo; 2=Ooty... others to be added
#   * machine_id (int): 0=FAKE; 1=PSPM; 2=WAPP; 3=OOTY... others to be added
#   * data_type (int): 1=blimpy; 2=time series... others to be added
#   * rawdatafile (string): the name of the original data file
#   * source_name (string): the name of the source being observed by the telescope
#   * barycentric (int): equals 1 if data are barycentric or 0 otherwise
#   * pulsarcentric (int): equals 1 if data are pulsarcentric or 0 otherwise
#   * az_start (double): telescope azimuth at start of scan (degrees)
#   * za_start (double): telescope zenith angle at start of scan (degrees)
#   * src_raj (double): right ascension (J2000) of source (hours, converted from hhmmss.s)
#   * src_dej (double): declination (J2000) of source (degrees, converted from ddmmss.s)
#   * tstart (double): time stamp (MJD) of first sample
#   * tsamp (double): time interval between samples (s)
#   * nbits (int): number of bits per time sample
#   * nsamples (int): number of time samples in the data file (rarely used any more)
#   * fch1 (double): centre frequency (MHz) of first blimpy channel
#   * foff (double): blimpy channel bandwidth (MHz)
#   * FREQUENCY_START [*] (character): start of frequency table (see below for explanation)
#   * fchannel [*] (double): frequency channel value (MHz)
#   * FREQUENCY_END [*] (character): end of frequency table (see below for explanation)
#   * nchans (int): number of blimpy channels
#   * nifs (int): number of seperate IF channels
#   * refdm (double): reference dispersion measure (pc/cm**3)
#   * period (double): folding period (s)
#   * nbeams (int):total number of beams (?)
#   * ibeam (int): number of the beam in this file (?)

header_keyword_types = {
    'telescope_id' : '<l',
    'machine_id'   : '<l',
    'data_type'    : '<l',
    'barycentric'  : '<l',
    'pulsarcentric': '<l',
    'nbits'        : '<l',
    'nsamples'     : '<l',
    'nchans'       : '<l',
    'nifs'         : '<l',
    'nbeams'       : '<l',
    'ibeam'        : '<l',
    'nfpc'         : '<l',
    'rawdatafile'  : 'str',
    'source_name'  : 'str',
    'az_start'     : '<d',
    'za_start'     : '<d',
    'tstart'       : '<d',
    'tsamp'        : '<d',
    'fch1'         : '<d',
    'foff'         : '<d',
    'refdm'        : '<d',
    'period'       : '<d',
    'src_raj'      : 'angle',
    'src_dej'      : 'angle',
}


def len_header(filename):
    """ Return the length of the blimpy header, in bytes

    Args:
        filename (str): name of file to open

    Returns:
        idx_end (int): length of header, in bytes
    """
    GULP = 4096
    marker = b'HEADER_END'
    overlap = len(marker) - 1
    with open(filename, 'rb') as f:
        tail = b''
        offset = 0
        while True:
            chunk = f.read(GULP)
            if not chunk:
                raise ValueError(f"HEADER_END not found in file: {filename}")
            buf = tail + chunk
            pos = buf.find(marker)
            if pos != -1:
                return offset - len(tail) + pos + len(marker)
            offset += len(chunk)
            tail = buf[-overlap:] if len(buf) >= overlap else buf


def read_next_header_keyword(fh):
    """

    Args:
        fh (file): file handler

    Returns:
    """
    raw_len = fh.read(4)
    if len(raw_len) < 4:
        raise EOFError("Unexpected EOF reading sigproc header keyword length")
    n_bytes = struct.unpack('<I', raw_len)[0]

    if n_bytes > 255:
        n_bytes = 16

    kw_bytes = fh.read(n_bytes)
    if len(kw_bytes) < n_bytes:
        raise EOFError("Unexpected EOF reading sigproc header keyword")
    keyword = kw_bytes.decode('ascii')

    if keyword in ('HEADER_START', 'HEADER_END'):
        return keyword, 0, fh.tell()
    if keyword not in header_keyword_types:
        raise ValueError(f"Unknown sigproc header keyword {keyword!r} in {getattr(fh, 'name', 'file')}")
    dtype = header_keyword_types[keyword]
    idx = fh.tell()
    if dtype == '<l':
        val = struct.unpack(dtype, fh.read(4))[0]
    if dtype == '<d':
        val = struct.unpack(dtype, fh.read(8))[0]
    if dtype == 'str':
        raw_slen = fh.read(4)
        if len(raw_slen) < 4:
            raise EOFError("Unexpected EOF reading sigproc string length")
        str_len = struct.unpack('<I', raw_slen)[0]
        if str_len > 10 * 1024 * 1024:
            raise ValueError(f"Unreasonable sigproc string length ({str_len} bytes) for keyword {keyword!r}")
        raw_str = fh.read(str_len)
        if len(raw_str) < str_len:
            raise EOFError(f"Unexpected EOF reading sigproc string for keyword {keyword!r}")
        val = raw_str.decode('ascii')
    if dtype == 'angle':
        from astropy.coordinates import Angle
        val = struct.unpack('<d', fh.read(8))[0]
        val = fil_double_to_angle(val)
        if keyword == 'src_raj':
            val = Angle(val, unit=u.hour)
        else:
            val = Angle(val, unit=u.deg)
    return keyword, val, idx


def is_filterbank(filename):
    """ Open file and confirm if it is a filterbank file or not. """
    with open(filename, 'rb') as fh:
        try:
            keyword, _, _ = read_next_header_keyword(fh)
            return keyword == 'HEADER_START'
        except (KeyError, AssertionError, EOFError, UnicodeDecodeError,
                IndexError, struct.error, ValueError):
            return False


def read_header(filename, return_idxs=False):
    """ Read blimpy header and return a Python dictionary of key:value pairs

    Args:
        filename (str): name of file to open

    Optional args:
        return_idxs (bool): Default False. If true, returns the file offset indexes
                            for values

    returns

    """
    with open(filename, 'rb') as fh:
        header_dict = {}
        header_idxs = {}

        # Check this is a blimpy file
        keyword, value, idx = read_next_header_keyword(fh)

        try:
            assert keyword == 'HEADER_START'
        except AssertionError:
            raise RuntimeError("Not a valid blimpy file.")

        while True:
            keyword, value, idx = read_next_header_keyword(fh)
            if keyword == 'HEADER_END':
                break
            header_dict[keyword] = value
            header_idxs[keyword] = idx

    if return_idxs:
        return header_idxs
    return header_dict

def fil_double_to_angle(angle):
    """ Reads a little-endian double in ddmmss.s (or hhmmss.s) format and then
    converts to Float degrees (or hours).  This is primarily used to read
    src_raj and src_dej header values. """

    negative = (angle < 0.0)
    angle = np.abs(angle)

    dd = np.floor((angle / 10000))
    angle -= 10000 * dd
    mm = np.floor((angle / 100))
    ss = angle - 100 * mm
    dd += mm/60.0 + ss/3600.0

    if negative:
        dd *= -1

    return dd

###
# sigproc writing functions
###

def to_sigproc_keyword(keyword, value=None):
    """ Generate a serialized string for a sigproc keyword:value pair

    If value=None, just the keyword will be written with no payload.
    Data type is inferred by keyword name (via a lookup table)

    Args:
        keyword (str): Keyword to write
        value (None, float, str, double or angle): value to write to file

    Returns:
        value_str (str): serialized string to write to file.
    """
    serialized = struct.pack('<i', len(keyword)) + keyword.encode('ascii')
    if value is None:
        return serialized

    dtype = header_keyword_types[keyword]
    if dtype == 'angle':
        return serialized + to_sigproc_angle(value)
    if dtype == 'str':
        value = value.encode('ascii') if isinstance(value, str) else value
        return serialized + struct.pack('<i', len(value)) + value
    return serialized + struct.pack(dtype, int(value) if dtype == '<l' else float(value))

def generate_sigproc_header(f):
    """ Generate a serialzed sigproc header which can be written to disk.

    Args:
        f (Filterbank object): Filterbank object for which to generate header

    Returns:
        header_str (str): Serialized string corresponding to header
    """

    header_string = b''
    header_string += to_sigproc_keyword('HEADER_START')

    for keyword, value in f.header.items():
        if keyword in header_keyword_types:
            header_string += to_sigproc_keyword(keyword, value)

    header_string += to_sigproc_keyword('HEADER_END')
    return header_string


def to_sigproc_angle(angle_val):
    """ Convert an astropy.Angle to the ridiculous sigproc angle format double. """
    from astropy.coordinates import Angle   # slow import, only when needed
    if isinstance(angle_val, Angle):
        target_unit = u.hourangle if angle_val.unit in (u.hourangle, u.hour) else u.deg
        val = float(angle_val.to_value(target_unit))
    else:
        val = float(angle_val)
    sign = -1.0 if val < 0 else 1.0
    mag = abs(val)
    d = int(mag)
    rem_m = (mag - d) * 60.0
    m = int(rem_m)
    s = (rem_m - m) * 60.0
    if s >= 60.0 - 1e-12:
        s = 0.0
        m += 1
        if m >= 60:
            m = 0
            d += 1
    sigproc_double = sign * (d * 10000.0 + m * 100.0 + s)
    return struct.pack('<d', sigproc_double)


def calc_n_ints_in_file(filename):
    """ Calculate number of integrations in a given file """
    # Load binary data
    h = read_header(filename)
    n_chans = h['nchans']
    n_ifs   = h.get('nifs', 1)     # optional keyword, defaults to 1
    idx_data = len_header(filename)
    filesize = os.path.getsize(filename)
    n_bytes_data = filesize - idx_data

    n_ints = int((8 * n_bytes_data) // (h['nbits'] * n_chans * n_ifs))

    return n_ints
