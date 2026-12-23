""" Coarse channel metadata: fine channels per coarse channel (nfpc), DC bins, telescope IDs

Used to label hits with a coarse channel number, and to locate the DC spike at the
centre of each FFT-channelised coarse channel. hyperseti does not use coarse channels
to choose a gulp size: gulps should be much smaller than a coarse channel, so that
bandpass removal works well.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .log import get_logger
logger = get_logger('hyperseti.coarse_channel')

if TYPE_CHECKING:
    from .data_array import DataArray

# Known Breakthrough Listen channelisations: (nfpc, |foff| Hz, tsamp s, name)
# From Lebofsky et al. 2019 (arXiv:1906.07391), as tabulated in bliss (core/scan.cpp)
KNOWN_CHANNELIZATIONS = (
    (1033216,      2.84,   17.98,      'HSR-Rev1A'),
    (      8, 366210.0,     0.00034953, 'HTR-Rev1A'),
    (   1024,   2860.0,     1.06,       'MR-Rev1A'),
    ( 999424,      2.93,   17.4,       'HSR-Rev1B'),
    (      8, 366210.0,     0.00034953, 'HTR-Rev1B'),
    (   1024,   2860.0,     1.02,       'MR-Rev1B'),
    (1048576,      2.79,   18.25,      'HSR-Rev2A'),
    (      8, 366210.0,     0.00034953, 'HTR-Rev2A'),
    (   1024,   2860.0,     1.07,       'MR-Rev2A'),
)

# Sigproc telescope_id values (sigproc aliases.c), plus common names
TELESCOPE_IDS = {
    'fake': 0, 'arecibo': 1, 'ooty': 2, 'nancay': 3, 'parkes': 4, 'jodrell': 5,
    'gbt': 6, 'greenbank': 6, 'gmrt': 7, 'effelsberg': 8, 'ata': 9, 'srt': 10,
    'lofar': 11, 'vla': 12, 'meerkat': 64,
}


def telescope_id(name_or_id: str | int | float | None) -> int | None:
    """ Convert a telescope name (e.g. 'GBT') or sigproc ID to a sigproc telescope ID

    Args:
        name_or_id (str, int, float or None): telescope name (case, spaces, '_' and '-'
            are ignored; see TELESCOPE_IDS), or a sigproc ID as an integer, a whole float
            (6.0) or a string of digits ('6').

    Returns:
        int or None: sigproc telescope ID, or None if name_or_id is None.

    Raises:
        ValueError: if the name is not in TELESCOPE_IDS, or a float is not whole.
    """
    if name_or_id is None or isinstance(name_or_id, bool):
        return None
    if isinstance(name_or_id, (int, np.integer)):
        return int(name_or_id)
    if isinstance(name_or_id, (float, np.floating)) and float(name_or_id).is_integer():
        return int(name_or_id)
    if isinstance(name_or_id, str) and name_or_id.strip().isdecimal():
        return int(name_or_id)
    key = str(name_or_id).lower().replace(' ', '').replace('_', '').replace('-', '')
    if key not in TELESCOPE_IDS:
        raise ValueError(f"Unknown telescope '{name_or_id}'. Known: {sorted(TELESCOPE_IDS)}")
    return TELESCOPE_IDS[key]


def infer_nfpc(n_chan: int, foff_hz: float, tsamp_s: float,
               nfpc: int | None = None) -> tuple[int | None, str]:
    """ Infer number of fine channels per coarse channel

    Without a header value, matches against KNOWN_CHANNELIZATIONS: n_chan must be a
    multiple of the scheme's nfpc, and abs(foff) and abs(tsamp) must each be within 0.1 (Hz, s)
    of the scheme's values.

    Args:
        n_chan (int): Total number of fine channels in file.
        foff_hz (float): Fine channel width in Hz.
        tsamp_s (float): Sampling time in s.
        nfpc (int or None): Value from file header ('nfpc'), if present. Takes priority
            when > 0.

    Returns:
        (nfpc, scheme): nfpc (int or None, None if it cannot be inferred) and scheme (str:
        'header', the channelisation name such as 'HSR-Rev2A', or 'unknown').
    """
    if nfpc is not None and nfpc > 0:
        return int(nfpc), 'header'
    if n_chan <= 0:
        return None, 'unknown'
    for n, df, dt, name in KNOWN_CHANNELIZATIONS:
        if n_chan % n == 0 and abs(abs(foff_hz) - df) < 0.1 and abs(abs(tsamp_s) - dt) < 0.1:
            return n, name
    return None, 'unknown'


def get_nfpc(data_array: DataArray) -> int | None:
    """ Return fine channels per coarse channel for a DataArray (None if unknown)

    Uses data_array.attrs['nfpc'] if present, else known BL channelisations.
    The total channel count comes from the parent array if this is a slice (gulp).

    Args:
        data_array (DataArray): data with a 'frequency' axis, possibly a gulp. Arrays with
            no 'time' axis (dedoppler output) must have 'integration_time' and
            'n_integration' in attrs, from which the sampling time is derived.

    Returns:
        int or None: fine channels per coarse channel, or None if it cannot be inferred.
    """
    attrs = data_array.attrs
    explicit = attrs.get('nfpc', None)
    if explicit is not None and int(explicit) > 0:
        nfpc = int(explicit)
        logger.debug(f"get_nfpc: nfpc={nfpc} (header)")
        return nfpc
    freq_axis = data_array.dims.index('frequency') if 'frequency' in data_array.dims else -1
    if data_array.parent_shape is not None:
        n_chan = data_array.parent_shape[freq_axis]
    else:
        n_chan = data_array.shape[freq_axis]
    if 'time' in data_array.dims:
        tsamp = data_array.time.step.to('s').value
    elif 'integration_time' in attrs and 'n_integration' in attrs and attrs['n_integration']:
        # Dedoppler arrays have no time axis; dedoppler() stores the integration info
        tsamp = attrs['integration_time'].to('s').value / attrs['n_integration']
    else:
        logger.debug("get_nfpc: could not determine sampling time to infer nfpc")
        return None
    nfpc, scheme = infer_nfpc(n_chan, data_array.frequency.step.to('Hz').value,
                              tsamp, explicit)
    if nfpc is None:
        logger.debug("get_nfpc: could not infer fine channels per coarse channel")
    else:
        logger.debug(f"get_nfpc: nfpc={nfpc} ({scheme})")
    return nfpc


def gulp_channel_offset(data_array: DataArray) -> int:
    """ Absolute channel index of the first channel in a (possibly sliced) DataArray

    Args:
        data_array (DataArray): data with a 'frequency' dimension.

    Returns:
        int: start of the frequency slice in data_array.slice_info, or 0 if the array is
        not a slice.
    """
    if data_array.slice_info is None:
        return 0
    freq_axis = data_array.dims.index('frequency') if 'frequency' in data_array.dims else -1
    fs = data_array.slice_info[freq_axis]
    return 0 if fs.start is None else int(fs.start)


def check_gulp_size(nfpc: int | None, gulp_size: int, n_chan: int, n_overlap: int = 0,
                    overlap_is_auto: bool = False) -> None:
    """ Warn if the gulp stride does not evenly divide a coarse channel.

    ``plan_gulps`` always aligns gulps so none straddle a coarse-channel edge; this
    warns when the stride (``gulp_size - n_overlap``) does not divide ``nfpc`` evenly,
    meaning the final gulp in each coarse channel overlaps more than ``n_overlap``.
    Does nothing if ``nfpc`` is None or a single gulp covers the whole band.

    The search is still correct (hits are owned by the middle of each overlap), so the
    message is only logged at debug level when the overlap was chosen automatically: the
    auto overlap almost never divides a coarse channel, and the user did not pick it.

    Args:
        nfpc (int or None): fine channels per coarse channel (None if unknown).
        gulp_size (int): channels per gulp.
        n_chan (int): total number of channels.
        n_overlap (int): channels of overlap between consecutive gulps.
        overlap_is_auto (bool): ``n_overlap`` came from ``auto_overlap`` rather than the
            user; log at debug level instead of warning.
    """
    if nfpc is None or gulp_size >= n_chan or gulp_size >= nfpc:
        return
    stride = gulp_size - n_overlap
    if stride <= 0 or nfpc % stride != 0:
        log = logger.debug if overlap_is_auto else logger.warning
        log(f"gulp_size ({gulp_size}) with overlap ({n_overlap}, step {stride}) does not divide "
                       f"fine channels per coarse channel ({nfpc}): the final gulp in each coarse channel "
                       f"will shift back to stay within the coarse channel.")
