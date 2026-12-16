""" Tests for band-edge handling in dedoppler and blank_hits kernels (issue #86)

Samples that drift past the edge of the spectrum must be dropped, not wrapped
into the neighbouring timestep's spectrum.
"""
import cupy as cp
import numpy as np
from astropy import units as u
from astropy.time import Time

from hyperseti.data_array import from_metadata
from hyperseti.kernels.dedoppler import DedopplerMan
from hyperseti.kernels.blank_hits import BlankHitsMan

N_TIME, N_CHAN = 32, 1024

def _make_array(data: np.ndarray):
    metadata = {'frequency_start': 1000*u.MHz,
                'time_start': Time('2025-01-01T00:00:00'),
                'time_step': 1.0*u.s,
                'frequency_step': 1.0*u.Hz,
                'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(cp.asarray(data), metadata)


def _run_dedopp(data: np.ndarray, shifts: list, kernel: str='dedoppler'):
    """ Run DedopplerMan directly with an explicit list of total channel shifts """
    d_arr = _make_array(data)
    N_time, N_beam, N_chan = data.shape
    mm = DedopplerMan()
    mm.init(N_time, N_beam, N_chan, len(shifts), kernel=kernel)
    out = mm.execute(d_arr, cp.asarray(shifts, dtype='int32'))
    if kernel == 'ddsk':
        out = out[0]
    return cp.asnumpy(out)


def test_dedoppler_no_wrap_at_band_edge():
    """ Energy in channel 0 must not leak into top-edge channels via wrapping """
    data = np.zeros((N_TIME, 1, N_CHAN), dtype='float32')
    data[:, 0, 0] = 1.0
    shifts = [0, 4, 16, 31, -4, -16, -31]

    for kernel in ('dedoppler', 'ddsk'):
        dd = _run_dedopp(data, shifts, kernel=kernel)

        # Top-edge channels: a positive drift runs off the top of the band. Before
        # the fix it wrapped into channel 0 of the next spectrum and picked up signal.
        assert np.all(dd[:, 0, N_CHAN - 64:] == 0), kernel

        # Zero drift at channel 0 sums all T samples. The old flat-index check
        # (idx > 0) skipped element 0, giving (T-1) / sqrt(T).
        assert np.isclose(dd[0, 0, 0], N_TIME / np.sqrt(N_TIME)), kernel


def test_dedoppler_negative_drift_no_wrap():
    """ Energy in the last channel must not leak into low channels via wrapping """
    data = np.zeros((N_TIME, 1, N_CHAN), dtype='float32')
    data[:, 0, N_CHAN - 1] = 1.0
    dd = _run_dedopp(data, [-4, -16, -31])
    assert np.all(dd[:, 0, :64] == 0)


def test_dedoppler_multibeam_and_dtype():
    """ Multi-beam (strided) and non-float32 input must be read correctly """
    data = np.zeros((N_TIME, 2, N_CHAN), dtype='uint8')
    data[:, 1, 100] = 1     # Tone only in beam 1
    dd = _run_dedopp(data, [0])
    assert dd[0, 0].max() == 0
    assert np.isclose(dd[0, 1, 100], N_TIME / np.sqrt(N_TIME))
    assert np.count_nonzero(dd[0, 1]) == 1


def test_blank_hits_no_wrap_at_band_edge():
    """ Blanking a hit drifting off the band edge must not touch the next spectrum """
    data = cp.ones((N_TIME, 1, N_CHAN), dtype='float32')
    cidx    = cp.asarray([N_CHAN - 2], dtype='int32')   # starts near top edge
    shift   = cp.asarray([1], dtype='int32')            # +1 channel per timestep
    pad_lo  = cp.asarray([-2], dtype='int32')
    pad_hi  = cp.asarray([2], dtype='int32')

    bm = BlankHitsMan()
    bm.init(N_TIME, 1, N_CHAN, 1)
    bm.execute(data, cidx, shift, pad_lo, pad_hi)
    d = cp.asnumpy(data)[:, 0]

    # Only the top few channels may be blanked; low channels must be untouched
    assert np.all(d[:, :N_CHAN - 8] == 1)
    # Hit itself is blanked while on the band, along with padding
    assert d[0, N_CHAN - 2] == 0 and d[0, N_CHAN - 1] == 0 and d[0, N_CHAN - 3] == 0
    assert d[1, N_CHAN - 1] == 0
