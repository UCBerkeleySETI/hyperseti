""" Dedoppler drift paths round, rather than truncate, the per-timestep channel offset

(The path offset is now round(shift * t / (T - 1)), so shift is the total offset between the
first and last samples; the history below used the earlier T denominator.)

With offset = trunc(shift * t / T), shifts of +-1 never move (trunc(t / T) = 0 for t < T), so
they sum exactly the same samples as shift 0. A stationary tone then ties across shifts -1, 0,
+1, the argmax picks whichever comes first in the plan, and the tone is reported at drift
+-delta_dd, escaping any zero-drift cut. On GBT data (foff < 0, so the plan is descending) this
labelled every stationary tone -delta_dd: 36% of hits on one MLC scan.
"""
import cupy as cp
import numpy as np
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import from_metadata
from hyperseti.kernels.dedoppler import DedopplerMan
from hyperseti.kernels.blank_hits import BlankHitsMan


def _path(shift: int, T: int) -> np.ndarray:
    """ Reference drift path: round(|shift| * t / (T - 1)) half away from zero, signed.

    shift is the total offset between the first and last samples, (T - 1) intervals apart.
    """
    t = np.arange(T)
    Tm = max(T - 1, 1)
    return np.sign(shift) * ((abs(shift) * t + Tm // 2) // Tm)


def _array(data, foff=1.0):
    md = {'frequency_start': 1000*u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': 1.0*u.s, 'frequency_step': foff*u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(cp.asarray(data), md)


def _dedopp(data, shifts):
    T, B, F = data.shape
    mm = DedopplerMan()
    mm.init(T, B, F, len(shifts), kernel='dedoppler')
    return cp.asnumpy(mm.execute(_array(data), cp.asarray(shifts, dtype='int32')))


def test_shift_one_differs_from_zero():
    """ Shifts -1, 0, +1 must trace different paths, so a stationary tone peaks only at 0 """
    for T in (16, 15, 32):
        F, c0 = 256, 100
        data = np.zeros((T, 1, F), dtype='float32')
        data[:, 0, c0] = 1.0
        shifts = [1, 0, -1]                      # descending, as for foff < 0
        dd = _dedopp(data, shifts)[:, 0, c0]
        assert np.argmax(dd) == 1, (T, dd)
        assert dd[1] > dd[0] and dd[1] > dd[2], (T, dd)


def test_kernel_follows_rounded_path():
    """ For each shift the kernel sums exactly the samples on the rounded path """
    rng = np.random.default_rng(1)
    for T in (16, 15):
        F, c0 = 2048, 1000
        shifts = list(range(-40, 41)) + [-257, 255, 511]
        for s in shifts:
            data = rng.normal(0, 0.01, (T, 1, F)).astype('float32')
            path = c0 + _path(s, T)
            data[np.arange(T), 0, path] += 1.0
            dd = _dedopp(data, shifts)[:, 0, c0]
            best = shifts[int(np.argmax(dd))]
            assert best == s, (T, s, best)
            # Full signal recovered: sum of T unit samples, normalised by sqrt(T)
            assert abs(dd[shifts.index(s)] - T / np.sqrt(T)) < 0.2, (T, s, dd[shifts.index(s)])


def test_blank_hits_uses_same_path():
    """ blank_hits kernel blanks exactly the rounded path (no padding) """
    for T in (16, 15):
        F, c0 = 2048, 1000
        for s in (-37, -1, 0, 1, 2, 7, 37):
            data = np.ones((T, 1, F), dtype='float32')
            d_gpu = cp.asarray(data)
            bm = BlankHitsMan()
            bm.init(T, 1, F, 1)
            bm.execute(d_gpu, cp.asarray([c0], dtype='int32'), cp.asarray([s], dtype='int32'),
                       cp.asarray([0], dtype='int32'), cp.asarray([0], dtype='int32'),
                       cp.asarray([0], dtype='int32'))
            d = cp.asnumpy(d_gpu)[:, 0]
            zeros = [int(np.flatnonzero(d[t] == 0)[0]) for t in range(T)]
            assert zeros == list(c0 + _path(s, T)), (T, s)
            assert (d == 0).sum() == T, (T, s)
