""" Regression tests for multi-beam handling, kernel remainder guards and merge_hits

Covers:
    - hitsearch returning after the first beam (hits in beam 1+ were lost)
    - dedoppler / smear-correction / hit-blanking kernels ignoring the beam axis
    - merge_hits merging hits across different beams
    - kernels skipping channels when N_chan is not a multiple of the block size
    - peak finder with N_chan not a multiple of K, and with a single drift trial
    - DDSK spectral-kurtosis prefactor computed with integer division
"""
import cupy as cp
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import from_metadata
from hyperseti.processing.dedoppler import dedoppler
from hyperseti.processing.hitsearch import hitsearch, merge_hits
from hyperseti.processing.hitsearch import blank_hits_gpu
from hyperseti.kernels.dedoppler import DedopplerMan
from hyperseti.kernels.peak_finder import PeakFinderMan
from hyperseti.kernels.smear_corr import SmearCorrMan, apply_smear_corr


def _make_array(data: np.ndarray, df: float=2.79, dt: float=18.0):
    metadata = {'frequency_start': 1000*u.MHz,
                'time_start': Time('2025-01-01T00:00:00'),
                'time_step': dt*u.s,
                'frequency_step': df*u.Hz,
                'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(cp.asarray(data, dtype='float32'), metadata)


def _zero_drift_idx(dedopp_array):
    return int(np.argmin(np.abs(np.asarray(dedopp_array.drift_rate.data))))


def test_dedoppler_multibeam_wrapper():
    """ Tone only in beam 1 of 3 must appear only in beam 1, with or without boxcar """
    T, F = 16, 4096
    data = np.zeros((T, 3, F), dtype='float32')
    data[:, 1, 2000] = 1.0
    for boxcar_size in (1, 4):
        dd = dedoppler(_make_array(data), max_dd=1.0, plan='optimal', boxcar_size=boxcar_size)
        z = _zero_drift_idx(dd)
        d = cp.asnumpy(dd.data)
        assert np.all(d[:, 0] == 0) and np.all(d[:, 2] == 0)
        assert d[z, 1].max() > 0
        # Same result as running beam 1 on its own
        dd1 = dedoppler(_make_array(data[:, 1:2]), max_dd=1.0, plan='optimal', boxcar_size=boxcar_size)
        assert np.allclose(d[:, 1], cp.asnumpy(dd1.data)[:, 0])


def test_dedoppler_non_multiple_of_block():
    """ Channels beyond the last full CUDA block must still be computed """
    T, F = 16, 1600
    data = np.zeros((T, 1, F), dtype='float32')
    data[:, 0, 1500] = 1.0
    data[:, 0, F - 1] = 2.0
    dd = dedoppler(_make_array(data), max_dd=1.0, plan='optimal')
    z = _zero_drift_idx(dd)
    d = cp.asnumpy(dd.data)
    assert np.isclose(d[z, 0, 1500], T / np.sqrt(T))
    assert np.isclose(d[z, 0, F - 1], 2 * T / np.sqrt(T))


def test_ddsk_prefactor_is_float():
    """ DDSK must use (N*T+1)/(T-1) in floating point, not integer division """
    T, F = 16, 1024
    rng = np.random.default_rng(0)
    data = rng.uniform(1, 3, (T, 1, F)).astype('float32')
    d_arr = _make_array(data, df=1.0, dt=0.5)     # N_acc = 0.5 / (1/2) = 1
    N_acc = 1
    mm = DedopplerMan()
    mm.init(T, 1, F, 1, kernel='ddsk')
    _, sk = mm.execute(d_arr, cp.asarray([0], dtype='int32'))
    S1 = data[:, 0].astype('float64').sum(axis=0)
    S2 = (data[:, 0].astype('float64') ** 2).sum(axis=0)
    ref = (N_acc * T + 1) / (T - 1) * (T * S2 / S1**2 - 1)
    # Integer division would give a prefactor of 1 instead of 17/15 (13% low)
    assert np.allclose(cp.asnumpy(sk)[0, 0], ref, rtol=1e-4)


def test_hitsearch_finds_hits_in_all_beams():
    """ A peak only in beam 1 must be found; hits from every beam must be returned """
    T, F = 16, 4096
    data = np.zeros((T, 2, F), dtype='float32')
    dd = dedoppler(_make_array(data), max_dd=1.0, plan='optimal')

    dd.data[:] = 0
    empty = hitsearch(dd, threshold=20, min_fdistance=8)
    assert isinstance(empty, pd.DataFrame) and len(empty) == 0

    dd.data[5, 1, 1000] = 50.0
    hits = hitsearch(dd, threshold=20, min_fdistance=8)
    assert hits[['beam_idx', 'gulp_channel_idx']].values.tolist() == [[1, 1000]]

    dd.data[3, 0, 3000] = 40.0
    hits = hitsearch(dd, threshold=20, min_fdistance=8)
    assert sorted(hits[['beam_idx', 'gulp_channel_idx']].values.tolist()) == [[0, 3000], [1, 1000]]


def test_hitsearch_single_trial_and_zero_spacing():
    """ max_dd=0 gives a single drift trial; min_fdistance=0 must not crash """
    T, F = 16, 4096
    data = np.zeros((T, 1, F), dtype='float32')
    data[:, 0, 100] = 10.0
    dd = dedoppler(_make_array(data), max_dd=0.0, min_dd=0.0, plan='optimal')
    assert dd.data.shape[0] == 1
    hits = hitsearch(dd, threshold=20, min_fdistance=0)
    assert hits['gulp_channel_idx'].tolist() == [100]


def test_peak_finder_partial_block():
    """ N_chan not a multiple of K: final partial block must be searched """
    rng = np.random.default_rng(1)
    T, F, K = 7, 1000, 64           # 1000 = 15 * 64 + 40
    a = rng.normal(0, 1, (T, F)).astype('float32')
    a[3, 990] = 50.0                # in the partial last block
    pf = PeakFinderMan()
    pf.init(N_chan=F, N_time=T, K=K)
    mv, mf, mt = pf.find_peaks(cp.asarray(a))

    m, m_idx = a.max(axis=0), a.argmax(axis=0)
    starts = np.arange(0, F, K)
    ref_f = np.array([s + np.argmax(m[s:s + K]) for s in starts])
    assert len(mv) == len(starts)
    assert np.array_equal(mf, ref_f)
    assert np.allclose(mv, m[ref_f])
    assert np.array_equal(mt, m_idx[ref_f])
    assert mf[-1] == 990 and mt[-1] == 3


def test_peak_finder_beam_selection():
    """ Searching beam b of a (T, B, F) array must equal searching that beam alone """
    rng = np.random.default_rng(2)
    T, B, F, K = 9, 3, 2048, 32
    a = rng.normal(0, 1, (T, B, F)).astype('float32')
    pf = PeakFinderMan()
    pf.init(N_chan=F, N_time=T, K=K)
    for b in range(B):
        got = pf.find_peaks(cp.asarray(a), beam_id=b)
        ref = pf.find_peaks(cp.asarray(np.ascontiguousarray(a[:, b])))
        for g, r in zip(got, ref):
            assert np.array_equal(g, r)


def test_smear_corr_multibeam():
    """ Smearing correction must treat each beam independently """
    rng = np.random.default_rng(3)
    T, F = 16, 4096
    x = rng.normal(0, 1, (T, 1, F)).astype('float32')
    x2 = np.concatenate([x, 2 * x], axis=1)

    dd1 = dedoppler(_make_array(x), max_dd=4.0, plan='optimal', apply_smearing_corr=True)
    dd2 = dedoppler(_make_array(x2), max_dd=4.0, plan='optimal', apply_smearing_corr=True)
    d1, d2 = cp.asnumpy(dd1.data), cp.asnumpy(dd2.data)
    assert np.allclose(d2[:, 0], d1[:, 0], atol=1e-5)
    assert np.allclose(d2[:, 1], 2 * d1[:, 0], atol=1e-4)


def test_smear_corr_launch_dims():
    """ Block size must stay within CUDA limits for > 2^20 channels """
    sc = SmearCorrMan()
    sc.init(4, 1, 2**21)
    assert sc._block[0] <= 1024
    assert sc._grid[0] * sc._block[0] >= 2**21


def test_blank_hits_only_in_hit_beam():
    """ blank_hits_gpu must blank a hit only in the beam it was found in """
    T, B, F = 16, 2, 4096
    d_arr = _make_array(np.ones((T, B, F), dtype='float32'))
    hits = pd.DataFrame({'gulp_channel_idx': [1000], 'extent_lower': [-1], 'extent_upper': [2],
                         'drift_rate': [0.0], 'boxcar_size': [1], 'beam_idx': [1]})
    d_arr = blank_hits_gpu(d_arr, hits, padding=2)
    d = cp.asnumpy(d_arr.data)
    assert np.all(d[:, 0] == 1)               # beam 0 untouched
    assert np.all(d[:, 1, 1000] == 0)         # hit blanked in beam 1
    assert np.all(d[:, 1, :990] == 1) and np.all(d[:, 1, 1010:] == 1)


def _merge_hits_reference(hitlist: pd.DataFrame) -> list:
    """ Slow greedy reference: keep max SNR, drop neighbours in same beam, repeat """
    p = hitlist.sort_values('snr', ascending=False, kind='stable')
    keep = []
    while len(p) > 0:
        p0 = p.iloc[0]
        tol = np.maximum(p['boxcar_size'], p0['boxcar_size']) + 1
        m = (((np.abs(p['driftrate_idx'] - p0['driftrate_idx']) <= tol) &
              (np.abs(p['channel_idx'] - p0['channel_idx']) <= tol)) |
             (p['channel_idx'] == p0['channel_idx'])) & (p['beam_idx'] == p0['beam_idx'])
        keep.append(p.index[0])
        p = p[~m]
    return keep


def test_merge_hits_matches_reference():
    """ Fast merge_hits must give the same result as the greedy reference """
    rng = np.random.default_rng(4)
    for n, nchan in [(2, 10), (60, 200), (400, 2000), (400, 2**20)]:
        df = pd.DataFrame({'snr': rng.uniform(10, 100, n),
                           'driftrate_idx': rng.integers(0, 30, n),
                           'channel_idx': rng.integers(0, nchan, n),
                           'boxcar_size': rng.choice([1, 2, 4], n),
                           'beam_idx': rng.integers(0, 2, n)})
        merged = merge_hits(df)
        assert list(merged.index) == _merge_hits_reference(df)


def test_merge_hits_respects_beam():
    """ Coincident hits in different beams must both survive merging """
    df = pd.DataFrame({'snr': [50.0, 30.0, 20.0], 'driftrate_idx': [5, 5, 5],
                       'channel_idx': [1000, 1000, 1001], 'boxcar_size': [1, 1, 1],
                       'beam_idx': [0, 1, 0]})
    merged = merge_hits(df)
    assert sorted(merged['beam_idx'].tolist()) == [0, 1]
    assert merged['snr'].tolist() == [50.0, 30.0]
