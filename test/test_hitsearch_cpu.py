"""CPU tests for hitsearch, hit merging, signal extents, drift helpers, CPU dedoppler, and block_sk."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import DataArray, from_metadata
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale, TimeScale
from hyperseti.processing.dedoppler import dedoppler_cpu, dedoppler_simple
from hyperseti.processing.hitsearch import get_signal_extents, hit_features, merge_hits
from hyperseti.processing.preprocess import blank_edges, block_sk, normalize
from hyperseti.utils.drift import calc_delta_dd, drift_offsets, drift_to_shift
from hyperseti.utils.filter import boxcar_smear_sumsq
from hyperseti.utils.stats import n_accumulations, sk_offset

FOFF_HZ = 2.79
TSAMP_S = 18.25


def _make_gamma_data(n_time=16, n_beam=1, n_chan=4096, seed=0):
    n_acc = round(2 * FOFF_HZ * TSAMP_S)
    data = np.random.default_rng(seed).gamma(n_acc, 1.0, (n_time, n_beam, n_chan)).astype('float32')
    return from_metadata(data, {
        'dims': ('time', 'beam_id', 'frequency'),
        'frequency_start': 1000 * u.MHz, 'frequency_step': FOFF_HZ * u.Hz,
        'time_start': Time(59000, format='mjd'), 'time_step': TSAMP_S * u.s,
    })


def _make_cpu_array(data: np.ndarray, df: float = 2.79, dt: float = 18.0) -> DataArray:
    md = {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": dt * u.s,
        "frequency_step": df * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    }
    da = from_metadata(np.asarray(data, dtype="float32"), md)
    da.attrs.update({"source": "TEST", "telescope_id": 6})
    return da


def _make_merge_hits(rows):
    df = pd.DataFrame(rows, columns=['snr', 'drift_rate', 'channel_idx', 'boxcar_size'])
    return df.assign(driftrate_idx=0, beam_idx=0)


MERGE_OPTIONS = dict(use_physical_drift=True, delta_dd=0.01, track_duration=270.0, f_step_hz=2.8)


def test_merge_keeps_weak_narrow_hit_crossing_strong_wide_hit():
    hits = _make_merge_hits([(1000.0, 0.0, 1000, 32), (15.0, 4.0, 900, 1)])
    assert len(merge_hits(hits, **MERGE_OPTIONS)) == 2


def test_merge_finds_wide_duplicate_drifting_the_other_way():
    hits = _make_merge_hits([(1000.0, 4.0, 1000, 1), (15.0, -4.0, 1771, 16)])
    assert list(merge_hits(hits, **MERGE_OPTIONS)['channel_idx']) == [1000]


def test_merge_hits_physical_drift_option():
    df = pd.DataFrame({
        "snr": [50.0, 40.0],
        "driftrate_idx": [10, 11],
        "drift_rate": [1.0, 3.0],
        "channel_idx": [500, 501],
        "boxcar_size": [1, 1],
        "beam_idx": [0, 0],
    })
    assert len(merge_hits(df, use_physical_drift=False)) == 1
    assert len(merge_hits(df, use_physical_drift=True, delta_dd=0.05)) == 2


def test_merge_hits_track_overlap():
    df = pd.DataFrame({
        "snr": [1064.0, 31.6, 18.8],
        "driftrate_idx": [48, 0, 53],
        "drift_rate": [-0.367, -3.99, -0.265],
        "channel_idx": [659989, 659579, 684149],
        "boxcar_size": [2, 256, 128],
        "beam_idx": [0, 0, 0],
    })
    assert len(merge_hits(df, use_physical_drift=True, delta_dd=0.02)) == 3
    merged = merge_hits(
        df,
        use_physical_drift=True,
        delta_dd=0.02,
        track_duration=292.057776 * 15 / 16,
        f_step_hz=-2.7939677238464355,
    )
    assert list(merged["channel_idx"]) == [659989, 684149]


def test_merge_hits_narrow_boxcar_fast_path():
    rng = np.random.default_rng(99)
    n = 200
    df = pd.DataFrame({
        'snr': rng.uniform(20, 200, n),
        'drift_rate': rng.uniform(-10, 10, n),
        'driftrate_idx': rng.integers(0, 100, n),
        'channel_idx': rng.integers(0, 5000, n),
        'boxcar_size': np.ones(n, dtype='int32'),
        'beam_idx': np.zeros(n, dtype='int32'),
    })
    res_fast = merge_hits(df, use_physical_drift=True, delta_dd=0.01,
                          track_duration=273.8, f_step_hz=-2.794, track_overlap_min_boxcar=16)
    res_notrack = merge_hits(df, use_physical_drift=True, delta_dd=0.01)
    pd.testing.assert_frame_equal(res_fast, res_notrack, check_exact=True)


def test_merge_hits_deduplicates_exact_same_channel_idx():
    df = pd.DataFrame({
        'snr': [190.9, 99.8, 50.0],
        'drift_rate': [-3.99, 3.99, 0.0],
        'driftrate_idx': [0, 148, 74],
        'channel_idx': [1000, 1000, 2000],
        'boxcar_size': [1, 1, 1],
        'beam_idx': [0, 0, 0],
    })
    out = merge_hits(df, use_physical_drift=True, delta_dd=0.01)
    assert len(out) == 2
    assert set(out['channel_idx'].tolist()) == {1000, 2000}
    assert float(out.loc[out['channel_idx'] == 1000, 'snr'].iloc[0]) == pytest.approx(190.9)


def test_block_sk_with_fewer_subbands_than_dilation_window():
    da = _make_gamma_data()
    da.data[:, :, :1024] *= np.random.default_rng(1).uniform(0.5, 1.5, 1024).astype('float32')
    flags = block_sk(normalize(da), n_chan_subband=1024, n_dilate=1)['bb_flag']
    assert flags.tolist() == [[True, True, False, False]]
    assert block_sk(da, n_chan_subband=1024, n_dilate=3)['bb_flag'].all()


def test_sk_offset_cache_follows_replaced_arrays():
    da = normalize(_make_gamma_data(n_chan=64))
    before = sk_offset(da).copy()
    assert sk_offset(da) is sk_offset(da)
    da.attrs['preprocess']['level'] = da.attrs['preprocess']['level'] * 2
    np.testing.assert_allclose(sk_offset(da), 2 * before, rtol=1e-6)


def test_blank_edges_zero_and_positive():
    data = np.ones((4, 1, 16), dtype="float32")
    da = _make_cpu_array(data.copy(), df=1.0, dt=1.0)
    blank_edges(da, 0)
    assert np.all(da.data == 1.0)

    blank_edges(da, 3)
    assert np.all(da.data[..., :3] == 0.0)
    assert np.all(da.data[..., -3:] == 0.0)
    assert np.all(da.data[..., 3:-3] == 1.0)


def test_blank_edges_follow_coarse_channels():
    nfpc, n_cc = 1024, 3
    da = _make_cpu_array(np.ones((4, 1, nfpc * n_cc), dtype='float32'), df=2.7939677238464355, dt=18.253611008)
    da.attrs['nfpc'] = nfpc
    g = da.sel({'frequency': slice(nfpc + 200, nfpc + 800)})
    g.data = g.data.copy()
    blank_edges(g, 16)
    assert (g.data == 1).all()
    g = da.sel({'frequency': slice(2 * nfpc - 100, 2 * nfpc + 100)})
    g.data = g.data.copy()
    blank_edges(g, 16)
    zero = np.flatnonzero(g.data[0, 0] == 0)
    assert list(zero) == list(range(100 - 16, 100 + 16))
    g = da.sel({'frequency': slice(nfpc + 200, nfpc + 800)})
    g.data = g.data.copy()
    blank_edges(g, 16, mode='gulp')
    assert (g.data[..., :16] == 0).all() and (g.data[..., -16:] == 0).all()


def test_dedoppler_simple_signed_drift_cpu():
    n_t, n_f = 32, 256
    for drift in (0.5, -0.5):
        data = np.zeros((n_t, 1, n_f), dtype="float32")
        shift = int(drift_to_shift(drift, n_t, 1.0, 1.0))
        offsets = drift_offsets(shift, np.arange(n_t), n_t)
        for t in range(n_t):
            data[t, 0, 128 + int(offsets[t])] = 10.0
        da = _make_cpu_array(data, df=1.0, dt=1.0)
        out = dedoppler_simple(da, drift * u.Hz / u.s)
        peak_sum = np.max(out.data.sum(axis=0))
        assert np.isclose(peak_sum, n_t * 10.0)


def test_n_accumulations_rounds_and_clamps():
    da_small = _make_cpu_array(np.zeros((4, 1, 16)), df=0.2, dt=1.0)
    assert n_accumulations(da_small) == 1

    da_voy = _make_cpu_array(np.zeros((4, 1, 16)), df=2.7939677238464355, dt=18.25361108)
    assert n_accumulations(da_voy) == 102


def test_get_signal_extents_cpu_series_index():
    data = np.zeros((3, 1, 32), dtype="float32")
    data[1, 0, 10:17] = 20.0
    da = DataArray(
        data,
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": ArrayBasedDimensionScale("drift_rate", np.array([-1.0, 0.0, 1.0]), "Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1000.0, 1e-6, 32, "MHz"),
        },
        {},
    )
    hits = pd.DataFrame(
        {"driftrate_idx": [1], "beam_idx": [0], "gulp_channel_idx": [13]},
        index=[42],
    )
    el, eu = get_signal_extents(da, hits, threshold=10.0)
    assert el[0] == -4 and eu[0] == 4


def test_drift_grid_uses_n_minus_one_intervals():
    da = _make_cpu_array(np.zeros((16, 1, 64), dtype='float32'), df=3.0, dt=10.0)
    path_len, delta_dd = calc_delta_dd(da)
    assert path_len == pytest.approx(150.0)
    assert delta_dd == pytest.approx(3.0 / 150.0)
    for s in (-37, -1, 1, 5, 37):
        assert drift_offsets(s, 15, 16) == s
        assert drift_to_shift(s * delta_dd, 16, 10.0, 3.0) == s


def test_boxcar_smear_sumsq():
    for b in (1, 2, 4, 7):
        for s in (1, 3, 4, 9):
            w = np.convolve(np.ones(b), np.ones(s))
            assert boxcar_smear_sumsq(b, s) == pytest.approx((w ** 2).sum())


def test_ddsk_cpu_includes_time_offset():
    rng = np.random.default_rng(42)
    n_t, n_f = 16, 1024
    t_drift = np.linspace(1.0, 3.0, n_t, dtype=np.float32)[:, None, None]
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32) * t_drift
    raw[:, 0, 512] += 200.0

    scales = {
        'time': TimeScale('time', 59000.0, 18.253611, n_t, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1500.0, -2.7939677e-6, n_f, units='MHz'),
    }
    da = DataArray(raw.copy(), ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')
    normalize(da, bandpass='moving_median', bandpass_window=65, noise='mad')
    assert np.max(np.abs(da.attrs['preprocess']['time_offset'])) > 0.5

    dd, dd_sk = dedoppler_cpu(da, max_dd=0.0, kernel='ddsk')
    hits = pd.DataFrame({
        'gulp_channel_idx': [512],
        'beam_idx': [0],
        'drift_rate': [0.0],
        'snr': [float(dd.data[0, 0, 512])],
        'boxcar_size': [1],
    })
    hit_features(hits, da)
    assert abs(float(dd_sk.data[0, 0, 512]) - float(hits['hit_sk'].iloc[0])) < 1e-3
