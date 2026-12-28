"""Tests for GPU 1D median filter, prefix-sum moving average, ddsk time_offset fix,
merge_hits fast path, and auto gulp_size overlap adjustment."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from scipy.ndimage import median_filter

from hyperseti.core.data_array import DataArray
from hyperseti.processing.dedoppler import dedoppler_cpu
from hyperseti.core.dimension_scale import DimensionScale, TimeScale
from hyperseti.utils.gpu import HAS_CUPY, cp, to_numpy
from hyperseti.processing.hitsearch import merge_hits
from hyperseti.processing.preprocess import moving_average_bandpass, moving_median_bandpass, normalize
from hyperseti.processing.hitsearch import hit_features


def _make_da(arr: np.ndarray, on_gpu: bool = False) -> DataArray:
    n_t, n_b, n_f = arr.shape
    data = cp.asarray(arr) if on_gpu else arr.copy()
    scales = {
        'time': TimeScale('time', 59000.0, 18.253611, n_t, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, n_b, units=''),
        'frequency': DimensionScale('frequency', 1500.0, -2.7939677e-6, n_f, units='MHz'),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
@pytest.mark.parametrize('w', [1, 3, 4, 15, 16, 127, 128, 625])
def test_median_filter_1d_gpu_matches_scipy(w):
    from hyperseti.kernels.median_filter import median_filter_1d_gpu

    rng = np.random.default_rng(123 + w)
    x = (1e7 + 1e6 * rng.standard_normal(4096)).astype(np.float32)
    x[500:520] = -3.5e6
    x[2000:2010] = 5e9
    ref = median_filter(x, size=w, mode='nearest')
    got = cp.asnumpy(median_filter_1d_gpu(cp.asarray(x), w))
    np.testing.assert_array_equal(got, ref)


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
@pytest.mark.parametrize('masked', [False, True])
def test_moving_median_bandpass_gpu_matches_cpu(masked):
    rng = np.random.default_rng(7)
    spec = (1e7 + 5e5 * rng.standard_normal(4096)).astype(np.float32)
    spec[:100] *= np.linspace(0.5, 1.0, 100, dtype=np.float32)
    mask = None
    if masked:
        mask = np.zeros(4096, dtype=bool)
        mask[:32] = True
        mask[1000:1050] = True
        mask[-32:] = True

    bp_cpu = moving_median_bandpass(spec, 125, mask=mask)
    bp_gpu = cp.asnumpy(
        moving_median_bandpass(cp.asarray(spec), 125, mask=cp.asarray(mask) if mask is not None else None)
    )
    np.testing.assert_allclose(bp_gpu, bp_cpu, rtol=1e-12, atol=1e-6)


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_moving_average_bandpass_prefix_sum_gpu_matches_cpu():
    rng = np.random.default_rng(11)
    spec = (1e6 + 1e5 * rng.standard_normal(4096)).astype(np.float32)
    spec[2000:2005] += 1e8
    mask = np.zeros(4096, dtype=bool)
    mask[:32] = True
    mask[500:700] = True

    bp_cpu = moving_average_bandpass(spec, 125, mask=mask, n_iter=3, clip_sigma=5.0)
    bp_gpu = cp.asnumpy(moving_average_bandpass(cp.asarray(spec), 125, mask=cp.asarray(mask), n_iter=3, clip_sigma=5.0))
    np.testing.assert_allclose(bp_gpu, bp_cpu, rtol=1e-10, atol=1e-6)


def test_ddsk_cpu_includes_time_offset():
    rng = np.random.default_rng(42)
    n_t, n_f = 16, 1024
    # Strong per-timestep baseline drift to produce large time_offset
    t_drift = np.linspace(1.0, 3.0, n_t, dtype=np.float32)[:, None, None]
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32) * t_drift
    raw[:, 0, 512] += 200.0

    da = _make_da(raw, on_gpu=False)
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


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_ddsk_gpu_includes_time_offset():
    from hyperseti.processing.dedoppler import dedoppler

    rng = np.random.default_rng(42)
    n_t, n_f = 16, 1024
    t_drift = np.linspace(1.0, 3.0, n_t, dtype=np.float32)[:, None, None]
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32) * t_drift
    raw[:, 0, 512] += 200.0

    da = _make_da(raw, on_gpu=True)
    normalize(da, bandpass='moving_median', bandpass_window=65, noise='mad')
    assert np.max(np.abs(da.attrs['preprocess']['time_offset'])) > 0.5

    dd, dd_sk = dedoppler(da, max_dd=0.0, kernel='ddsk')
    hits = pd.DataFrame({
        'gulp_channel_idx': [512],
        'beam_idx': [0],
        'drift_rate': [0.0],
        'snr': [float(to_numpy(dd.data[0, 0, 512]))],
        'boxcar_size': [1],
    })
    hit_features(hits, da)
    ddsk_val = float(to_numpy(dd_sk.data[0, 0, 512]))
    assert abs(ddsk_val - float(hits['hit_sk'].iloc[0])) < 1e-3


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


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
@pytest.mark.parametrize('boxcar_size,smear', [(1, True), (4, True), (8, False)])
def test_fused_smear_max_and_extent_matches_unfused(boxcar_size, smear):
    from hyperseti.processing.dedoppler import dedoppler
    from hyperseti.processing.hitsearch import hitsearch
    from hyperseti.kernels import PeakFinderMan, SignalExtentMan, SmearCorrMan

    rng = np.random.default_rng(77 + boxcar_size)
    raw = (100.0 + rng.normal(0.0, 5.0, (16, 1, 8192))).astype(np.float32)
    # Inject a bright drifting signal
    for t in range(16):
        raw[t, 0, 2000 + 3 * t : 2000 + 3 * t + 3] += 80.0
    da = _make_da(raw, on_gpu=True)
    normalize(da, bandpass='moving_median', bandpass_window=65, noise='mad')
    dd_raw = dedoppler(da, max_dd=5.0, kernel='dedoppler')

    sc_ref = SmearCorrMan()
    sc_ref.init(*dd_raw.shape)
    from hyperseti.processing.dedoppler import apply_matched_filter
    dd_filt = apply_matched_filter(dd_raw, boxcar_size=boxcar_size, smear=smear, mm_sc=sc_ref)
    hits_ref = hitsearch(dd_filt, threshold=10.0, min_fdistance=64)

    sc_fused = SmearCorrMan()
    maxval, maxidx, n_smear_gpu = sc_fused.reduce_max(dd_raw, boxcar_size=boxcar_size, smear=smear)
    assert 'odata' not in sc_fused.workspace
    hits_fused = hitsearch(
        dd_raw, threshold=10.0, min_fdistance=64,
        mm=PeakFinderMan(), mm_extent=SignalExtentMan(),
        precomputed_max=(maxval, maxidx),
        filter_spec=(n_smear_gpu, boxcar_size),
    )
    assert hits_ref is not None and hits_fused is not None
    pd.testing.assert_frame_equal(hits_fused, hits_ref, check_exact=False, rtol=1e-6, atol=1e-6)


def test_adjust_auto_gulp_size_across_channelizations():
    from hyperseti.pipeline.gulps import _adjust_auto_gulp_size
    from hyperseti.pipeline import plan_gulps

    # BL HSR-Rev2A (2^20), HSR-Rev1A (1033216), HSR-Rev1B (999424) -> 4 gulps/CC instead of 5
    for nfpc in (1048576, 1033216, 999424):
        base = min(nfpc // 4, 2**18)
        adj = _adjust_auto_gulp_size(base, nfpc, 4 * nfpc, 1152)
        assert adj > base and adj <= int(base * 1.15)
        assert len(plan_gulps(nfpc, adj, 1152, nfpc=nfpc)) == 4

    # Large nfpc (2^21) -> 8 gulps/CC instead of 9
    adj_21 = _adjust_auto_gulp_size(2**18, 2**21, 2**22, 1152)
    assert len(plan_gulps(2**21, adj_21, 1152, nfpc=2**21)) == 8

    # Small nfpc with large overlap (>15% growth needed) stays untouched
    assert _adjust_auto_gulp_size(256, 1024, 4096, 64) == 256
    # Unknown nfpc stays untouched
    assert _adjust_auto_gulp_size(2**18, None, 2**20, 1152) == 2**18


def test_format_hit_summary():
    from hyperseti.cli.findET import format_hit_summary

    empty = pd.DataFrame(columns=['f_start', 'drift_rate', 'snr'])
    assert format_hit_summary(empty, out='hits.csv') == 'No hits found -> hits.csv'

    df = pd.DataFrame({
        'f_start': [1500.123456 + i * 0.1 for i in range(15)],
        'drift_rate': [-0.3674 + i * 0.01 for i in range(15)],
        'snr': [1000.0 - i * 10.0 for i in range(15)],
        'signal_extent': [27.9] * 15,
        'hit_sk': [2.29] * 14 + [float('nan')],
        'coarse_channel': [0] * 15,
        'beam_idx': [0] * 15,
        'boxcar_size': [1] * 15,
    })
    txt = format_hit_summary(df, max_rows=10, out='out.csv')
    lines = txt.splitlines()
    assert lines[0] == 'Hits summary -> out.csv'
    assert any('Total hits : 15' in line for line in lines)
    assert any('S/N        : max 1000.0' in line for line in lines)
    assert 'Top 10 hits by S/N:' in lines
    assert max(len(line) for line in lines) < 90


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


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_dedoppler_no_negative_zero_drift_rate():
    from hyperseti.processing.dedoppler import dedoppler

    rng = np.random.default_rng(5)
    raw = (100.0 + rng.normal(0.0, 5.0, (16, 1, 2048))).astype(np.float32)
    da = _make_da(raw, on_gpu=True)
    dd = dedoppler(da, max_dd=2.0, kernel='dedoppler')
    dr = np.asarray(dd.drift_rate)
    zeros = dr[dr == 0.0]
    assert len(zeros) == 1
    assert not bool(np.signbit(zeros[0]))


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_smear_mean_rank_avoids_max_dd_bias_on_wide_signal():
    from hyperseti.pipeline import GulpPipeline

    rng = np.random.default_rng(17)
    n_t, n_f = 16, 8192
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32)
    # 40-channel-wide stationary RFI signal (true drift = 0 Hz/s)
    raw[:, 0, 4000:4040] += 80.0
    da = _make_da(raw, on_gpu=True)
    cfg = {
        'dedoppler': {'max_dd': 4.0, 'min_dd': None, 'apply_smearing_corr': True, 'kernel': 'dedoppler'},
        'hitsearch': {'threshold': 10.0, 'boxcar_search': {'enabled': False},
                      'iterative_blanking': {'enabled': False}},
    }
    hits = GulpPipeline(da, cfg).run()
    assert len(hits) >= 1
    top = hits.sort_values('snr', ascending=False).iloc[0]
    assert abs(float(top['drift_rate'])) < 0.2


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_max_flag_frac_skips_dedoppler_and_hitsearch(monkeypatch):
    from hyperseti.pipeline import GulpPipeline

    rng = np.random.default_rng(21)
    n_t, n_f = 16, 2048
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32)
    # Corrupt 70% of channels with impulsive spikes so SK flags > 60% of the gulp
    raw[0, 0, :1500] += 1e5
    da = _make_da(raw, on_gpu=True)
    cfg = {
        'preprocess': {'flagging': {'enabled': True, 'method': 'sk', 'max_flag_frac': 0.6}},
        'dedoppler': {'max_dd': 2.0, 'kernel': 'dedoppler'},
        'hitsearch': {'threshold': 10.0, 'iterative_blanking': {'enabled': False}},
    }
    gp = GulpPipeline(da, cfg)

    def _boom(*args, **kwargs):
        raise AssertionError("dedoppler/hitsearch should be skipped when flagged fraction > max_flag_frac")

    monkeypatch.setattr(gp, 'dedoppler', _boom)
    monkeypatch.setattr(gp, 'hitsearch', _boom)
    hits = gp.run()
    assert len(hits) == 0
    assert gp.data_array.attrs['preprocess']['flagged_fraction'] > 0.6
