"""IQRM and SumThreshold flagging methods (preprocess.flagging.method: iqrm | sumthreshold).

IQRM is checked against a direct port of the reference implementation (iqrm 0.2.0, MIT
licence, V. Morello); SumThreshold's NumPy pass against a brute-force loop, and its CUDA
kernel against the NumPy pass. The CPU tests run without CuPy.
"""
from collections import defaultdict

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.config import DEFAULT_CONFIG, config_warnings, load_config_schema, merge_config
from hyperseti.core.data_array import from_metadata
from hyperseti.processing.preprocess import FLAGGING_METHODS, NEEDS_TIME_STEPS
from hyperseti.processing.preprocess.flagging.iqrm import channel_statistic, genlags, iqrm, iqrm_mask
from hyperseti.processing.preprocess.flagging.sumthreshold import (sumthreshold, sumthreshold_mask,
                                                                   sumthreshold_pass_numpy)
from hyperseti.utils.gpu import HAS_CUPY

needs_gpu = pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
DF, DT = 2.79, 18.0      # Hz, s (N_acc = 2 * 18 * 2.79 = 100)


def _array(data):
    md = {'frequency_start': 1000.0 * u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': DT * u.s, 'frequency_step': DF * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(np.asarray(data, dtype='float32'), md)


def _noise(T=16, B=1, F=4096, seed=0):
    rng = np.random.default_rng(seed)
    return (100.0 * (1 + rng.normal(0, 1, (T, B, F)) / 10.0)).astype('float32')


# --- IQRM -------------------------------------------------------------------------------
def _reference_iqrm(x, radius=5, threshold=3.0, ignorechans=None):
    """Port of iqrm 0.2.0 iqrm_mask (dict-of-sets voting), used as the oracle."""
    x = np.array(x, dtype=float)
    ignorechans = [] if ignorechans is None else ignorechans
    x[ignorechans] = np.nan
    n = len(x)

    def lagged_diff(v, k):
        s = np.roll(v, k)
        if k >= 0:
            s[:k] = v[0]
        else:
            s[k:] = v[-1]
        return v - s

    def outlier_mask(v, thr):
        q1, med, q3 = np.nanpercentile(v, [25, 50, 75])
        return (v - med) > thr * (q3 - q1) / 1.349

    cast, received = defaultdict(set), defaultdict(set)
    for lag in genlags(radius):
        ii = np.where(outlier_mask(lagged_diff(x, lag), threshold))[0]
        for i, j in zip(ii, np.clip(ii - lag, 0, n - 1)):
            cast[int(j)].add(int(i))
            received[int(i)].add(int(j))
    mask = np.zeros(n, dtype=bool)
    for i, casters in received.items():
        if any(len(cast[j]) < len(casters) for j in casters):
            mask[i] = True
    mask[ignorechans] = True
    return mask


def test_genlags_matches_reference():
    assert list(genlags(5)) == [1, -1, 2, -2, 3, -3, 4, -4]
    assert list(genlags(2)) == [1, -1, 2, -2]
    assert [k for k in genlags(30) if k > 0] == [1, 2, 3, 4, 6, 9, 13, 19, 28]


def test_iqrm_mask_matches_reference():
    """Same mask as the reference on random data with outliers, ignored channels and any radius."""
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = int(rng.integers(10, 2000))
        x = rng.normal(size=n)
        x[rng.integers(0, n, size=n // 20)] += rng.uniform(3, 30, size=n // 20)
        ign = np.where(rng.random(n) < 0.02)[0] if trial % 2 else None
        radius = int(rng.integers(1, max(2, n // 5)))
        np.testing.assert_array_equal(iqrm_mask(x, radius, 3.0, ign), _reference_iqrm(x, radius, 3.0, ign))


def test_iqrm_mask_readme_example_and_errors():
    """Two adjacent bad channels in ten (the reference README's case) are flagged, nothing else."""
    x = np.ones(10)
    x[5] = x[6] = 10.0
    assert np.flatnonzero(iqrm_mask(x, radius=2)).tolist() == [5, 6]
    with pytest.raises(ValueError, match='radius'):
        iqrm_mask(x, radius=0)
    with pytest.raises(ValueError, match='threshold'):
        iqrm_mask(x, threshold=0)


@needs_gpu
def test_iqrm_mask_gpu_matches_cpu():
    import cupy as cp
    rng = np.random.default_rng(2)
    x = rng.normal(size=100_000)
    x[rng.integers(0, x.size, 500)] += 20
    ign = rng.random(x.size) < 0.001
    np.testing.assert_array_equal(cp.asnumpy(iqrm_mask(cp.asarray(x), 5000, 3.0, cp.asarray(ign))),
                                  iqrm_mask(x, 5000, 3.0, ign))


@pytest.mark.parametrize('statistic', ['sk', 'cv'])
def test_iqrm_flags_variable_channels(statistic):
    """Channels with intermittent RFI are flagged; few noise channels are (IQRM flags ~0.7% of
    Gaussian noise per run at threshold 3, and 'sk' runs twice)."""
    x = _noise()
    bad = [500, 1500, 1501, 3000]
    x[::3, 0, bad] *= 4.0                                  # on in every third integration
    mask = iqrm(_array(x), statistic=statistic, radius='auto', threshold=3.0)
    assert mask.shape == (x.shape[-1],)
    assert mask[bad].all()
    assert mask.mean() < 0.025
    assert channel_statistic(_array(x), statistic).shape == (1, x.shape[-1])


def test_iqrm_needs_two_time_steps():
    with pytest.raises(ValueError, match='2 timesteps'):
        iqrm(_array(_noise(T=1)))


# --- SumThreshold --------------------------------------------------------------------------
def _brute_pass(z, mask_in, m, chi):
    out = mask_in.copy()
    for r in range(z.shape[0]):
        for s in range(z.shape[1] - m + 1):
            keep = ~mask_in[r, s:s + m]
            if keep.any() and abs(z[r, s:s + m][keep].sum()) > chi * keep.sum():
                out[r, s:s + m] = True
    return out


def test_sumthreshold_pass_matches_brute_force():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(5, 300))
    z[2, 100:110] += 2.5
    mask = rng.random(z.shape) < 0.05
    for m, chi in ((1, 3.0), (2, 2.4), (4, 1.6), (8, 1.1), (16, 0.8)):
        np.testing.assert_array_equal(sumthreshold_pass_numpy(z, mask, m, chi), _brute_pass(z, mask, m, chi))
    assert sumthreshold_pass_numpy(z, mask, 1000, 0.1).tolist() == mask.tolist()   # window > row


def _st_data():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(16, 20000)).astype('float32')
    z[:, 1000:1003] += 4.0                  # steady narrowband tone
    z[7, 5000:15000] += 1.5                 # broadband burst in one integration
    z[:, 18000] += rng.normal(0, 8, 16)     # flickering channel
    return z


def test_sumthreshold_mask_directions():
    z = _st_data()
    freq = sumthreshold_mask(z, axes='frequency')
    time = sumthreshold_mask(z, axes='time')
    both = sumthreshold_mask(z, axes='both')
    assert freq[7, 5000:15000].mean() > 0.9 and time[7, 5000:15000].mean() < 0.01
    assert time[:, 1000:1003].all()
    assert both[7, 5000:15000].mean() > 0.9 and both[:, 1000:1003].all()   # passes alternate per window
    with pytest.raises(ValueError, match='axes'):
        sumthreshold_mask(z, axes='diagonal')


@needs_gpu
@pytest.mark.parametrize('axes', ['frequency', 'time', 'both'])
def test_sumthreshold_kernel_matches_numpy(axes):
    import cupy as cp
    z = _st_data()
    np.testing.assert_array_equal(cp.asnumpy(sumthreshold_mask(cp.asarray(z), axes=axes)),
                                  sumthreshold_mask(z, axes=axes))


def test_sumthreshold_channel_mask():
    """A steady tone is masked; a one-integration broadband burst does not mask channels."""
    x = _noise(F=8192)
    x[:, 0, 4000:4002] *= 1.6                  # steady tone, 6 sigma per sample
    x[5, 0, 1000:7000] *= 1.3                  # burst in one integration
    mask = sumthreshold(_array(x))
    assert mask.shape == (8192,)
    assert mask[4000:4002].all()
    assert mask[1000:3900].mean() < 0.01
    assert mask.mean() < 0.01


# --- Registry and config ------------------------------------------------------------------
def test_registry_matches_schema():
    spec = load_config_schema()['sections']['preprocess']['fields']['flagging']
    assert set(spec['methods']) == set(FLAGGING_METHODS)
    assert set(spec['fields']['method']['allowed']) == set(FLAGGING_METHODS)
    assert set(DEFAULT_CONFIG['preprocess']['flagging']) >= set(FLAGGING_METHODS)
    assert NEEDS_TIME_STEPS <= set(FLAGGING_METHODS)


def test_flagging_config_validation_and_warnings():
    merge_config({'preprocess': {'flagging': {'method': ['sk', 'iqrm', 'sumthreshold']}}})
    for bad in ({'iqrm': {'statistic': 'std'}}, {'sumthreshold': {'axes': 'diagonal'}},
                {'sumthreshold': {'window_sizes': [1, 0]}}, {'iqrm': {'radius': 0}}):
        with pytest.raises(ValueError):
            merge_config({'preprocess': {'flagging': bad}})
    w = config_warnings(merge_config({'preprocess': {'flagging': {'method': ['sk', 'iqrm']}}}))
    assert any('redundant' in m for m in w)
    w = config_warnings(merge_config({'preprocess': {'flagging': {'method': ['sk', 'iqrm'],
                                                                  'iqrm': {'statistic': 'cv'}}}}))
    assert not any('redundant' in m for m in w)
    w = config_warnings(merge_config({'preprocess': {'flagging': {'method': 'sumthreshold',
                                                                  'sumthreshold': {'axes': 'both'}}}}))
    assert any('drifting' in m for m in w)


def test_single_spectrum_drops_time_methods():
    """With one time step, sk and iqrm are dropped and sumthreshold kept."""
    from hyperseti.pipeline import resolve_runtime_config
    cfg = merge_config({'preprocess': {'flagging': {'method': ['sk', 'iqrm', 'sumthreshold']}}})
    out = resolve_runtime_config(cfg, _array(_noise(T=1)), gulp_size=4096, n_overlap=0)
    assert out['preprocess']['flagging']['method'] == ['sumthreshold']
    cfg = merge_config({'preprocess': {'flagging': {'method': 'iqrm'}}})
    out = resolve_runtime_config(cfg, _array(_noise(T=1)), gulp_size=4096, n_overlap=0)
    assert out['preprocess']['flagging']['enabled'] is False


@needs_gpu
@pytest.mark.parametrize('method', ['iqrm', 'sumthreshold', ['sk', 'iqrm', 'sumthreshold']])
def test_pipeline_finds_signals_with_each_method(method):
    """Every injected signal of a setigen frame is still found with the new methods."""
    import hyperseti
    import setigen as stg
    frame = stg.Frame(fchans=2**16, tchans=16, df=2.7939677238464355 * u.Hz, dt=18.253611008 * u.s,
                      fch1=6095.214842353016 * u.MHz, seed=1234)
    frame.add_noise(x_mean=10, noise_type='chi2')
    n_chan = frame.fchans
    for f_idx, drift, snr in ((n_chan // 6, 0.5, 40), (n_chan // 2, -1.3, 25), (5 * n_chan // 6, 0.05, 80)):
        frame.add_signal(stg.constant_path(f_start=frame.get_frequency(f_idx), drift_rate=drift * u.Hz / u.s),
                         stg.constant_t_profile(level=frame.get_intensity(snr=snr)),
                         stg.gaussian_f_profile(width=8 * u.Hz), stg.constant_bp_profile(level=1))
    cfg = {'dedoppler': {'max_dd': 2.0}, 'hitsearch': {'threshold': 15},
           'preprocess': {'flagging': {'method': method}}}
    with hyperseti.find_et(frame, cfg) as hb:
        hits = hb.hit_table
    for f_idx in (n_chan // 6, n_chan // 2, 5 * n_chan // 6):
        assert (np.abs(hits['channel_idx'] - f_idx) < 50).any(), f"signal at channel {f_idx} lost"
