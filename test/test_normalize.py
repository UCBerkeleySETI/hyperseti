from hyperseti.processing.preprocess import normalize
from hyperseti.io import from_setigen
from hyperseti.core.data_array import from_metadata

import cupy as cp
from astropy import units as u
import pylab as plt
import numpy as np
import pytest
import os
import setigen as stg
from astropy.time import Time 


def create_data_array(data):
    metadata_in = {'frequency_start': 1000*u.MHz,
                'time_start': Time(60000, format='mjd'),
                'time_step': 1.0*u.s, 
                'frequency_step': 1.0*u.Hz,
                'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(cp.asarray(data), metadata_in)

def test_normalize_basic():
    """ Basic test of normalization """
    n_int, n_ifs, n_chan = 128, 1, 8192
    np.random.seed(1234)
    d = np.random.normal(size=n_chan*n_int*n_ifs, loc=10, scale=17).astype('float32')
    d = d.reshape([n_int, n_ifs, n_chan])**2
    d = create_data_array(d)

    d_norm = normalize(d, noise='std')
    print(d_norm.data.mean(), d_norm.data.std())
    assert np.isclose(d_norm.data.mean(), 0, atol=1e-6)
    assert np.isclose(d_norm.data.std(), 1.0, atol=1e-6)

def test_normalize_bandpass(plot=False):
    """ Test normalization works with polynomial bandpass included """
    n_int, n_ifs, n_chan = 128, 1, 8192
    np.random.seed(1234)
    d = np.random.normal(size=n_chan*n_int*n_ifs, loc=10, scale=17).astype('float32')
    d = d.reshape([n_int, n_ifs, n_chan])**2
    d = create_data_array(d)

    x = cp.arange(n_chan) - n_chan//2
    d.data[:, 0] += -1.2e-4*x**2 + 2500
    if plot:
        plt.plot(d.data.mean(axis=0).squeeze())

    d_norm = normalize(d, poly_fit=2, noise='std')
    print(d_norm.data.mean(), d_norm.data.std())
    if plot:
        plt.plot(d_norm.data.mean(axis=0).squeeze())
    assert np.isclose(d_norm.data.mean(), 0, atol=1e-6)
    assert np.isclose(d_norm.data.std(), 1.0, atol=1e-6)
    
def test_normalize_multi_if(plot=False):
    """ Test normalization on multiple IFs, each with bandpasses"""
    n_int, n_ifs, n_chan = 128, 4, 8192
    np.random.seed(1234)
    d = np.random.normal(size=n_chan*n_int*n_ifs, loc=10, scale=17).astype('float32')
    d = d.reshape([n_int, n_ifs, n_chan])**2
    d = create_data_array(d)

    x = cp.arange(n_chan) - n_chan//2
    d.data[:, 0] += -1.2e-4*x**2 + 2500
    d.data[:, 1] += -1.1e-4*x**2 + 2200
    d.data[:, 2] += -1.25e-4*x**2 + 2700
    d.data[:, 3] += -1.27e-4*x**2 + 2800
    
    if plot:
        plt.subplot(2,1,1)
        plt.plot(d.data[:, 0].mean(axis=0))
        plt.plot(d.data[:, 1].mean(axis=0))
        plt.plot(d.data[:, 2].mean(axis=0))
        plt.plot(d.data[:, 2].mean(axis=0))

    d_norm = normalize(d, poly_fit=2, noise='std')
    d.data, d_norm.data = cp.asnumpy(d.data), cp.asnumpy(d_norm.data)

    print(d_norm.data.mean(), d_norm.data.std())
    if plot:
        plt.subplot(2,1,2)
        plt.plot(d_norm.data[:, 0].mean(axis=0))
        plt.plot(d_norm.data[:, 1].mean(axis=0))
        plt.plot(d_norm.data[:, 2].mean(axis=0))
        plt.plot(d_norm.data[:, 3].mean(axis=0))
        
    assert np.isclose(d_norm.data.mean(), 0, atol=1e-6)
    assert np.isclose(d_norm.data.std(), 1.0, atol=1e-6)

def test_normalize_mask(plot=False):
    """ Test normalization works when data are masked """
    n_int, n_ifs, n_chan = 16, 1, 8192
    np.random.seed(1234)
    
    frame = stg.Frame(fchans=1024*u.pixel,
                      tchans=32*u.pixel,
                      df=2.7939677238464355*u.Hz,
                      dt=18.253611008*u.s,
                      fch1=6095.214842353016*u.MHz)
    noise = frame.add_noise(x_mean=10, noise_type='chi2')
    signal = frame.add_signal(stg.constant_path(f_start=frame.get_frequency(index=200),
                                                drift_rate=1*u.Hz/u.s),
                              stg.constant_t_profile(level=frame.get_intensity(snr=1000)),
                              stg.gaussian_f_profile(width=20*u.Hz),
                              stg.constant_bp_profile(level=1))
    d = from_setigen(frame)
    d.data = cp.asarray(d.data.astype('float32'))
    if plot:
        frame.plot()
    
    # Over 20% of data will be masked
    mask = d.data.mean(axis=0).squeeze() > 15
    d_norm = normalize(d, mask=mask, noise='std')
    #print(d_norm.mean(), d_norm.std())
    
    plt.figure()
    if plot:
        plt.plot(d_norm.mean(axis=0).squeeze())
    
    mask_cpu = cp.asnumpy(mask)
    d_norm.data = cp.asnumpy(d_norm.data)
    
    assert np.isclose(d_norm.data[..., ~mask_cpu].mean(), 0, atol=1e-6)
    assert np.isclose(d_norm.data[..., ~mask_cpu].std(), 1.0, atol=1e-6)
    print("Mask test passed!")


@pytest.mark.parametrize('xp', [np, cp])
@pytest.mark.parametrize('bandpass, poly_fit', [('moving_median', 0), ('moving_average', 0), ('poly', 2), (None, 0)])
@pytest.mark.parametrize('n_acc', [10, 102])
def test_normalize_mad_noise_has_zero_mean(xp, bandpass, poly_fit, n_acc):
    """Noise power is skewed, so a level at its median would leave a mean of 1 / (3 sqrt(n_acc)) that adds up in path sums."""
    x = np.random.default_rng(1).standard_gamma(n_acc, (16, 1, 1 << 17)).astype('float32') * 1e6
    d = create_data_array(x)
    d.data = xp.array(x)                    # a copy: normalize works in place
    out = normalize(d, bandpass=bandpass, poly_fit=poly_fit)
    y = cp.asnumpy(out.data)
    assert abs(y.mean()) < 0.006            # standard error 0.001; 0.105 and 0.033 without the correction
    assert y.std() == pytest.approx(1, abs=0.04)
    # Raw power is still recovered from the stored level, scale and time offset
    pp = out.attrs['preprocess']
    raw = (y[:, 0] + pp['time_offset'][0][:, None]) * cp.asnumpy(pp['scale'][0]) + cp.asnumpy(pp['level'][0])
    np.testing.assert_allclose(raw, x[:, 0], rtol=1e-4)


def test_normalize_mad_leaves_other_data_alone():
    """The skew of noise power is assumed only for data that can be noise power (spread below the level)."""
    x = np.random.default_rng(2).normal(0, 1, (16, 1, 1 << 16)).astype('float32')
    out = normalize(create_data_array(x), bandpass=None)
    assert abs(float(cp.median(out.data))) < 1e-5


def test_normalize_high_order_poly_and_2d_mask():
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    n_t, n_b, n_f = 16, 2, 65536
    rng = np.random.default_rng(2)
    u_x = np.linspace(-1.0, 1.0, n_f)
    bp0 = 1000.0 + 200.0 * u_x**2 - 150.0 * u_x**5
    bp1 = 800.0 - 100.0 * u_x**3 + 50.0 * u_x**4
    noise = rng.normal(0.0, 1.0, (n_t, n_b, n_f)).astype("float32")
    noise[:, 0] += bp0[None, :]
    noise[:, 1] += bp1[None, :]

    mask2d = cp.zeros((n_b, n_f), dtype=bool)
    mask2d[0, 1000:1010] = True
    da = from_metadata(cp.asarray(noise), {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 18.0 * u.s,
        "frequency_step": 2.79 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    })
    out = normalize(da, mask=mask2d, poly_fit=5, noise="std")
    assert np.isclose(float(out.data[:, 0, ~cp.asnumpy(mask2d[0])].mean()), 0.0, atol=1e-4)
    assert np.isclose(float(out.data[:, 0, ~cp.asnumpy(mask2d[0])].std()), 1.0, atol=1e-3)
    assert len(out.attrs["preprocess"]["flagged_fraction_per_beam"]) == 2


@pytest.mark.parametrize('w', [1, 3, 4, 15, 16, 127, 128, 625])
def test_median_filter_1d_gpu_matches_scipy(w):
    from scipy.ndimage import median_filter
    from hyperseti.kernels.median_filter import median_filter_1d_gpu

    rng = np.random.default_rng(123 + w)
    x = (1e7 + 1e6 * rng.standard_normal(4096)).astype(np.float32)
    x[500:520] = -3.5e6
    x[2000:2010] = 5e9
    ref = median_filter(x, size=w, mode='nearest')
    got = cp.asnumpy(median_filter_1d_gpu(cp.asarray(x), w))
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize('masked', [False, True])
def test_moving_median_bandpass_gpu_matches_cpu(masked):
    from hyperseti.processing.preprocess import moving_median_bandpass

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


def test_moving_average_bandpass_prefix_sum_gpu_matches_cpu():
    from hyperseti.processing.preprocess import moving_average_bandpass

    rng = np.random.default_rng(11)
    spec = (1e6 + 1e5 * rng.standard_normal(4096)).astype(np.float32)
    spec[2000:2005] += 1e8
    mask = np.zeros(4096, dtype=bool)
    mask[:32] = True
    mask[500:700] = True

    bp_cpu = moving_average_bandpass(spec, 125, mask=mask, n_iter=3, clip_sigma=5.0)
    bp_gpu = cp.asnumpy(moving_average_bandpass(cp.asarray(spec), 125, mask=cp.asarray(mask), n_iter=3, clip_sigma=5.0))
    np.testing.assert_allclose(bp_gpu, bp_cpu, rtol=1e-10, atol=1e-6)


_NF_DF, _NF_DT = 2.79, 18.0


def _nf_make_array(data, attrs=None, df=_NF_DF, dt=_NF_DT, on_gpu=True):
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    md = {'frequency_start': 1000.0 * u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': dt * u.s, 'frequency_step': df * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    arr = cp.asarray(data, dtype='float32') if on_gpu else np.asarray(data, dtype='float32')
    d = from_metadata(arr, md)
    d.attrs.update({'name': 'test', 'source': 'TEST'})
    if attrs:
        d.attrs.update(attrs)
    return d


def _nf_noise(T=16, B=1, F=8192, mean=100.0, seed=0):
    rng = np.random.default_rng(seed)
    n_acc = max(1, int(round(2.0 * _NF_DT * abs(_NF_DF))))
    return (mean * (1.0 + rng.normal(0.0, 1.0, (T, B, F)) / np.sqrt(n_acc))).astype('float32')


def _raw_from_normalized(d):
    pp = d.attrs['preprocess']
    norm = cp.asnumpy(d.data).astype('float64')
    t_off = np.asarray(pp['time_offset'], dtype='float64')
    return ((norm + t_off.T[:, :, None]) * cp.asnumpy(cp.asarray(pp['scale']))[None]
            + cp.asnumpy(cp.asarray(pp['level']))[None])


def test_get_nfpc_on_gulp():
    from hyperseti.observation.coarse_channel import get_nfpc

    d = _nf_make_array(np.zeros((16, 1, 4096)), attrs={'nfpc': 1024})
    g = d.sel({'frequency': slice(1024, 2048)})
    assert get_nfpc(g) == 1024


def test_remove_dc_spike():
    from hyperseti.processing.preprocess import remove_dc_spike

    x = _nf_noise(F=4096)
    nfpc = 1024
    dc = np.arange(nfpc // 2, 4096, nfpc)
    x[:, :, dc] *= 50
    d = _nf_make_array(x, attrs={'nfpc': nfpc})
    g = d.sel({'frequency': slice(1024, 3072)})
    g = remove_dc_spike(g, n_chan=1, n_avg=4)
    out = cp.asnumpy(g.data)
    for c in (512, 1536):
        assert np.all(out[:, 0, c] < 2 * 100)
        expected = (out[:, 0, c - 4:c].sum(-1) + out[:, 0, c + 1:c + 5].sum(-1)) / 8
        assert np.allclose(out[:, 0, c], expected)
    assert np.array_equal(out[:, 0, 100], x[:, 0, 1124])


def test_remove_dc_spike_adaptive_leakage():
    from hyperseti.processing.preprocess import remove_dc_spike

    x = _nf_noise(F=4096)
    nfpc = 1024
    dc = nfpc // 2
    offsets = np.arange(-5, 6)
    wings = 100.0 / (1.0 + offsets**2)
    x[:, :, nfpc + dc + offsets] += wings[None, None, :] * 100.0
    x[:, :, 2 * nfpc + dc] *= 50

    d = _nf_make_array(x, attrs={'nfpc': nfpc})
    g = d.sel({'frequency': slice(1024, 3072)})
    g = remove_dc_spike(g, n_chan='auto', padding=2, n_avg=4)
    out = cp.asnumpy(g.data)

    med = np.median(out[:, 0, 200:400])
    mad = np.median(np.abs(out[:, 0, 200:400] - med)) * 1.4826
    assert np.max(np.abs(out[:, 0, 512 - 7:512 + 8].mean(axis=0) - med)) < 5 * mad
    assert np.all(out[:, 0, 1536] < 2 * 100)
    assert np.array_equal(out[:, 0, 1536 - 3], x[:, 0, 1024 + 1536 - 3])
    assert np.array_equal(out[:, 0, 1536 + 3], x[:, 0, 1024 + 1536 + 3])


def test_remove_dc_spike_unknown_nfpc_skips():
    from hyperseti.processing.preprocess import remove_dc_spike

    x = _nf_noise(F=1000)
    d = remove_dc_spike(_nf_make_array(x))
    assert np.array_equal(cp.asnumpy(d.data), x)


def test_moving_average_normalisation_flat_noise():
    F = 65536
    gain = 1 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, F)) + np.linspace(0, 1, F)
    x = _nf_noise(F=F) * gain[None, None, :].astype('float32')
    x[:, 0, 30000] *= 5
    d = normalize(_nf_make_array(x), bandpass='moving_average', noise='mad')
    out = cp.asnumpy(d.data)[:, 0]
    noise_only = np.delete(out, [30000], axis=1)[:, :F // 4096 * 4096 - 4096]
    seg_std = noise_only.reshape(16, -1, 4096).std(axis=(0, 2))
    assert np.allclose(seg_std, 1.0, atol=0.05)
    assert out[:, 30000].mean() > 30
    pp = d.attrs['preprocess']
    assert np.allclose(_raw_from_normalized(d)[:, 0], x[:, 0], rtol=1e-5)
    assert pp['time_offset'].shape == (1, 16) and np.any(pp['time_offset'] != 0)


def test_moving_average_window_from_n_points():
    from hyperseti.processing.preprocess import moving_average_bandpass

    spec = cp.ones(10000)
    spec[5000] = 1000
    bp = moving_average_bandpass(spec, 625)
    assert np.allclose(cp.asnumpy(bp), 1.0, atol=1e-3)


def test_moving_median_normalisation_and_edge_behavior():
    import pandas as pd
    from hyperseti.processing.preprocess import moving_median_bandpass, normalize_cutout

    F = 65536
    gain = 1 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, F)) + np.linspace(0, 1, F)
    x = _nf_noise(F=F) * gain[None, None, :].astype('float32')
    x[:, 0, 30000] *= 5
    x[:, 0, 10] *= 50
    d = normalize(_nf_make_array(x), bandpass='moving_median')
    out = cp.asnumpy(d.data)[:, 0]
    pp = d.attrs['preprocess']
    assert pp['bandpass'] == 'moving_median'
    assert pp['noise'] == 'mad'
    assert 'bandpass_window' in pp and 'bp_centre' in pp and 'bp_spread' in pp
    noise_only = np.delete(out, [10, 30000], axis=1)[:, :F // 4096 * 4096 - 4096]
    seg_std = noise_only.reshape(16, -1, 4096).std(axis=(0, 2))
    assert np.allclose(seg_std, 1.0, atol=0.05)
    assert out[:, 30000].mean() > 30
    assert np.allclose(_raw_from_normalized(d)[:, 0], x[:, 0], rtol=1e-5)

    n = 4096
    ramp = 1e6 + 5e5 * np.linspace(0.0, 1.0, n, dtype='float64')
    noisy_ramp = ramp.copy()
    noisy_ramp[5] = 1e9
    noisy_ramp[2000] = 1e9
    bp_cpu = moving_median_bandpass(noisy_ramp, 625)
    bp_gpu = moving_median_bandpass(cp.asarray(noisy_ramp), 625)
    assert isinstance(bp_cpu, np.ndarray) and isinstance(bp_gpu, cp.ndarray)
    assert np.allclose(bp_cpu, cp.asnumpy(bp_gpu))
    assert np.max(np.abs(bp_cpu - ramp) / ramp) < 1e-3

    mask = np.zeros(n, dtype=bool)
    mask[:32] = True
    mask[-32:] = True
    mask[1500:1800] = True
    gap_ramp = ramp.copy()
    gap_ramp[mask] = 1e9
    bp_mask = moving_median_bandpass(gap_ramp, 625, mask=mask)
    assert np.max(np.abs(bp_mask - ramp) / ramp) < 1e-3

    assert np.all(moving_median_bandpass(ramp, 625, mask=np.ones(n, dtype=bool)) == 0.0)

    flat = np.ones(1024, dtype='float64')
    flat[500:600] = 100.0
    assert np.allclose(moving_median_bandpass(flat, 4096), 1.0)

    hit_row = pd.Series({
        'beam_idx': 0,
        'bandpass': 'moving_median',
        'bandpass_window': pp['bandpass_window'],
        'gulp_size': F,
        'b0_bp_centre': pp['bp_centre'][0],
        'b0_bp_spread': pp['bp_spread'][0],
    })
    raw_da = _nf_make_array(x)
    c0, c1 = 29500, 30500
    norm_cut, cut_pp, method = normalize_cutout(x[:, :, c0:c1], hit_row, c0, c1, c0, full_data_array=raw_da)
    assert method == 'gulp' and cut_pp is not None
    assert norm_cut[:, 0, 30000 - c0].mean() > 30
    assert np.allclose(norm_cut[:, 0, :400], out[:, c0:c0 + 400], atol=0.15)


def test_moving_median_bandpass_noisy_sloped_edges():
    rng = np.random.default_rng(7)
    T, F = 16, 8192
    base = (1e6 + 5e5 * np.linspace(0.0, 1.0, F)).astype('float32')
    n_acc = max(1, int(round(2.0 * _NF_DT * _NF_DF)))
    data = (base[None, None, :] * (1.0 + rng.normal(0.0, 1.0, (T, 1, F)) / np.sqrt(n_acc))).astype('float32')
    da = normalize(_nf_make_array(data), bandpass='moving_median', bandpass_window=625, noise='mad')
    spec_norm = cp.asnumpy(da.data.mean(axis=0)[0]) * np.sqrt(T)
    assert abs(float(spec_norm[:64].mean())) < 1.0
    assert abs(float(spec_norm[-64:].mean())) < 1.0
    assert np.max(np.abs(spec_norm[:64])) < 4.5
    assert np.max(np.abs(spec_norm[-64:])) < 4.5


def test_mad_robust_to_rfi():
    x = _nf_noise(F=8192)
    x[:, :, ::50] *= 20
    std_est = float(normalize(_nf_make_array(x), noise='std').attrs['preprocess']['std'][0])
    mad_est = float(normalize(_nf_make_array(x), noise='mad').attrs['preprocess']['std'][0])
    true = 100 / np.sqrt(100)
    assert abs(mad_est / true - 1) < 0.05
    assert std_est > 3 * true


def test_normalize_all_flagged_no_nan():
    d = normalize(_nf_make_array(_nf_noise()), mask=cp.ones(8192, dtype=bool))
    assert not bool(cp.isnan(d.data).any())


def test_block_sk_noise_and_broadband():
    from hyperseti.processing.preprocess import block_sk

    F = 16 * 8192
    x = _nf_noise(F=F)
    rng = np.random.default_rng(5)
    x[:, :, 5 * 8192:6 * 8192] *= (1 + 0.1 * rng.normal(0, 1, (16, 1, 8192))).astype('float32')
    d = normalize(_nf_make_array(x), bandpass='moving_average', noise='mad', bandpass_window=200000)
    blk = block_sk(d, n_chan_subband=8192, n_dilate=1)
    clean = np.delete(blk['blk_sk'][0], [4, 5, 6])
    assert np.allclose(clean, 1.0, atol=0.15)
    assert blk['bb_flag'][0, 5] and blk['bb_flag'][0, 4] and blk['bb_flag'][0, 6]
    assert not blk['bb_flag'][0, 0]


def test_bug01_apply_boxcar_and_drift_no_edge_noise_inflation():
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.core.dimension_scale import ArrayBasedDimensionScale
    from hyperseti.processing.dedoppler import apply_boxcar_drift
    from hyperseti.utils.filter import apply_boxcar

    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 1.0, (2000, 1, 256)).astype('float32')
    assert apply_boxcar(noise, boxcar_size=1, axis=2, mode='gaussian') is noise

    out_cpu = apply_boxcar(noise.copy(), boxcar_size=64, axis=2, mode='gaussian')
    out_gpu = cp.asnumpy(apply_boxcar(cp.asarray(noise), boxcar_size=64, axis=2, mode='gaussian'))
    for out in (out_cpu, out_gpu):
        for ch in (0, 1, 31, 128, -1):
            std = float(np.std(out[:, 0, ch]))
            assert 0.90 <= std <= 1.10, f"edge ch {ch} std={std:.4f}"

    md = {
        'frequency_start': 1000.0 * u.MHz,
        'time_start': Time('2025-01-01T00:00:00'),
        'time_step': 1.0 * u.s,
        'frequency_step': 1.0 * u.Hz,
        'dims': ('drift_rate', 'beam_id', 'frequency'),
    }
    dd = from_metadata(cp.asarray(rng.normal(0.0, 1.0, (3, 1, 256)).astype('float32')), md)
    dd.scales['drift_rate'] = ArrayBasedDimensionScale('drift_rate', np.array([0.0, 16.0, 32.0]), 'Hz/s')
    dd.attrs['integration_time'] = 16.0 * u.s
    dd.attrs['n_integration'] = 16
    apply_boxcar_drift(dd)
    arr = cp.asnumpy(dd.data)
    assert 0.7 < float(np.std(arr[2, 0, :64])) < 1.25


def test_bug02_moving_average_bandpass_sloped_pfb_edges():
    from hyperseti.processing.preprocess import moving_average_bandpass
    from hyperseti.utils.filter import apply_boxcar

    n = 4096
    x = np.linspace(0.0, 1.0, n, dtype='float64')
    ramp = 1e6 + 5e5 * x
    bp_cpu = moving_average_bandpass(ramp, window=625)
    rel_err = np.max(np.abs(bp_cpu - ramp) / ramp)
    assert rel_err < 1e-3, f"max rel_err={rel_err}"

    rng = np.random.default_rng(2)
    T = 16
    base = (1e6 + 5e5 * np.linspace(0.0, 1.0, 8192)).astype('float32')
    n_acc = max(1, int(round(2.0 * _NF_DT * _NF_DF)))
    data = (base[None, None, :] * (1.0 + rng.normal(0.0, 1.0, (T, 1, 8192)) / np.sqrt(n_acc))).astype('float32')
    da = _nf_make_array(data)
    da = normalize(da, bandpass='moving_average', bandpass_window=625, noise='mad')
    spec_norm = cp.asnumpy(da.data.mean(axis=0)[0]) * np.sqrt(T)
    bx = apply_boxcar(spec_norm[None, :], boxcar_size=512, axis=1, mode='gaussian')[0]
    assert np.max(np.abs(bx[:64])) < 4.5
    assert np.max(np.abs(bx[-64:])) < 4.5

    dead = _nf_noise(T=16, F=2048, mean=100.0, seed=3)
    dead[:, 0, :128] = np.linspace(-20.0, 20.0, 128, dtype='float32')[None, None, :]
    da_dead = normalize(_nf_make_array(dead), bandpass='moving_average', bandpass_window=64)
    out = cp.asnumpy(da_dead.data)
    assert np.allclose(out[:, 0, :32], 0.0, atol=1e-5)


def test_bug03_preprocess_mask_ordering_dc_and_coarse_edges():
    from hyperseti.pipeline import GulpPipeline
    from hyperseti.processing.preprocess import edge_channel_mask, remove_dc_spike

    nfpc = 1024
    raw = _nf_noise(T=8, F=2048, mean=100.0, seed=4)
    raw[:, :, 511] *= 200.0
    raw[:, :, 1024 + 511] *= 200.0
    da_rev = _nf_make_array(raw, attrs={'nfpc': nfpc}, df=+_NF_DF)
    remove_dc_spike(da_rev, n_chan=1, n_avg=4)
    out_rev = cp.asnumpy(da_rev.data)
    assert out_rev[:, 0, 511].mean() < 200.0
    assert out_rev[:, 0, 1024 + 511].mean() < 200.0

    big = _nf_noise(T=16, F=1024, mean=100.0, seed=5)
    slope = np.linspace(0.2, 1.0, 1024, dtype='float32')
    big *= slope[None, None, :]
    big[:, :, 512] = 60000.0
    da_full = _nf_make_array(big, attrs={'nfpc': 1024})
    gulp2 = da_full.sel({'frequency': slice(512, 768)}, space='gpu')
    m = cp.asnumpy(edge_channel_mask(gulp2, n_chan=16, coarse_only=True))
    assert not np.any(m)

    gulp0 = da_full.sel({'frequency': slice(0, 256)}, space='gpu')
    m0 = cp.asnumpy(edge_channel_mask(gulp0, n_chan=16, coarse_only=True))
    assert np.all(m0[:16]) and not np.any(m0[16:])

    cfg = {
        'preprocess': {
            'preflag': {'enabled': True, 'edges': {'n_chan': 16, 'mode': 'coarse'}},
            'dc_spike': {'enabled': True},
            'flagging': {'enabled': False},
            'normalize': {
                'enabled': True,
                'bandpass': {'enabled': True, 'method': 'moving_average', 'moving_average': {'window_size': 64}},
            },
            'block_sk': {'enabled': True, 'n_chan_subband': 128},
        },
        'dedoppler': {'max_dd': 1.0, 'plan': 'optimal', 'kernel': 'dedoppler'},
        'hitsearch': {'threshold': 20.0, 'iterative_blanking': {'enabled': False}},
    }
    pipe = GulpPipeline(gulp2, cfg)
    pipe.run()
    assert not pipe.blk['bb_flag'].any()


def test_bug06_block_sk_tail_subband_and_negative_level():
    import pandas as pd
    from hyperseti.processing.hitsearch import hit_features
    from hyperseti.processing.preprocess import block_sk

    F = 8192 + 1000
    x = _nf_noise(T=16, F=F, mean=100.0, seed=7)
    rng = np.random.default_rng(8)
    x[:, :, 8192:] *= (1.0 + 0.35 * rng.normal(0.0, 1.0, (1, 1, 1000))).astype('float32')
    da = normalize(_nf_make_array(x), bandpass='moving_average', bandpass_window=256, noise='mad')
    blk = block_sk(da, n_chan_subband=8192, n_dilate=0)
    assert blk['blk_sk'].shape == (1, 2)
    assert blk['bb_flag'][0, 1]

    hits = pd.DataFrame({'gulp_channel_idx': [100, 9000], 'beam_idx': [0, 0],
                         'drift_rate': [0.0, 0.0], 'snr': [20.0, 20.0]})
    out_hits = hit_features(hits, da, blk=blk)
    assert not bool(out_hits['in_bb_segment'].iloc[0])
    assert bool(out_hits['in_bb_segment'].iloc[1])

    clean = normalize(_nf_make_array(_nf_noise(T=16, F=8192, mean=100.0, seed=9)), bandpass='poly', poly_fit=1)
    clean.attrs['preprocess']['level'][0, :16] = -10.0
    blk_clean = block_sk(clean, n_chan_subband=4096, n_dilate=0)
    assert not blk_clean['bb_flag'].any()


def test_bug13_normalize_inf_handling():
    x = _nf_noise(T=16, F=1024, mean=100.0, seed=14)
    x[3, 0, 500] = np.inf
    x[7, 0, 501] = -np.inf
    for gpu in (False, True):
        da = normalize(_nf_make_array(x.copy(), on_gpu=gpu))
        arr = cp.asnumpy(da.data) if gpu else da.data
        assert np.all(np.isfinite(arr))
        clean = np.delete(arr, [500, 501], axis=2)
        assert 0.9 < float(np.std(clean)) < 1.1
        assert da.attrs['preprocess']['flagged_fraction'] > 0


if __name__== "__main__":
    test_normalize_basic()
    test_normalize_bandpass()
    test_normalize_multi_if()
    test_normalize_mask()




def _crowded_noise(n_acc, n_chan=1 << 17, crowded=0.7):
    """Noise power in which a share of the channels, in groups with quiet gaps, varies three times as much."""
    rng = np.random.default_rng(3)
    x = rng.standard_gamma(n_acc, (16, 1, n_chan)).astype('float32') / n_acc
    busy = np.arange(n_chan) % 1024 < crowded * 1024
    x[..., busy] += rng.normal(0, 3 / np.sqrt(n_acc), (16, 1, int(busy.sum()))).astype('float32')
    return x, busy


@pytest.mark.parametrize('xp', [np, cp])
def test_noise_cap_keeps_noise_scale_of_crowded_gulp(xp):
    """Interference in most of a gulp must not raise the noise scale, which would lower the S/N of everything else."""
    n_acc = 102
    x, busy = _crowded_noise(n_acc)
    std = {}
    for noise_cap in (None, 1.1):
        d = create_data_array(x.copy())
        d.data = xp.asarray(x.copy())
        d.time.val_step, d.frequency.val_step = n_acc / 2, 1.0      # n_accumulations() = 2 * tsamp * foff
        std[noise_cap] = float(normalize(d, bandpass='moving_median', noise='mad', noise_cap=noise_cap).data[..., ~busy].std())
    assert std[None] < 0.6                  # quiet channels, in units of the noise scale: should be 1
    assert 0.9 < std[1.1] < 1.1


@pytest.mark.parametrize('n_time', [4, 16])
@pytest.mark.parametrize('n_acc, factor', [(102, 1), (102, 2), (10, 1)])
def test_noise_cap_leaves_uniform_noise_alone(n_acc, factor, n_time):
    """Without crowding nothing changes, also if the noise is above the radiometer value (one polarization: factor 2)."""
    x = np.random.default_rng(4).standard_gamma(n_acc, (n_time, 1, 1 << 17)).astype('float32')
    out = []
    for noise_cap in (None, 1.1):
        d = create_data_array(x.copy())
        d.time.val_step, d.frequency.val_step = factor * n_acc / 2, 1.0
        out.append(cp.asnumpy(normalize(d, bandpass='moving_median', noise='mad', noise_cap=noise_cap).data))
    np.testing.assert_array_equal(*out)


@pytest.mark.parametrize('bad', [0, 0.0, 0.5, -1.0, float('nan'), float('inf'), True])
def test_noise_cap_rejects_invalid_values(bad):
    d = create_data_array(np.ones((4, 1, 64), dtype='float32'))
    with pytest.raises(ValueError, match='noise_cap'):
        normalize(d, bandpass='moving_median', noise='mad', noise_cap=bad)
