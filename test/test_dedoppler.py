from hyperseti.processing.dedoppler import dedoppler, dedoppler_simple
from hyperseti.kernels.dedoppler import DedopplerMan
from hyperseti.utils.filter import apply_boxcar
from hyperseti.processing.preprocess import normalize
from hyperseti.processing.hitsearch import hitsearch, merge_hits
from hyperseti.io import from_fil
from hyperseti.utils.log import set_log_level
from hyperseti.core.data_array import from_metadata, split_metadata
import cupy as cp

from astropy import units as u
from astropy.time import Time
from datetime import datetime

import setigen as stg
import pylab as plt
import numpy as np
import os

from hyperseti.viz import imshow_dedopp, imshow_waterfall, overlay_hits
from hyperseti.test_data import voyager_h5, tmp_dir, tmp_file

import logbook
import hyperseti

synthetic_fil = tmp_file('synthetic.fil')
test_fig_dir  = tmp_dir('test_figs')


def test_dedoppler():
    """ Basic tests of the dedoppler functionality """

    # zero drift test, no normalization
    test_data = np.ones(shape=(32, 1, 1024), dtype='float32')
    test_data[:, :, 511] = 10
    
    metadata_in = {'frequency_start': 1000*u.MHz,
                'time_start': Time(datetime.now()),
                'time_step': 1.0*u.s, 
                'frequency_step': 1.0*u.Hz,
                'dims': ('time', 'beam_id', 'frequency')}

    dedopp_array = from_metadata(cp.asarray(test_data), metadata_in)
    dedopp_array = dedoppler(dedopp_array, boxcar_size=1, max_dd=1.0)
    print("type(dedopp):", type(dedopp_array))
    print("dedopp.data:", dedopp_array.data)
    print("np.max(dedopp.data):", np.max(dedopp_array.data), ", np.sum(test_data[:, :, 511]):", np.sum(test_data[:, :, 511]))

    # Test kernel manager
    mm = DedopplerMan()
    dedopp_array = from_metadata(cp.asarray(test_data), metadata_in)
    dedopp_array = dedoppler(dedopp_array, boxcar_size=1, max_dd=1.0, mm=mm)
    print(mm.info())    

    #TODO: Recalculate
    #assert np.max(dedopp.data) == np.sum(test_data[:, :, 511])
    

    for dr_test in (0.0, 0.1, 0.5, -0.25, -0.5):
        # single drifting tone
        frame = stg.Frame(
                  fchans=2**10*u.pixel, tchans=32*u.pixel,
                  df=metadata_in['frequency_step'], 
                  dt=metadata_in['time_step'], 
                  fch1=metadata_in['frequency_start'])
    
        tone = {'f_start': frame.get_frequency(index=500), 
                'drift_rate': dr_test * u.Hz / u.s, 
                'snr': 500, 
                'width': metadata_in['frequency_step']}
        frame.add_noise(x_mean=1, noise_type='chi2')

        frame.add_signal(stg.constant_path(f_start=tone['f_start'],
                                                    drift_rate=tone['drift_rate']),
                                  stg.constant_t_profile(level=frame.get_intensity(snr=tone['snr'])),
                                  stg.gaussian_f_profile(width=tone['width']),
                                  stg.constant_bp_profile(level=1))

        frame.save_fil(filename=synthetic_fil)
        darray = from_fil(synthetic_fil)
        darray.data = cp.asarray(darray.data[:])

        # test kernels
        for kernel in ('dedoppler', 'kurtosis', 'ddsk'):
            dedoppler(darray, boxcar_size=1, max_dd=1.0, plan='optimal', kernel=kernel)

        dedopp_array = dedoppler(darray, boxcar_size=1, max_dd=1.0, plan='optimal')

        dedopp, metadata = split_metadata(dedopp_array)

        # Manual dedoppler search -- just find max channel (only works if S/N is good)
        manual_dd_tot = 0
        for ii in range(darray.data.shape[0]):
            manual_dd_tot += np.max(cp.asnumpy(darray.data[ii]))
        plt.clf()
        imshow_dedopp(dedopp_array, show_colorbar=False)
        plt.colorbar()
        plt.savefig(os.path.join(test_fig_dir, f'test_dedoppler_{dr_test}.png'))

        maxpixel = np.argmax(dedopp_array.data)
        mdrift, mchan = (maxpixel // 1024, maxpixel % 1024)
        drates = cp.asnumpy(dedopp_array.drift_rate.data)
        optimal_drift = drates[int(mdrift)]
        maxpixel_val = np.max(cp.asnumpy(dedopp_array.data))
        
        frac_recovered = (maxpixel_val / manual_dd_tot)

        print(f"Inserted drift rate:  {tone['drift_rate']} \tSUM: {manual_dd_tot:2.2f}")
        print(f"Recovered drift rate: {optimal_drift} Hz / s \tSUM: {maxpixel_val:2.2f}\n")

        # Channel should detected at +/- 1 chan
        print(mdrift, mchan)
        #assert np.abs(mchan - 500) <= 1
        
        # Drift rate should be detected +/- 1 drift resolution
        drift_rate_step = 0.03125
        assert np.abs(optimal_drift - dr_test) <= 1.01*np.abs(drift_rate_step)

        # TODO: Fix stats for this
        # Recovered signal sum should be close to manual method
        #assert 1.001 >= frac_recovered >= 0.825

    # Finish off figure plotting
    plt.show()



def test_dedoppler_boxcar():
    """ Test that boxcar averaging works as expected """
    def generate_drifting_tone(n_chan, n_timesteps, n_drift_per_step, n_beams=1, sigval=10):
        """ Simple tone generator to generate smeared tones """
        bg = np.zeros((n_timesteps, n_beams, n_chan), dtype='float32')

        for ii in range(0, bg.shape[0]):
            for nd in range(n_drift_per_step):
                z = n_drift_per_step * ii + nd
                bg[ii, :, bg.shape[2]//2 + z] = sigval / n_drift_per_step
        return bg

    def maxhold_dedoppler(data):
        """ A simple and crappy dedoppler algorithm

        Finds the top value in each timestep and adds together.
        This method only works for single channel tones with high SNR
        """
        manual_dd_tot = 0
        for ii in range(bg.shape[0]):
            manual_dd_tot += np.max(bg[ii])
        return manual_dd_tot

    # Drift rate of 2 channels / integration
    # To simulate channel smearing
    metadata_in = {'frequency_start': 1000*u.MHz,
                'time_start': Time(datetime.now()),
                'time_step': 1.0*u.s, 
                'frequency_step': 1.0*u.Hz,
                'dims': ('time', 'beam_id', 'frequency')}

    bg = generate_drifting_tone(n_chan=256, n_timesteps=32, n_drift_per_step=2, sigval=10)
    print(f"Total power in frame: {np.sum(bg)}")

    # Compute dedoppler using basic maxhold method
    maxhold_res = maxhold_dedoppler(bg)
    print(f"MAXHOLD recovered power: {maxhold_res}")

    # With boxcar_size = 1 we should recover 160
    dedopp_array = dedoppler(from_metadata(cp.asarray(bg), metadata_in), boxcar_size=1,
                                 max_dd=2.0, plan='optimal')

    maxpixel = np.argmax(cp.asnumpy(dedopp_array.data))
    mdrift, mchan = (maxpixel // 1024, maxpixel % 1024)
    maxpixel_val = np.max(cp.asnumpy(dedopp_array.data))
    print(f"dedopp recovered power (boxcar 1): {maxpixel_val}")
    
    #TODO: FIX assertion
    #assert maxpixel_val == maxhold_res

    # With boxcar_size = 2 we should recover 320 (full amount)
    bg = generate_drifting_tone(n_chan=256, n_timesteps=32, n_drift_per_step=2, sigval=10)
    dedopp = dedoppler(from_metadata(cp.asarray(bg), metadata_in), boxcar_size=2, 
                                 max_dd=4.0, plan='optimal')

    maxpixel = np.argmax(cp.asnumpy(dedopp.data))
    mdrift, mchan = (maxpixel // 1024, maxpixel % 1024) # <----------- UNUSED
    maxpixel_val = np.max(cp.asnumpy(dedopp.data))
    print(f"dedopp recovered power (boxcar 2): {maxpixel_val}")
    
    #TODO: Fix assertion
    #assert maxpixel_val == np.sum(bg)

    # plot
    plt.figure(figsize=(10, 4))
    plt.subplot(1,2,1)
    imshow_waterfall(from_metadata(bg, metadata_in))
    plt.subplot(1,2,2)
    imshow_dedopp(dedopp, 'channel', 'driftrate')
    plt.savefig(os.path.join(test_fig_dir, 'test_dedoppler_boxcar.png'))
    plt.show()

def test_dedoppler_simple():
    import setigen as stg
    from astropy import units as u
    from hyperseti.io import from_setigen, load_data

    metadata = {'fch1': 1000*u.MHz, 'dt': 10*u.s, 'df': 2.5*u.Hz}

    n_t = 128
    n_f = 2**10

    frame = stg.Frame(fchans=n_f*u.pixel,
                    tchans=n_t*u.pixel,
                    df=metadata['df'],
                    dt=metadata['dt'],
                    fch1=metadata['fch1'])
    MEAN, STD = 10, 1
    test_tones = [
    {'f_start': frame.get_frequency(index=2**9), 'drift_rate': -0.10*u.Hz/u.s, 'snr': 100, 'width': 2.5*u.Hz},
    ]

    noise = frame.add_noise(x_mean=MEAN, x_std=STD, noise_type='gaussian')

    for tone in test_tones:
        signal = frame.add_signal(stg.constant_path(f_start=tone['f_start'],
                                                drift_rate=tone['drift_rate']),
                            stg.constant_t_profile(level=frame.get_intensity(snr=tone['snr'])),
                            stg.gaussian_f_profile(width=tone['width']),
                            stg.constant_bp_profile(level=1))

    d = from_setigen(frame)
    xd = dedoppler_simple(d, -0.1)
    xd_norm = (xd.data.squeeze() - MEAN) / STD
    xd_norm = xd_norm.mean(axis=0) * np.sqrt(n_t)

    assert np.max(xd_norm) > 50


def test_dedoppler_tiling_sk_zero_and_edge_nvalid():
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.kernels.dedoppler import DedopplerMan

    def _mk(data):
        return from_metadata(cp.asarray(data), {
            "frequency_start": 1000.0 * u.MHz,
            "time_start": Time("2025-01-01T00:00:00"),
            "time_step": 0.5 * u.s,
            "frequency_step": 1.0 * u.Hz,
            "dims": ("time", "beam_id", "frequency"),
        })

    T, B, F = 16, 1, 256
    da_z = _mk(np.zeros((T, B, F), dtype="float32"))
    mm = DedopplerMan()
    mm.init(T, B, F, 5, kernel="ddsk")
    dd, sk = mm.execute(da_z, cp.asarray([-2, -1, 0, 1, 2], dtype=cp.int32))
    assert np.all(cp.asnumpy(dd) == 0.0)
    assert np.all(np.isnan(cp.asnumpy(sk)))

    da_1 = _mk(np.ones((T, B, F), dtype="float32"))
    mm.init(T, B, F, 17, kernel="ddsk")
    shifts = np.arange(-8, 9, dtype="int32")
    _, sk1 = mm.execute(da_1, cp.asarray(shifts))
    sk1_np = cp.asnumpy(sk1)
    assert np.allclose(sk1_np[16, 0, -5:-1], 0.0, atol=1e-5)
    assert np.isnan(sk1_np[16, 0, -1])


def test_dedoppler_narrow_bounds_plan_and_attrs():
    import pytest
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.processing.dedoppler import apply_boxcar_drift

    da = from_metadata(cp.ones((16, 1, 256), dtype=cp.float32), {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 1.0 * u.s,
        "frequency_step": 1.0 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    })
    da.attrs["preprocess"] = {"level": cp.ones((1, 256), dtype=cp.float32)}

    with pytest.raises(ValueError, match="no drift trials"):
        dedoppler(da, max_dd=0.02, min_dd=0.01)

    with pytest.raises(ValueError, match="Unknown dedoppler plan"):
        dedoppler(da, max_dd=0.5, plan="full")

    dd = dedoppler(da, max_dd=0.5, plan="optimal")
    assert "preprocess" not in dd.attrs
    dd = apply_boxcar_drift(dd)
    assert dd.data.shape[2] == 256


def test_matched_filter_keeps_unit_noise_and_commutes():
    import pytest
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.utils.filter import apply_boxcar

    def _arr(data):
        return from_metadata(cp.asarray(data), {
            'frequency_start': 1500 * u.MHz, 'time_start': Time(60000.0, format='mjd'),
            'time_step': 1.0 * u.s, 'frequency_step': 1.0 * u.Hz, 'dims': ('time', 'beam_id', 'frequency'),
        })

    rng = np.random.default_rng(3)
    T, F = 32, 8192
    noise = rng.normal(0, 1, (T, 1, F)).astype('float32')
    da = _arr(noise)
    for B in (1, 4, 16):
        out = dedoppler(da, max_dd=8.0, plan='optimal', boxcar_size=B, apply_smearing_corr=True)
        d = cp.asnumpy(out.data)[:, 0, 64:-64]
        assert np.std(d) == pytest.approx(1.0, abs=0.05), B
        assert out.attrs['boxcar_size'] == B

    B = 8
    after = dedoppler(da, max_dd=4.0, plan='optimal', boxcar_size=B)
    da_in = _arr(apply_boxcar(cp.asarray(noise), B, axis=2, mode='gaussian'))
    before = dedoppler(da_in, max_dd=4.0, plan='optimal')
    a, b = cp.asnumpy(after.data)[:, 0, 256:-256], cp.asnumpy(before.data)[:, 0, 256:-256]
    assert np.allclose(a, b, atol=1e-3)


def test_ddsk_gpu_includes_time_offset():
    import pandas as pd
    from hyperseti.core.data_array import DataArray
    from hyperseti.core.dimension_scale import DimensionScale, TimeScale
    from hyperseti.processing.hitsearch import hit_features
    from hyperseti.processing.preprocess import normalize
    from hyperseti.utils.gpu import to_numpy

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
    da = DataArray(cp.asarray(raw), ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')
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


def test_dedoppler_no_negative_zero_drift_rate():
    from hyperseti.core.data_array import DataArray
    from hyperseti.core.dimension_scale import DimensionScale, TimeScale

    rng = np.random.default_rng(5)
    raw = (100.0 + rng.normal(0.0, 5.0, (16, 1, 2048))).astype(np.float32)
    scales = {
        'time': TimeScale('time', 59000.0, 18.253611, 16, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1500.0, -2.7939677e-6, 2048, units='MHz'),
    }
    da = DataArray(cp.asarray(raw), ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')
    dd = dedoppler(da, max_dd=2.0, kernel='dedoppler')
    dr = np.asarray(dd.drift_rate)
    zeros = dr[dr == 0.0]
    assert len(zeros) == 1
    assert not bool(np.signbit(zeros[0]))


def _dd_make_da(data, df=2.79, dt=18.0, on_gpu=True):
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    arr = cp.asarray(data, dtype='float32') if on_gpu else np.asarray(data, dtype='float32')
    da = from_metadata(arr, {
        'frequency_start': 1000.0 * u.MHz,
        'time_start': Time('2025-01-01T00:00:00'),
        'time_step': dt * u.s,
        'frequency_step': df * u.Hz,
        'dims': ('time', 'beam_id', 'frequency'),
    })
    da.attrs.update({'name': 'test', 'source': 'SYNTH'})
    return da


def test_bug04_dedoppler_edge_n_valid_and_cpu_stamp_parity():
    from hyperseti.processing.dedoppler import dedoppler_cpu as _dedoppler_stamp_cpu
    from hyperseti.processing.preprocess import normalize

    T, F = 16, 256
    data = np.zeros((T, 1, F), dtype='float32')
    shift = -8
    for t in range(T):
        c = 4 - (abs(shift) * t + T // 2) // T
        if 0 <= c < F:
            data[t, 0, c] = 5.0
    da = _dd_make_da(data, df=1.0, dt=1.0)
    dd, sk = dedoppler(da, max_dd=1.0, plan='optimal', kernel='ddsk')
    dd_np = cp.asnumpy(dd.data)
    dr_idx = int(np.argmin(np.abs(np.asarray(dd.drift_rate) - (-0.5))))
    n_val = sum(1 for t in range(T) if 4 - (8 * t + 8) // 16 >= 0)
    assert n_val >= 8
    assert np.isclose(dd_np[dr_idx, 0, 4], 5.0 * np.sqrt(n_val), rtol=1e-4)
    assert dd_np[0, 0, 0] == 0.0

    rng = np.random.default_rng(6)
    n_acc = max(1, int(round(2.0 * 18.0 * 2.79)))
    noise = (100.0 * (1.0 + rng.normal(0.0, 1.0, (16, 1, 256)) / np.sqrt(n_acc))).astype('float32')
    noise[0:9, 0, 4] += 5.0
    da_norm_gpu = normalize(_dd_make_da(noise.copy()))
    dd_g, sk_g = dedoppler(da_norm_gpu, max_dd=1.0, plan='optimal', kernel='ddsk')
    da_norm_cpu = _dd_make_da(cp.asnumpy(da_norm_gpu.data), on_gpu=False)
    da_norm_cpu.attrs['preprocess'] = {
        k: cp.asnumpy(v) if isinstance(v, cp.ndarray) else v
        for k, v in da_norm_gpu.attrs['preprocess'].items()
    }
    dd_c, sk_c = _dedoppler_stamp_cpu(da_norm_cpu, max_dd=1.0, kernel='ddsk')
    assert np.allclose(dd_c.data, cp.asnumpy(dd_g.data), atol=1e-4)
    finite = np.isfinite(cp.asnumpy(sk_g.data))
    assert np.allclose(sk_c.data[finite], cp.asnumpy(sk_g.data)[finite], rtol=1e-4, atol=1e-4)


def test_bug08_dedoppler_simple_no_wraparound():
    T, F = 16, 128
    arr = np.zeros((T, 1, F), dtype='float32')
    arr[:, 0, 1] = 10.0
    for gpu in (False, True):
        da = _dd_make_da(arr.copy(), df=1.0, dt=1.0, on_gpu=gpu)
        out = dedoppler_simple(da, -0.5 * u.Hz / u.s)
        res = cp.asnumpy(out.data) if gpu else out.data
        assert np.all(res[:, 0, F - 16:] == 0.0)


def test_bug09_ddsk_baseline_offset():
    from hyperseti.pipeline import GulpPipeline

    F = 2048
    rng = np.random.default_rng(11)
    n_acc = max(1, int(round(2.0 * 18.0 * 2.79)))
    x = (100.0 * (1.0 + rng.normal(0.0, 1.0, (16, 1, F)) / np.sqrt(n_acc))).astype('float32')
    x[:, 0, 1000] += 250.0
    da = _dd_make_da(x)
    cfg = {
        'preprocess': {
            'flagging': {'enabled': False},
            'normalize': {
                'enabled': True,
                'bandpass': {'enabled': True, 'method': 'moving_average', 'moving_average': {'window_size': 128}},
            },
        },
        'dedoppler': {'kernel': 'ddsk', 'max_dd': 0.5, 'apply_smearing_corr': False, 'plan': 'optimal',
                      'boxcar_search': {'enabled': True, 'n_trials': 3}},
        'hitsearch': {
            'threshold': 15.0,
            'iterative_blanking': {'enabled': False},
        },
    }
    pipe = GulpPipeline(da, cfg)
    hits = pipe.run()
    assert len(hits) >= 1
    assert hits.iloc[0]['ddsk'] < 0.3
    assert hits.iloc[0]['hit_sk'] < 0.3
    sk_bg = cp.asnumpy(pipe.dedopp_sk.data)
    mid_idx = sk_bg.shape[0] // 2
    bg_vals = sk_bg[mid_idx, 0, 200:800]
    assert 0.7 < float(np.nanmedian(bg_vals)) < 1.3

if __name__ == "__main__":
    test_dedoppler()
    test_dedoppler_boxcar()
    test_dedoppler_simple()
    