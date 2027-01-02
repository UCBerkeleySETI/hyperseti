import pytest
import cupy as cp
import numpy as np
import setigen as stg

from astropy import units as u
from hyperseti.io import from_setigen
from hyperseti.processing.dedoppler import dedoppler
from hyperseti.processing.preprocess import normalize
from hyperseti.core.data_array import DataArray
from hyperseti.kernels.smear_corr import apply_smear_corr, SmearCorrMan

from hyperseti.utils.log import get_logger
logger = get_logger('hyperseti.dedoppler', 'info')
from cupyx.scipy.ndimage import uniform_filter1d

def apply_boxcar_drift(data_array: DataArray):
    """ Apply boxcar filter to compensate for doppler smearing
    
    An optimal boxcar is applied per row of drift rate. This retrieves
    a sensitivity increase of sqrt(boxcar_size) for a smeared signal.
    (Still down a sqrt(boxcar_size) compared to no smearing case).
    
    Args:
        data_array (DataArray): Array to apply boxcar filters to
    
    Returns:
         data_array (DataArray): Array with boxcar filters applied.
    """
    logger.debug(f"apply_boxcar_drift: Applying moving average based on drift rate.")
    metadata = data_array.metadata
    
    # Note: dedoppler array no longer has time dimensions, so need to read
    # metadata stores in attributes (integration_time and n_integration)
    drates = cp.asarray(data_array.drift_rate.data)
    df = data_array.frequency.step.to('Hz').value
    dt = metadata['integration_time'].to('s').value / metadata['n_integration']

    # Compute smearing (array of n_channels smeared for given driftrate, plus one: the default width)
    smearing_nchan = cp.abs(dt * drates / df).astype('int32') + 1
    smearing_nchan_max = cp.asnumpy(cp.max(smearing_nchan))

    # Apply boxcar filter to compensate for smearing
    boxcars = map(int, list(cp.asnumpy(cp.unique(smearing_nchan))))
    for boxcar_size in boxcars:
        idxs = cp.where(smearing_nchan == boxcar_size)
        # 1. uniform_filter1d computes mean. We want sum, so *= boxcar_size
        # 2. we want noise to stay the same, so divide by sqrt(boxcar_size)
        # combined 1 and 2 give aa sqrt(2) factor
        logger.debug(f"boxcar_size: {boxcar_size}, dedopp idxs: {idxs}")
        if boxcar_size > 1:
            data_array.data[idxs] = uniform_filter1d(data_array.data[idxs], size=boxcar_size, axis=2)
            data_array.data[idxs] *= np.sqrt(boxcar_size)
    return data_array

def test_smear_corr():
    metadata = {'fch1': 1000*u.MHz, 'dt': 10*u.s, 'df': 2.5*u.Hz}
    n_t = 128
    n_f = 2**12

    frame = stg.Frame(fchans=n_f*u.pixel,
                    tchans=n_t*u.pixel,
                    df=metadata['df'],
                    dt=metadata['dt'],
                    fch1=metadata['fch1'])
    MEAN, STD = 10, 1
    test_tones = [
    {'f_start': frame.get_frequency(index=n_f//2), 'drift_rate': -0.10*u.Hz/u.s, 'snr': 100, 'width': 2.5*u.Hz},
    ]

    noise = frame.add_noise(x_mean=MEAN, x_std=STD, noise_type='gaussian')

    for tone in test_tones:
        signal = frame.add_signal(stg.constant_path(f_start=tone['f_start'],
                                                drift_rate=tone['drift_rate']),
                            stg.constant_t_profile(level=frame.get_intensity(snr=tone['snr'])),
                            stg.gaussian_f_profile(width=tone['width']),
                            stg.constant_bp_profile(level=1))

    d = from_setigen(frame)
    d.data = cp.asarray(d.data)

    dd = dedoppler(d, max_dd=2, plan='optimal')
    idata = cp.asnumpy(dd.data).squeeze()

    dd_box = apply_boxcar_drift(dd)
    refdata = cp.asnumpy(dd_box.data).squeeze()

    dd = dedoppler(d, max_dd=2, plan='optimal')
    idata = cp.asnumpy(dd.data).squeeze()

    dd_smear = apply_smear_corr(dd)
    odata = cp.asnumpy(dd_smear.data).squeeze()

    assert np.allclose(odata[:, 10:-10], refdata[:, 10:-10])

    # Test kernel manager
    mm = SmearCorrMan()
    dd = dedoppler(d, max_dd=2, plan='optimal')
    dd_smear = apply_smear_corr(dd, mm=mm)
    print(mm.info())


@pytest.mark.parametrize('rule', [None, 'nearest', 'next'])
def test_smearing_nchan_exact_integer_ratio(rule):
    """Exact integer drift-per-integration ratios must not truncate downward due to float rounding."""
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.kernels.smear_corr import smearing_nchan

    d = from_metadata(cp.zeros((16, 1, 64), dtype=cp.float32), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'),
        'time_step': 0.3 * u.s,
        'beam_id_start': 0, 'beam_id_step': 1,
        'frequency_start': 1000.0 * u.MHz,
        'frequency_step': 0.1 * u.Hz,
    })
    dd = dedoppler(d, max_dd=10.0, plan='optimal')
    if rule is not None:                                # None: the default, 'next'
        dd.attrs['smearing_width'] = rule
    got = smearing_nchan(dd)
    shifts = np.round(np.asarray(dd.drift_rate) / (0.1 / (15 * 0.3))).astype(int)
    n = np.abs(shifts)                                  # channels over 15 time steps
    expected = (2 * n + 15) // 30 if rule == 'nearest' else n // 15 + 1
    expected = np.maximum(expected, 1)
    np.testing.assert_array_equal(got, expected)


def test_smear_corr_manager_info_and_reuse_after_reduce_max():
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.kernels import SmearCorrMan

    n_acc = round(2 * 2.79 * 18.25)
    data = np.random.default_rng(0).gamma(n_acc, 1.0, (16, 1, 4096)).astype('float32')
    da = from_metadata(cp.asarray(data), {
        'dims': ('time', 'beam_id', 'frequency'),
        'frequency_start': 1000 * u.MHz, 'frequency_step': 2.79 * u.Hz,
        'time_start': Time(59000, format='mjd'), 'time_step': 18.25 * u.s,
    })
    plane = dedoppler(da, max_dd=1.0)
    man = SmearCorrMan()
    man.init(*plane.shape)
    man.free()
    man.reduce_max(plane)
    assert 'maxval' in man.info()
    assert man.nbytes > 0
    man.init(*plane.shape)
    assert man.execute(plane).shape == plane.shape


def test_smear_corr_uniform_scale_edges_and_large_smear():
    from cupyx.scipy.ndimage import uniform_filter1d
    from hyperseti.core.data_array import DataArray
    from hyperseti.core.dimension_scale import DimensionScale
    from hyperseti.kernels.smear_corr import SmearCorrMan, apply_smear_corr

    n_dopp, n_beam, n_chan = 4, 2, 1024
    rng = np.random.default_rng(11)
    raw = rng.normal(0.0, 1.0, (n_dopp, n_beam, n_chan)).astype("float32")

    dd_scale = DimensionScale("drift_rate", 0.0, 2.0, n_dopp, units="Hz/s")
    da = DataArray(
        cp.asarray(raw),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": dd_scale,
            "beam_id": DimensionScale("beam_id", 0, 1, n_beam),
            "frequency": DimensionScale("frequency", 1000.0, 1.0, n_chan, units="Hz"),
        },
        {"integration_time": 10.0 * u.s, "n_integration": 10},
    )
    sc = SmearCorrMan()
    out = apply_smear_corr(da, mm=sc)
    out_np = cp.asnumpy(out.data)
    for d_idx, width in enumerate([1, 3, 5, 7]):
        if width > 1:
            ref = cp.asnumpy(uniform_filter1d(cp.asarray(raw[d_idx, 0]), size=width) * np.sqrt(width))
            assert np.allclose(out_np[d_idx, 0, 10:-10], ref[10:-10], atol=1e-4)
        else:
            assert np.allclose(out_np[d_idx, 0], raw[d_idx, 0])
    out2 = apply_smear_corr(out, mm=sc)
    assert np.isfinite(cp.asnumpy(out2.data)).all()

    da_big = DataArray(
        cp.ones((1, 1, 1024), dtype=cp.float32),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": DimensionScale("drift_rate", 300.0, 1.0, 1, units="Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1000.0, 1.0, 1024, units="Hz"),
        },
        {"integration_time": 10.0 * u.s, "n_integration": 10},
    )
    out_big = apply_smear_corr(da_big)
    assert np.isclose(cp.asnumpy(out_big.data)[0, 0, 512], np.sqrt(301.0), rtol=1e-4)


@pytest.mark.parametrize('boxcar_size,smear', [(1, True), (4, True), (8, False)])
def test_fused_smear_max_and_extent_matches_unfused(boxcar_size, smear):
    import pandas as pd
    from hyperseti.core.data_array import DataArray
    from hyperseti.core.dimension_scale import DimensionScale, TimeScale
    from hyperseti.kernels import PeakFinderMan, SignalExtentMan, SmearCorrMan
    from hyperseti.processing.dedoppler import apply_matched_filter
    from hyperseti.processing.hitsearch import hitsearch
    from hyperseti.processing.preprocess import normalize

    rng = np.random.default_rng(77 + boxcar_size)
    raw = (100.0 + rng.normal(0.0, 5.0, (16, 1, 8192))).astype(np.float32)
    for t in range(16):
        raw[t, 0, 2000 + 3 * t : 2000 + 3 * t + 3] += 80.0
    scales = {
        'time': TimeScale('time', 59000.0, 18.253611, 16, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1500.0, -2.7939677e-6, 8192, units='MHz'),
    }
    da = DataArray(cp.asarray(raw), ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')
    normalize(da, bandpass='moving_median', bandpass_window=65, noise='mad')
    dd_raw = dedoppler(da, max_dd=5.0, kernel='dedoppler')

    sc_ref = SmearCorrMan()
    sc_ref.init(*dd_raw.shape)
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

if __name__ == "__main__":
    test_smear_corr()