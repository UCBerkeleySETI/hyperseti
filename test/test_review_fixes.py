"""Regression tests for problems found while documenting the code (CPU unless marked)."""

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from hyperseti.processing.hitsearch import blank_hit
from hyperseti.core.data_array import DataArray, from_metadata
from hyperseti.utils.drift import drift_offsets, drift_to_shift
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale, TimeScale
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.hit_browser import HitBrowser
from hyperseti.io import resolve_config
from hyperseti.io.hit_db import HitDatabase, generate_metadata
from hyperseti.processing.preprocess import normalize

from .test_stage2_cpu import _make_hits_df, _make_synthetic_h5


def _darr(n_time=16, n_chan=256, f_start=1.42e9, f_step=-1.0, f_units='Hz', tsamp=10.0):
    """Small (time, beam, frequency) DataArray of ones."""
    data = np.ones((n_time, 1, n_chan), dtype='float32')
    scales = {
        'time': TimeScale('time', 60000.0, tsamp, n_time, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 0, 1, units=''),
        'frequency': DimensionScale('frequency', f_start, f_step, n_chan, units=f_units),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {}, 'counts')


def test_metadata_has_no_user_details_by_default():
    md = generate_metadata()
    assert not {'username', 'host', 'workdir'} & set(md)
    md_user = generate_metadata(include_user=True)
    assert {'username', 'host', 'workdir'} <= set(md_user)


def test_add_obs_privacy_options(tmp_path):
    hits = _make_hits_df()
    with HitDatabase(tmp_path / 'db.hitdb', mode='w') as db:
        db.add_obs('a', hits, input_filename=tmp_path / 'obs.h5')
        db.add_obs('b', hits, input_filename=tmp_path / 'obs.h5', store_path=False)
        db.add_obs('c', hits, input_filename=tmp_path / 'obs.h5', include_user=True)
        a, b, c = (db.get_obs_metadata(k) for k in 'abc')
    assert a['input_filepath'] == str(tmp_path) and 'username' not in a
    assert 'input_filepath' not in b and b['input_filename'] == 'obs.h5'
    assert 'username' in c and 'host' in c


def test_browse_obs_falls_back_to_stored_path(tmp_path):
    h5_path = tmp_path / 'obs.h5'
    _make_synthetic_h5(h5_path)
    empty = tmp_path / 'empty'
    empty.mkdir()
    with HitDatabase(tmp_path / 'db.hitdb', mode='w') as db:
        db.add_obs('obs', _make_hits_df(), input_filename=h5_path)
        # File is not in data_dir, but is still where it was when stored
        with db.browse_obs('obs', data_dir=empty) as hb:
            assert len(hb) == 3


def test_nearby_hits_with_hz_frequency_axis():
    darr = _darr(f_start=1.42e9, f_step=-1.0, f_units='Hz')
    f0_mhz = 1420.0
    hits = pd.DataFrame({
        'f_start': [f0_mhz - 10e-6, f0_mhz - 20e-6, f0_mhz - 1.0],
        'drift_rate': [0.0, 0.0, 0.0],
        'channel_idx': [10, 20, 0],
        'snr': [30.0, 20.0, 10.0],
    })
    hb = HitBrowser(darr, hits, _owns_data=False)
    nearby = hb._nearby_hits(darr, hits.iloc[0])
    # The second hit lies inside the window; the first is the primary; the third is 1 MHz away
    assert list(nearby.index) == [1]


def test_metadata_round_trip_array_based_scale():
    drifts = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    n_chan = 32
    scales = {
        'drift_rate': ArrayBasedDimensionScale('drift_rate', drifts, 'Hz/s'),
        'beam_id': DimensionScale('beam_id', 0, 0, 1, units=''),
        'frequency': DimensionScale('frequency', 1420.0, -1e-6, n_chan, units='MHz'),
    }
    darr = DataArray(np.zeros((len(drifts), 1, n_chan), dtype='float32'),
                     ('drift_rate', 'beam_id', 'frequency'), scales, {'n_integration': 16}, 'counts')
    rebuilt = from_metadata(darr.data, darr.metadata)
    assert isinstance(rebuilt.drift_rate, ArrayBasedDimensionScale)
    np.testing.assert_allclose(np.asarray(rebuilt.drift_rate), drifts)
    assert rebuilt.drift_rate.units == u.Hz / u.s
    assert 'drift_rate' not in rebuilt.attrs
    assert rebuilt.attrs['n_integration'] == 16


def test_resolve_config_none_overrides():
    cfg = resolve_config('gbt', screening=None, min_dd=None, threshold=None)
    assert not cfg['screening']['enabled']
    assert cfg['screening']['rules'] is None
    assert cfg['dedoppler']['min_dd'] == 'auto'          # None resets it to 'auto'
    # None keeps the configured value for overrides with no 'off' meaning
    assert cfg['hitsearch']['threshold'] == resolve_config('gbt')['hitsearch']['threshold']
    with pytest.raises(ValueError, match='Unknown config override'):
        resolve_config(None, not_an_option=1)


def test_normalize_rejects_unknown_noise():
    darr = _darr()
    darr.data += np.random.default_rng(1).normal(size=darr.data.shape).astype('float32')
    for bandpass in (None, 'poly', 'moving_average', 'moving_median'):
        with pytest.raises(ValueError, match='noise estimator'):
            normalize(darr, bandpass=bandpass, noise='rms')


def test_cpu_blank_hit_matches_kernel_path():
    n_time, tsamp, f_step = 16, 10.0, -1.0
    darr = _darr(n_time=n_time, tsamp=tsamp, f_step=f_step)
    # 0.4 channels per step: truncating per step (the old CPU path) lags the kernel's path
    drate = 0.4 * f_step / tsamp
    i0 = 100
    f0 = (1.42e9 + i0 * f_step) * u.Hz
    blank_hit(darr, f0, drate * u.Hz / u.s, padding=0)
    shift = int(drift_to_shift(drate, n_time, tsamp, f_step))
    expected = i0 + drift_offsets(shift, np.arange(n_time), n_time)
    for t in range(n_time):
        assert np.flatnonzero(darr.data[t, 0] == 0).tolist() == [expected[t]]


@pytest.mark.skipif(not HAS_CUPY, reason='find_et needs CuPy')
def test_find_et_overrides(tmp_path):
    from hyperseti import find_et
    h5_path = tmp_path / 'obs.h5'
    _make_synthetic_h5(h5_path)
    with pytest.raises(ValueError, match='Unknown config override'):
        find_et(str(h5_path), 'standard', not_an_option=1, verbose=False)
    hb = find_et(str(h5_path), 'gbt', screening=None, min_dd=None, verbose=False)
    assert not hb.config['screening']['enabled']
    assert hb.config['screening']['rules'] is None
    assert hb.config['dedoppler']['min_dd'] == -10.0
    # Any option can be set by dotted key
    hb = find_et(str(h5_path), 'standard', verbose=False,
                 set_values={'preprocess.flagging.sk.n_sigma_upper': 8.0, 'dedoppler.plan': 'optimal'})
    assert hb.config['preprocess']['flagging']['sk']['n_sigma_upper'] == 8.0
    assert hb.config['dedoppler']['plan'] == 'optimal'
