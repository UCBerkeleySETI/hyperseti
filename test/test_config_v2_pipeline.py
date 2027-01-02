"""Config schema v2 in the pipeline: the restructure changes no results (golden test), and the
options it adds (preflag, flagging padding and method lists, observation.nfpc, stamps,
rest_frame, hit_database.overwrite_obs) work. GPU only."""
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from hyperseti.processing.preprocess import FLAGGING_METHODS
from hyperseti.utils.masks import pad_flags
from hyperseti.utils.gpu import HAS_CUPY

pytestmark = pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')


def _frame(n_chan=2**16, seed=1234):
    """A setigen frame (no nfpc in its header) with three drifting signals."""
    import setigen as stg
    from astropy import units as u
    frame = stg.Frame(fchans=n_chan, tchans=16, df=2.7939677238464355 * u.Hz, dt=18.253611008 * u.s,
                      fch1=6095.214842353016 * u.MHz, seed=seed, mjd=60000.0)
    frame.add_noise(x_mean=10, noise_type='chi2')
    for f_idx, drift, snr in ((n_chan // 6, 0.5, 40), (n_chan // 2, -1.3, 25), (5 * n_chan // 6, 0.05, 80)):
        frame.add_signal(stg.constant_path(f_start=frame.get_frequency(f_idx), drift_rate=drift * u.Hz / u.s),
                         stg.constant_t_profile(level=frame.get_intensity(snr=snr)),
                         stg.gaussian_f_profile(width=8 * u.Hz), stg.constant_bp_profile(level=1))
    return frame


def _hits(data, cfg, **kw):
    from hyperseti import find_et
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with find_et(data, cfg, verbose=False, **kw) as hb:
            return hb.hit_table.copy(), hb.config


# ---------------------------------------------------------------- golden test

# (schema v1 / hyperseti 1.x config, the same search written in the v2 layout)
GOLDEN_PAIRS = {
    'wideband': (
        {'pipeline': {'n_boxcar': 10}},
        {'dedoppler': {'boxcar_search': {'enabled': True, 'n_trials': 10}}},
    ),
    'poly_std': (
        {'preprocess': {'bandpass': {'method': 'poly', 'poly_order': 5}, 'noise_model': 'std'}},
        {'preprocess': {'normalize': {'method': 'std', 'bandpass': {'method': 'poly', 'poly': {'order': 5}}}}},
    ),
    'null_bandpass_poly': (
        {'preprocess': {'bandpass': {'method': None, 'poly_order': 3}}},
        {'preprocess': {'normalize': {'bandpass': {'method': 'poly', 'poly': {'order': 3}}}}},
    ),
    'sk_and_edges': (
        {'preprocess': {'sk_flag': {'n_sigma': 5, 'pad_mask': False, 'flag_lower': False},
                        'blank_edges': {'n_chan': 16, 'coarse_only': False}}},
        {'preprocess': {'flagging': {'padding': 0, 'sk': {'n_sigma_upper': 5, 'n_sigma_lower': 5,
                                                          'flag_lower': False}},
                        'preflag': {'edges': {'n_chan': 16, 'mode': 'gulp'}}}},
    ),
    'moving_average_blanking': (
        {'preprocess': {'bandpass': {'method': 'moving_average', 'n_points': 5000, 'n_iter': 2}},
         'pipeline': {'n_blank': 2, 'n_boxcar': 4, 'merge_boxcar_trials': False}},
        {'preprocess': {'normalize': {'bandpass': {'method': 'moving_average',
                                                   'moving_average': {'n_points': 5000, 'n_iter': 2}}}},
         'dedoppler': {'boxcar_search': {'enabled': True, 'n_trials': 4}},
         'hitsearch': {'iterative_blanking': {'max_iter': 2}, 'merge_duplicates': False}},
    ),
    'boxcar_search_in_hitsearch': (         # where early schema v2 had it
        {'hitsearch': {'boxcar_search': {'enabled': True, 'n_trials': 4}}},
        {'dedoppler': {'boxcar_search': {'enabled': True, 'n_trials': 4}}},
    ),
}


@pytest.mark.parametrize('name', GOLDEN_PAIRS)
def test_golden_v1_and_v2_configs_give_identical_hits(name):
    v1, v2 = GOLDEN_PAIRS[name]
    frame = _frame()
    h1, c1 = _hits(frame, v1, max_dd=2.0, gulp_size=2**14)
    h2, c2 = _hits(_frame(), v2, max_dd=2.0, gulp_size=2**14)
    assert len(h1) > 0
    pd.testing.assert_frame_equal(h1, h2, check_exact=True)
    assert c1 == c2


@pytest.mark.parametrize('name', ['wideband', 'sk_and_edges'])
def test_golden_voyager(name):
    from hyperseti.test_data import voyager_h5
    v1, v2 = GOLDEN_PAIRS[name]
    h1, _ = _hits(voyager_h5, v1, max_dd=4.0)
    h2, _ = _hits(voyager_h5, v2, max_dd=4.0)
    # Voyager carrier: the exact smearing correction of jetsum can place it one channel lower than ddsk
    assert (abs(h1['channel_idx'] - 659989) <= 1).any()
    pd.testing.assert_frame_equal(h1, h2, check_exact=True)


# ---------------------------------------------------------------- new options

def test_pad_flags_matches_sk_flag_padding():
    import astropy.units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.processing.preprocess.flagging.kurtosis import sk_flag
    rng = np.random.default_rng(3)
    data = rng.chisquare(4, size=(16, 1, 512)).astype('float32')
    data[:, :, 100] = 0.01
    data[3, :, 100] = 1000.0                                                # one impulsive channel
    md = {'frequency_start': 1000.0 * u.MHz, 'frequency_step': -2.79 * u.Hz,
          'time_start': Time(60000.0, format='mjd'), 'time_step': 18.0 * u.s,
          'dims': ('time', 'beam_id', 'frequency')}
    da = from_metadata(data, md)
    raw = FLAGGING_METHODS['sk'](da)
    assert np.array_equal(pad_flags(raw, 1), sk_flag(da, pad_mask=True))
    assert raw[..., 100].all()
    wide = pad_flags(raw, 3)
    assert wide[..., 97:104].all() and not np.array_equal(wide, pad_flags(raw, 1))
    assert pad_flags(raw, 0) is raw


def test_flagging_padding_and_method_list():
    frame = _frame()
    base, _ = _hits(frame, {}, max_dd=2.0, gulp_size=2**14)
    as_list, _ = _hits(_frame(), {'preprocess': {'flagging': {'method': ['sk']}}}, max_dd=2.0, gulp_size=2**14)
    pd.testing.assert_frame_equal(base, as_list, check_exact=True)
    padded, cfg = _hits(_frame(), {'preprocess': {'flagging': {'padding': 4}}}, max_dd=2.0, gulp_size=2**14)
    assert cfg['preprocess']['flagging']['padding'] == 4
    assert len(padded) == len(base)                      # same signals found


def test_observation_nfpc_sets_gulps_and_dc_spike():
    from hyperseti.pipeline import plan_gulps
    _, cfg = _hits(_frame(), {}, max_dd=1.0)
    assert cfg['observation']['nfpc'] == 'auto' and cfg['preprocess']['dc_spike']['enabled'] is False
    _, cfg = _hits(_frame(), {'observation': {'nfpc': 2**14}}, max_dd=1.0)
    assert cfg['observation']['nfpc'] == 2**14
    assert cfg['preprocess']['dc_spike']['enabled'] is True
    gs = cfg['pipeline']['gulp_size']
    ov = cfg['pipeline']['n_overlap']
    # Auto gulp_size nudges nfpc // 4 up for overlap so exactly 4 gulps cover each coarse channel
    assert 2**12 <= gs <= int(2**12 * 1.15)
    assert len(plan_gulps(2**14, gs, ov, nfpc=2**14)) == 4


def test_stamps_enabled_writes_stamps_next_to_output(tmp_path):
    from hyperseti.io.stamps import read_stamps
    out = tmp_path / 'frame.hitdb'
    hits, _ = _hits(_frame(), {'output': {'stamps': {'enabled': True, 'padding': 16}}},
                    max_dd=2.0, gulp_size=2**14, filename_out=str(out))
    stamps = tmp_path / 'frame.stamps.h5'
    assert out.is_dir() and stamps.is_file()
    assert len(read_stamps(str(stamps))) == len(hits)
    # Off by default
    _hits(_frame(), {}, max_dd=2.0, gulp_size=2**14, filename_out=str(tmp_path / 'b.csv'))
    assert not (tmp_path / 'b.stamps.h5').exists()


def test_overwrite_obs_from_config(tmp_path):
    out = tmp_path / 'db.hitdb'
    kw = dict(max_dd=2.0, gulp_size=2**14, filename_out=str(out), obs_id='obs')
    _hits(_frame(), {}, **kw)
    _hits(_frame(), {}, **kw)                                # default: replace
    with pytest.raises(FileExistsError):
        _hits(_frame(), {'output': {'hit_database': {'overwrite_obs': False}}}, **kw)
    _hits(_frame(), {'output': {'hit_database': {'overwrite_obs': False}}}, overwrite_obs=True, **kw)


def test_rest_frame_in_dat(tmp_path):
    from hyperseti.test_data import voyager_h5

    def read_dat(fn):
        lines = open(fn).read().splitlines()
        header = [c.strip() for c in lines[7][1:].split('\t') if c.strip()]
        rows = [line.split('\t') for line in lines if not line.startswith('#')]
        return pd.DataFrame(rows, columns=header).apply(pd.to_numeric)

    paths = {}
    for frame in ('barycentric', 'topocentric'):
        paths[frame] = str(tmp_path / f'{frame}.dat')
        _hits(voyager_h5, {'output': {'rest_frame': frame}}, max_dd=4.0, filename_out=paths[frame])
    bary, topo = read_dat(paths['barycentric']), read_dat(paths['topocentric'])
    assert np.allclose(topo['Corrected_Frequency'], topo['Uncorrected_Frequency'])
    assert not np.allclose(bary['Corrected_Frequency'], bary['Uncorrected_Frequency'], rtol=0, atol=1e-7)
    # The schema v1 key still works
    _hits(voyager_h5, {'output': {'barycentric': False}}, max_dd=4.0, filename_out=str(tmp_path / 'old.dat'))
    assert np.allclose(read_dat(str(tmp_path / 'old.dat'))['Corrected_Frequency'], topo['Corrected_Frequency'])
