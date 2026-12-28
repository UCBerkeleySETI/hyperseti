"""Regression tests for bugs found in the code review of the core search stages."""
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import from_metadata
from hyperseti.utils.gpu import HAS_CUPY, cp
from hyperseti.processing.hitsearch import merge_hits
from hyperseti.processing.preprocess import normalize
from hyperseti.processing.preprocess import block_sk
from hyperseti.utils.stats import sk_offset

needs_gpu = pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')

FOFF_HZ = 2.79
TSAMP_S = 18.25


def make_data(n_time=16, n_beam=1, n_chan=4096, seed=0):
    """Gamma noise with the variance expected for the time-bandwidth product (SK = 1)."""
    n_acc = round(2 * FOFF_HZ * TSAMP_S)
    data = np.random.default_rng(seed).gamma(n_acc, 1.0, (n_time, n_beam, n_chan)).astype('float32')
    return from_metadata(data, {
        'dims': ('time', 'beam_id', 'frequency'),
        'frequency_start': 1000 * u.MHz, 'frequency_step': FOFF_HZ * u.Hz,
        'time_start': Time(59000, format='mjd'), 'time_step': TSAMP_S * u.s,
    })


def make_hits(rows):
    df = pd.DataFrame(rows, columns=['snr', 'drift_rate', 'channel_idx', 'boxcar_size'])
    return df.assign(driftrate_idx=0, beam_idx=0)


MERGE_OPTIONS = dict(use_physical_drift=True, delta_dd=0.01, track_duration=270.0, f_step_hz=2.8)


def test_merge_keeps_weak_narrow_hit_crossing_strong_wide_hit():
    hits = make_hits([(1000.0, 0.0, 1000, 32), (15.0, 4.0, 900, 1)])
    assert len(merge_hits(hits, **MERGE_OPTIONS)) == 2


def test_merge_finds_wide_duplicate_drifting_the_other_way():
    # The tracks start 771 channels apart and meet at the last time sample
    hits = make_hits([(1000.0, 4.0, 1000, 1), (15.0, -4.0, 1771, 16)])
    assert list(merge_hits(hits, **MERGE_OPTIONS)['channel_idx']) == [1000]


def test_block_sk_with_fewer_subbands_than_dilation_window():
    da = make_data()
    da.data[:, :, :1024] *= np.random.default_rng(1).uniform(0.5, 1.5, 1024).astype('float32')
    flags = block_sk(normalize(da), n_chan_subband=1024, n_dilate=1)['bb_flag']
    assert flags.tolist() == [[True, True, False, False]]
    assert block_sk(da, n_chan_subband=1024, n_dilate=3)['bb_flag'].all()


def test_sk_offset_cache_follows_replaced_arrays():
    da = normalize(make_data(n_chan=64))
    before = sk_offset(da).copy()
    assert sk_offset(da) is sk_offset(da)
    da.attrs['preprocess']['level'] = da.attrs['preprocess']['level'] * 2
    np.testing.assert_allclose(sk_offset(da), 2 * before, rtol=1e-6)


@needs_gpu
def test_smear_corr_manager_info_and_reuse_after_reduce_max():
    from hyperseti.processing.dedoppler import dedoppler
    from hyperseti.kernels import SmearCorrMan

    da = make_data()
    da.data = cp.asarray(da.data)
    plane = dedoppler(da, max_dd=1.0)
    man = SmearCorrMan()
    man.init(*plane.shape)
    man.free()
    man.reduce_max(plane)
    assert 'maxval' in man.info()
    assert man.nbytes > 0
    man.init(*plane.shape)      # same shape as before free(): the output buffer must come back
    assert man.execute(plane).shape == plane.shape


@needs_gpu
def test_preflagged_channels_do_not_count_towards_max_flag_frac():
    from hyperseti import find_et

    da = make_data()
    da.data[:, 0, 3500] *= 3            # a tone in the part of the band that is not preflagged
    f_lo, f_hi = 1000.0, 1000.0 + 3000 * FOFF_HZ / 1e6
    ranges = [{'f_lo': f_lo, 'f_hi': f_hi, 'name': 'rfi'}]
    hits = find_et(da, set_values={'preprocess.preflag.ranges': ranges, 'preprocess.preflag.enabled': True},
                   threshold=10, max_dd=1.0, verbose=False).hit_table
    assert 3500 in set(hits['channel_idx'])


@needs_gpu
def test_configured_nfpc_sets_coarse_channel_columns():
    from hyperseti import find_et

    da = make_data()
    da.data[:, 0, 2700] *= 3
    hits = find_et(da, nfpc=1024, dc_spike=False, blank_edges=0, threshold=10, max_dd=0.5,
                   gulp_size=1024, verbose=False).hit_table
    top = hits[hits['channel_idx'] == 2700].iloc[0]
    assert (top['coarse_channel'], top['coarse_channel_idx']) == (2, 652)
    assert 'nfpc' not in da.attrs       # the caller's data are left alone


@needs_gpu
def test_companion_files_of_a_directory_output(tmp_path):
    from hyperseti import find_et

    find_et(make_data(), filename_out=f"{tmp_path / 'out.hitdb'}/", log_config=True, verbose=False)
    assert (tmp_path / 'out.yaml').is_file()


@needs_gpu
@pytest.mark.parametrize('options, error', [
    ({'screening': 'no_such_rules'}, 'no_such_rules'),
    ({'classification': 'no_such_catalog'}, 'no_such_catalog'),
    ({'telescope': 'GBTT'}, 'GBTT'),
    ({'filetype_out': 'xlsx'}, 'xlsx'),
])
def test_bad_options_fail_before_the_search(tmp_path, monkeypatch, options, error):
    from hyperseti import find_et
    from hyperseti.pipeline import workers

    monkeypatch.setattr(workers, 'search_gulps', lambda *args, **kwargs: pytest.fail('searched first'))
    with pytest.raises(ValueError, match=error):
        find_et(make_data(), filename_out=str(tmp_path / 'out'), verbose=False, **options)


@needs_gpu
def test_existing_observation_is_refused_before_the_search(tmp_path, monkeypatch):
    from hyperseti import find_et
    from hyperseti.pipeline import workers

    out = str(tmp_path / 'out.hitdb')
    find_et(make_data(), filename_out=out, obs_id='a', verbose=False)
    monkeypatch.setattr(workers, 'search_gulps', lambda *args, **kwargs: pytest.fail('searched first'))
    with pytest.raises(FileExistsError, match="'a'"):
        find_et(make_data(), filename_out=out, obs_id='a', overwrite_obs=False, verbose=False)
