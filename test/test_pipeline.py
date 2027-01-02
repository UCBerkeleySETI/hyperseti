import pylab as plt
import cupy as cp
import numpy as np
import os
import shutil
import pytest

from hyperseti.io import from_fil, from_h5
from hyperseti.utils.log import get_logger
get_logger('hyperseti.pipeline', level='warning')

from hyperseti.test_data import voyager_h5

from hyperseti.pipeline import GulpPipeline, find_et

config = {
    'preprocess': {
        'preflag': {'enabled': True, 'edges': {'n_chan': 32768}},
        'flagging': {'enabled': True, 'method': 'sk'},
        'normalize': {
            'enabled': True,
            'bandpass': {'enabled': True, 'method': 'poly', 'poly': {'order': 5}},
        },
        'blank_extrema': {'enabled': True, 'threshold': 10000},
    },
    'dedoppler': {
        'kernel': 'dedoppler',
        'max_dd': 4.0,
        'min_dd': 'auto',
        'apply_smearing_corr': False,
        'boxcar_search': {'enabled': True, 'n_trials': 9},
        'plan': 'stepped',
        },
    'hitsearch': {
        'threshold': 20,
        'min_fdistance': 500,
        'iterative_blanking': {'enabled': True, 'max_iter': 2},
        'merge_duplicates': True,
    },
}

def test_pipeline():
    print("--- Stepped ---")
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

    print("--- Stepped ---")
    config['dedoppler']['plan']   = 'optimal'
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

    print("--- boxcar_search disabled ---")
    config['dedoppler']['plan']   = 'stepped'
    config['dedoppler']['apply_smearing_corr'] = False
    config['dedoppler']['boxcar_search'] = {'enabled': False}
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

    print("--- smearing_corr on ---")
    config['dedoppler']['apply_smearing_corr'] = True
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

def test_pipeline_to_db():
    try:
        config['dedoppler']['boxcar_search'] = {'enabled': False}
        hits_et = find_et(voyager_h5, 
                            config, 
                            gulp_size=2**20,
                            filename_out='test_voyager.hitdb'
                            )
        print(hits_et)   
    finally:
        fns = ('test_voyager.hitdb', )
        for fn in fns:
            if os.path.isdir(fn):
                shutil.rmtree(fn)          # Parquet hit database
            elif os.path.exists(fn):
                os.remove(fn)


def _synth_da(data, attrs=None, df=2.79, dt=18.0, f0=1000.0):
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    md = {'frequency_start': f0 * u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': dt * u.s, 'frequency_step': df * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(cp.asarray(data, dtype='float32'), md)
    d.attrs.update({'name': 'test', 'source': 'TEST'})
    if attrs:
        d.attrs.update(attrs)
    return d


def _chi2(T=16, B=1, F=8192, mean=100.0, seed=0):
    rng = np.random.default_rng(seed)
    n_acc = max(1, int(round(2.0 * 18.0 * 2.79)))
    return (mean * (1.0 + rng.normal(0.0, 1.0, (T, B, F)) / np.sqrt(n_acc))).astype('float32')


@pytest.mark.parametrize('bandpass', ['moving_median', 'moving_average', None])
def test_hit_sk_uses_exact_raw_power(bandpass):
    import pandas as pd
    import pytest
    from hyperseti.processing.hitsearch import hit_features
    from hyperseti.processing.preprocess import normalize
    from hyperseti.utils.stats import n_accumulations

    F = 8192
    x = _chi2(F=F)
    x *= (1 + 0.02 * np.arange(16) / 16)[:, None, None].astype('float32')
    x[:, 0, 4000] *= np.linspace(0.5, 1.5, 16).astype('float32')
    raw = x[:, 0, 4000].astype('float64')
    d = normalize(_synth_da(x.copy()), bandpass=bandpass)
    hits = pd.DataFrame({'gulp_channel_idx': [4000], 'beam_idx': [0], 'drift_rate': [0.0], 'snr': [10.0]})
    hit_features(hits, d)
    n, n_acc = len(raw), n_accumulations(d)
    sk_raw = (n * n_acc + 1.0) / (n - 1.0) * (n * (raw ** 2).sum() / raw.sum() ** 2 - 1.0)
    assert hits['hit_sk'].iloc[0] == pytest.approx(sk_raw, rel=1e-4)


def test_hit_features_sk_power_flags():
    import pandas as pd
    from hyperseti.processing.hitsearch import hit_features
    from hyperseti.processing.preprocess import normalize

    x = _chi2(F=4096)
    x[:, 0, 1000] += 500
    x[::4, 0, 3000] += 2000
    d = normalize(_synth_da(x))
    mask = cp.zeros(4096, dtype=bool)
    mask[3000] = True
    hits = pd.DataFrame({'gulp_channel_idx': [1000, 3000, 2000], 'beam_idx': [0, 0, 0],
                         'drift_rate': [0.0, 0.0, 0.0], 'snr': [10.0, 10.0, 10.0]})
    hits = hit_features(hits, d, mask=mask)
    assert hits['hit_sk'][0] < 0.2
    assert hits['hit_sk'][1] > 3
    assert abs(hits['hit_sk'][2] - 1) < 0.6
    assert hits['flag_frac'].tolist() == [0, 1, 0]
    sc = float(d.attrs['preprocess']['scale'][0, 1000])
    assert np.isclose(hits['power'][0], 10 * sc / 4)


def test_pipeline_adds_hit_columns():
    from astropy.time import Time

    x = _chi2(F=8192)
    x[:, 0, 4000] += 100
    d = _synth_da(x, attrs={'nfpc': 4096, 'telescope_id': 6})
    cfg = {
        'preprocess': {
            'dc_spike': {'enabled': True},
            'normalize': {
                'enabled': True,
                'method': 'mad',
                'bandpass': {'enabled': True, 'method': 'moving_average'},
            },
            'block_sk': {'enabled': True, 'n_chan_subband': 2048},
        },
        'dedoppler': {'kernel': 'dedoppler', 'max_dd': 1.0, 'apply_smearing_corr': False, 'plan': 'optimal'},
        'hitsearch': {
            'threshold': 20,
            'iterative_blanking': {'enabled': True, 'max_iter': 2, 'padding': 4},
        },
    }
    hits = GulpPipeline(d, cfg).run()
    assert len(hits) == 1
    for col in ('t_start', 't_end', 'duration', 'f_end', 'coarse_channel', 'coarse_channel_idx',
                'power', 'hit_sk', 'flag_frac', 'blk_sk', 'in_bb_segment', 'blank_count'):
        assert col in hits.columns, col
    h = hits.iloc[0]
    assert h['coarse_channel'] == 0 and h['coarse_channel_idx'] == 4000
    assert np.isclose(h['duration'], 16 * 18.0)
    assert np.isclose(h['t_start'], Time('2025-01-01T00:00:00').mjd)
    assert h['blank_count'] == 1


def test_bug10_merge_hits_physical_drift_stepped():
    T, F = 16, 1024
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 1.0, (T, 1, F)).astype('float32')
    for t in range(T):
        x[t, 0, 500] += 10.0
        x[t, 0, 502 + (8 * t + T // 2) // T] += 10.0
    da = _synth_da(x, df=1.0, dt=1.0)
    cfg = {
        'preprocess': {'normalize': {'enabled': False}},
        'dedoppler': {'kernel': 'dedoppler', 'max_dd': 1.0, 'plan': 'stepped', 'apply_smearing_corr': False,
                      'boxcar_search': {'enabled': False}},
        'hitsearch': {
            'threshold': 15.0,
            'min_fdistance': 1,
            'iterative_blanking': {'enabled': False},
            'merge_duplicates': True,
        },
    }
    hits = GulpPipeline(da, cfg).run()
    assert len(hits) == 2
    assert np.isclose(sorted(hits['drift_rate'].tolist()), [0.0, 0.5], atol=0.1).all()


def test_bug12_blank_hits_blank_mask_updates_ddsk_and_n_valid():
    T, F = 16, 1024
    x = _chi2(T=T, F=F, mean=100.0, seed=13)
    for t in range(T):
        x[t, 0, 512] += 1000.0
        x[t, 0, 504 + t] += 150.0
    da = _synth_da(x, df=1.0, dt=1.0)
    cfg = {
        'preprocess': {
            'flagging': {'enabled': False},
            'normalize': {
                'enabled': True,
                'method': 'std',
                'bandpass': {'enabled': True, 'method': 'moving_average', 'moving_average': {'window_size': 128}},
            },
        },
        'dedoppler': {'kernel': 'ddsk', 'max_dd': 1.5, 'plan': 'optimal', 'apply_smearing_corr': False},
        'hitsearch': {
            'threshold': 10.0,
            'min_fdistance': 16,
            'iterative_blanking': {'enabled': True, 'max_iter': 2, 'padding': 2},
        },
    }
    hits = GulpPipeline(da, cfg).run()
    assert len(hits) >= 2
    iter2 = hits[hits['blank_count'] == 2]
    assert len(iter2) >= 1
    assert float(iter2.iloc[0]['ddsk']) < 0.5
    assert abs(float(iter2.iloc[0]['ddsk']) - float(iter2.iloc[0]['hit_sk'])) < 0.25


def test_bug14_hit_features_power_boxcar_and_path_scale():
    import pandas as pd
    from hyperseti.processing.hitsearch import hit_features
    from hyperseti.processing.preprocess import normalize

    x = _chi2(T=16, F=1024, mean=100.0, seed=15)
    da = normalize(_synth_da(x))
    hits = pd.DataFrame({
        'gulp_channel_idx': [200, 200],
        'beam_idx': [0, 0],
        'drift_rate': [0.0, 0.0],
        'snr': [32.0, 32.0],
        'boxcar_size': [1, 16],
    })
    out = hit_features(hits, da)
    assert np.isclose(out['power'].iloc[0] / out['power'].iloc[1], 4.0, rtol=1e-5)


def test_bug16_cadence_and_tsdat_and_negative_max_dd(tmp_path):
    import pandas as pd
    import pytest
    from hyperseti.cadence import HDBSCANEventSearch, Scan, SeticoreEventSearch
    from hyperseti.cli.tsdat import write_tophit_line
    from hyperseti.processing.dedoppler import dedoppler

    da = _synth_da(np.zeros((8, 1, 64), dtype='float32'))
    with pytest.raises(ValueError, match="non-negative"):
        dedoppler(da, max_dd=-4.0, min_dd=None)

    dat_path = tmp_path / "out.dat"
    with open(dat_path, 'w') as fh:
        write_tophit_line(fh, 1, 12345, 1000.0, 0.25, 25.0)
    assert "\t12345\t" in dat_path.read_text()

    def _scan(is_on, idx, rows):
        return Scan(
            hits=pd.DataFrame(rows),
            tstart=60000.0 + idx * 0.01,
            tsamp=1.0,
            n_time=10,
            fch1=1000.0,
            foff=-1e-6,
            n_chan=10000,
            is_on=is_on,
            filename=f"s{idx}.h5",
        )

    t_gap = 0.01 * 86400.0
    dr = 1.0
    f_ev = 999.995
    scans_off_first = [
        _scan(False, 0, {'f_start': [999.999], 'drift_rate': [0.5], 'snr': [30.0]}),
        _scan(True, 1, {'f_start': [f_ev + dr * (1 * t_gap) / 1e6], 'drift_rate': [dr], 'snr': [40.0]}),
        _scan(False, 2, []),
        _scan(True, 3, {'f_start': [f_ev + dr * (3 * t_gap) / 1e6], 'drift_rate': [dr], 'snr': [42.0]}),
    ]
    ev_seti = SeticoreEventSearch().find_events(scans_off_first)
    assert len(ev_seti) == 2 and sorted(ev_seti['scan_idx'].tolist()) == [1, 3]

    scans_mb = []
    for idx, is_on in enumerate([True, False, True, False, True, False]):
        rows = [{'f_start': 999.998, 'drift_rate': 0.5, 'snr': 50.0, 'beam_idx': 0}]
        if is_on:
            rows.append({'f_start': 999.998 + 0.5 * (idx * t_gap) / 1e6, 'drift_rate': 0.5, 'snr': 45.0, 'beam_idx': 1})
        scans_mb.append(_scan(is_on, idx, rows))

    labeled = HDBSCANEventSearch(min_on_scans=3, comb_min_size=5).label_hits(scans_mb)
    b1_events = labeled[(labeled['beam_idx'] == 1) & labeled['is_event']]
    b0_events = labeled[(labeled['beam_idx'] == 0) & labeled['is_event']]
    assert len(b1_events) == 3
    assert len(b0_events) == 0


if __name__ == "__main__":
    test_pipeline()
    test_pipeline_to_db()

@pytest.mark.parametrize('max_iter, unfinished', [(2, True), (16, False)])
def test_warning_when_blanking_iterations_run_out(max_iter, unfinished):
    """Tones closer than min_fdistance are found one per iteration; stopping before the last must be reported."""
    import logbook
    x = _chi2(F=16384, seed=21)
    for k in range(4):
        x[:, 0, 8000 + 60 * k] += 100.0 - 10 * k
    cfg = {
        'dedoppler': {'max_dd': 1.0},
        'hitsearch': {'threshold': 20, 'min_fdistance': 1000, 'comb_blanking': False,
                      'iterative_blanking': {'enabled': True, 'max_iter': max_iter}},
    }
    with logbook.TestHandler() as log:
        hits = find_et(_synth_da(x), cfg, gulp_size=16384).hit_table
    assert len(hits) == (2 if unfinished else 4)
    assert any('blanking iterations' in m for m in log.formatted_records) == unfinished
