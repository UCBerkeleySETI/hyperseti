"""CPU tests for Stage 5 screening and cadence event search improvements."""
import sys
import types
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.cadence import (
    Scan,
    SeticoreEventSearch,
    find_et_cadence,
    find_events,
    parse_cadence,
)
from hyperseti.data_array import from_metadata
from hyperseti.screening import SCREEN_FLAGS, screen_hits

DF = 2.79       # Hz
DT = 18.0       # s
N_TIME = 16     # 288 s per scan
DUR = N_TIME * DT


def _drift_f(f0_mhz: float, drift_hz_s: float, t_s: float) -> float:
    return f0_mhz + drift_hz_s * t_s / 1e6


def _scan(rows, t_offset_s: float, is_on: bool, cols=None, filename: str = None) -> Scan:
    cols = cols or ['f_start', 'drift_rate', 'snr']
    df = pd.DataFrame(rows, columns=cols)
    return Scan(
        hits=df,
        tstart=60000.0 + t_offset_s / 86400.0,
        tsamp=DT,
        n_time=N_TIME,
        fch1=1000.0,
        foff=DF / 1e6,
        n_chan=2**20,
        is_on=is_on,
        source='ON_SRC' if is_on else 'OFF_SRC',
        filename=filename or f"scan_{int(t_offset_s)}.h5",
    )


# --- screening tests -------------------------------------------------------------

def test_screen_hits_nan_handling():
    rules = {
        'name': 'nan_test',
        'defaults': {'blk_sk_limit': 2.0, 'hit_sk_limit': 15.0, 'max_flag_frac': 0.5},
    }
    hits = pd.DataFrame({
        'f_start': [1000.0, 1001.0, 1002.0, 1003.0],
        'drift_rate': [0.3, 0.3, 0.3, 0.3],
        'blk_sk': [np.nan, 1.0, 1.0, 1.0],
        'hit_sk': [1.0, np.nan, 1.0, 1.0],
        'flag_frac': [0.0, 0.0, np.nan, 0.0],
    })

    strict = screen_hits(hits, rules)
    assert strict['screen_flags'].tolist() == [
        SCREEN_FLAGS['blk_sk'],
        SCREEN_FLAGS['hit_sk'],
        SCREEN_FLAGS['flag_frac'],
        0,
    ]
    assert strict['screen_pass'].tolist() == [False, False, False, True]

    permissive = screen_hits(hits, rules, reject_nan=False)
    assert permissive['screen_flags'].tolist() == [0, 0, 0, 0]
    assert permissive['screen_pass'].all()


def test_screen_hits_single_sided_zero_drift():
    rules_hi = {
        'name': 'only_hi',
        'defaults': {'zero_drift_high': 0.1},
    }
    hits = pd.DataFrame({
        'f_start': [1000.0] * 4,
        'drift_rate': [-0.05, 0.0, 0.05, 0.1],
        'in_bb_segment': [True] * 4,
    })
    out_hi = screen_hits(hits, rules_hi)
    assert out_hi['screen_flags'].tolist() == [
        0,
        SCREEN_FLAGS['zero_drift_bb'],
        SCREEN_FLAGS['zero_drift_bb'],
        0,
    ]

    rules_lo = {
        'name': 'only_lo',
        'defaults': {'zero_drift_low': -0.1},
    }
    hits_lo = pd.DataFrame({
        'f_start': [1000.0] * 4,
        'drift_rate': [-0.1, -0.05, 0.0, 0.05],
        'in_bb_segment': [True] * 4,
    })
    out_lo = screen_hits(hits_lo, rules_lo)
    assert out_lo['screen_flags'].tolist() == [
        0,
        SCREEN_FLAGS['zero_drift_bb'],
        SCREEN_FLAGS['zero_drift_bb'],
        0,
    ]


def test_screen_hits_telescope_id_nan_and_strings():
    hits = pd.DataFrame({
        'f_start': [2250.0] * 5,
        'drift_rate': [0.3] * 5,
        'snr': [20.0] * 5,
        'telescope_id': [np.nan, None, 'GBT', 6, 'Parkes'],
    })
    out = screen_hits(hits, 'gbt_seticore2')
    assert out['screen_pass'].tolist() == [True, True, False, False, True]
    assert out['screen_flags'].tolist() == [
        0,
        0,
        SCREEN_FLAGS['region_reject'],
        SCREEN_FLAGS['region_reject'],
        0,
    ]

    # Float column containing integers and NaN (pandas casts int + NaN to float64)
    hits_float = pd.DataFrame({
        'f_start': [2250.0, 2250.0],
        'drift_rate': [0.3, 0.3],
        'telescope_id': [6.0, np.nan],
    })
    out_f = screen_hits(hits_float, 'gbt_seticore2')
    assert out_f['screen_pass'].tolist() == [False, True]


def test_screen_hits_zero_drift_tol_none_guard():
    rules = {
        'name': 'tol_none',
        'defaults': {'drop_zero_drift': True, 'zero_drift_tol': None},
    }
    hits = pd.DataFrame({
        'f_start': [1000.0, 1000.0],
        'drift_rate': [0.0, 0.2],
    })
    out = screen_hits(hits, rules)
    assert out['screen_flags'].tolist() == [SCREEN_FLAGS['zero_drift'], 0]
    assert out['screen_pass'].tolist() == [False, True]


def test_screen_hits_vectorized_large_table():
    n = 10000
    rng = np.random.default_rng(7)
    f_start = np.where(np.arange(n) % 4 == 0, 2250.0, 5000.0)
    drift_rate = rng.choice([-0.5, 0.0, 0.5], size=n)
    blk_sk = np.where(np.arange(n) % 5 == 0, 2.5, 1.0)
    in_bb = (np.arange(n) % 3 == 0)
    hits = pd.DataFrame({
        'f_start': f_start,
        'drift_rate': drift_rate,
        'blk_sk': blk_sk,
        'hit_sk': np.ones(n),
        'in_bb_segment': in_bb,
        'telescope_id': np.full(n, 6, dtype='int64'),
    })
    out = screen_hits(hits, 'gbt_seticore2')
    assert out['screen_pass'].dtype == np.dtype('bool')
    assert out['screen_flags'].dtype == np.dtype('int32')
    expected_reject = (f_start == 2250.0)
    expected_blk = (blk_sk >= 2.0)
    expected_zd = in_bb & (drift_rate == 0.0)
    expected_pass = ~(expected_reject | expected_blk | expected_zd)
    assert np.array_equal(out['screen_pass'].to_numpy(), expected_pass)


# --- cadence event search tests --------------------------------------------------

def test_seticore_preserves_integer_dtypes():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    f0, drift = 1000.5, 0.25
    cols = ['f_start', 'drift_rate', 'snr', 'channel_idx', 'beam_idx', 'boxcar_size']

    scans = []
    for t, is_on in zip(times, on):
        if is_on:
            f = _drift_f(f0, drift, t)
            ch = int(round((f - 1000.0) / (DF / 1e6)))
            df = pd.DataFrame({
                'f_start': pd.Series([f], dtype='float64'),
                'drift_rate': pd.Series([drift], dtype='float64'),
                'snr': pd.Series([30.0], dtype='float32'),
                'channel_idx': pd.Series([ch], dtype='int64'),
                'beam_idx': pd.Series([0], dtype='int64'),
                'boxcar_size': pd.Series([2], dtype='int32'),
            })
        else:
            df = pd.DataFrame({
                'f_start': pd.Series([], dtype='float64'),
                'drift_rate': pd.Series([], dtype='float64'),
                'snr': pd.Series([], dtype='float32'),
                'channel_idx': pd.Series([], dtype='int64'),
                'beam_idx': pd.Series([], dtype='int64'),
                'boxcar_size': pd.Series([], dtype='int32'),
            })
        scans.append(Scan(
            hits=df[cols],
            tstart=60000.0 + t / 86400.0,
            tsamp=DT,
            n_time=N_TIME,
            fch1=1000.0,
            foff=DF / 1e6,
            n_chan=2**20,
            is_on=is_on,
            filename=f"scan_{t}.h5",
        ))

    ev = find_events(scans)
    assert len(ev) == 3
    assert ev['event_id'].dtype == np.dtype('int64')
    assert ev['scan_idx'].dtype == np.dtype('int64')
    assert np.issubdtype(ev['channel_idx'].dtype, np.integer)
    assert np.issubdtype(ev['beam_idx'].dtype, np.integer)
    assert np.issubdtype(ev['boxcar_size'].dtype, np.integer)


def test_seticore_empty_scans_and_zero_events_columns():
    expected_cols = {'event_id', 'scan_idx', 'filename', 'f_start', 'drift_rate', 'snr'}
    for method in ('seticore', 'hdbscan'):
        ev_empty = find_events([], method=method)
        assert len(ev_empty) == 0
        assert expected_cols.issubset(ev_empty.columns)
        assert ev_empty['event_id'].nunique() == 0

        scans = [_scan([], 0, True), _scan([], 300, False)]
        ev_none = find_events(scans, method=method)
        assert len(ev_none) == 0
        assert expected_cols.issubset(ev_none.columns)
        assert ev_none['event_id'].nunique() == 0


def test_seticore_multibeam_isolation():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    f0, drift = 1000.5, 0.25
    cols = ['f_start', 'drift_rate', 'snr', 'beam_idx']

    # ON signal in beam 0, coincident OFF RFI only in beam 1 -> NOT vetoed
    scans = []
    for t, is_on in zip(times, on):
        rows = [[_drift_f(f0, drift, t), drift, 35.0, 0 if is_on else 1]]
        scans.append(_scan(rows, t, is_on, cols=cols))
    ev = find_events(scans)
    assert ev['event_id'].nunique() == 1
    assert ev['beam_idx'].tolist() == [0, 0, 0]

    # Coincident OFF RFI in beam 0 DOES veto beam 0
    scans_vetoed = list(scans)
    scans_vetoed[3] = _scan([[_drift_f(f0, drift, 900), drift, 35.0, 0]], 900, False, cols=cols)
    assert len(find_events(scans_vetoed)) == 0

    # Independent ON events at identical frequency in beam 0 and beam 1 both survive
    scans_both = []
    for t, is_on in zip(times, on):
        rows = []
        if is_on:
            rows.append([_drift_f(f0, drift, t), drift, 35.0, 0])
            rows.append([_drift_f(f0, drift, t), drift, 40.0, 1])
        scans_both.append(_scan(rows, t, is_on, cols=cols))
    ev_both = find_events(scans_both)
    assert ev_both['event_id'].nunique() == 2
    assert len(ev_both) == 6
    assert set(ev_both['beam_idx']) == {0, 1}


def test_seticore_crossing_off_rfi_interval_overlap():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    f_on0, d_on = 1000.5, 0.20

    # Fast-drifting OFF hit starting 100 channels below the ON window at t=900
    # (outside wiggle_off=50) whose drift path sweeps right through the ON window.
    f_on_900 = _drift_f(f_on0, d_on, 900)
    f_off_start = f_on_900 - 100.0 * DF / 1e6
    d_off_cross = (200.0 * DF) / DUR   # crosses +200 channels during 288 s OFF scan

    scans_base = [
        _scan([[_drift_f(f_on0, d_on, t), d_on, 35.0]] if is_on else [], t, is_on)
        for t, is_on in zip(times, on)
    ]
    assert find_events(scans_base)['event_id'].nunique() == 1

    scans_cross = list(scans_base)
    scans_cross[3] = _scan([[f_off_start, d_off_cross, 25.0]], 900, False)
    assert len(find_events(scans_cross)) == 0

    # Non-overlapping OFF hit outside [lo - wiggle_off, hi + wiggle_off] does not veto
    f_off_far = f_on_900 - 200.0 * DF / 1e6
    scans_far = list(scans_base)
    scans_far[3] = _scan([[f_off_far, -0.2, 25.0]], 900, False)
    assert find_events(scans_far)['event_id'].nunique() == 1


def test_seticore_max_drift_diff():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    f0, d0 = 1000.5, 0.20

    # ON scan at t=600 starts on exact extrapolated path, but has an inconsistent drift_rate
    scans = []
    for t, is_on in zip(times, on):
        if is_on:
            dr = -0.80 if t == 600 else d0
            scans.append(_scan([[_drift_f(f0, d0, t), dr, 35.0]], t, True))
        else:
            scans.append(_scan([], t, False))

    assert find_events(scans)['event_id'].nunique() == 1
    assert len(find_events(scans, max_drift_diff=0.05)) == 0
    assert find_events(scans, max_drift_diff=1.1)['event_id'].nunique() == 1


def test_find_et_cadence_closes_browsers_and_guards_filename_out(monkeypatch):
    closed = []

    class _FakeBrowser:
        def __init__(self, idx: int, config: dict, raise_on_close_check: bool = False):
            self.idx = idx
            self.config = config            # find_et's HitBrowser carries the runtime config
            md = {
                'frequency_start': 1000.0 * u.MHz,
                'time_start': Time(60000.0 + idx * 300.0 / 86400.0, format='mjd'),
                'time_step': DT * u.s,
                'frequency_step': DF * u.Hz,
                'dims': ('time', 'beam_id', 'frequency'),
            }
            self.data_array = from_metadata(np.zeros((N_TIME, 1, 64), dtype='float32'), md)
            self.data_array.attrs['source'] = 'ON' if idx % 2 == 0 else 'OFF'
            self.data_array.attrs['name'] = f'scan_{idx}.h5'
            if idx % 2 == 0:
                self.hit_table = pd.DataFrame({
                    'f_start': [_drift_f(1000.0 + 30 * DF / 1e6, 0.2, idx * 300.0)],
                    'drift_rate': [0.2],
                    'snr': [30.0],
                })
            else:
                self.hit_table = pd.DataFrame(columns=['f_start', 'drift_rate', 'snr'])
            self._raise = raise_on_close_check

        def close(self):
            closed.append(self.idx)

    calls = []

    def _fake_find_et(fn, cfg, **kwargs):
        idx = len(calls)
        calls.append((fn, cfg['hitsearch']['threshold']))
        return _FakeBrowser(idx, {**cfg, 'scan': idx})

    fake_pipeline = types.SimpleNamespace(find_et=_fake_find_et)
    monkeypatch.setitem(sys.modules, 'hyperseti.pipeline', fake_pipeline)

    # Passing a single filename_out for a multi-scan cadence must raise ValueError
    with pytest.raises(ValueError, match="filename_out"):
        find_et_cadence(
            ['scan0.h5', 'scan1.h5'],
            {'dedoppler': {'max_dd': 1.0}, 'hitsearch': {'threshold': 10.0}},
            pattern='AB',
            filename_out='single_out.h5',
        )

    cfg = {'dedoppler': {'max_dd': 1.0}, 'hitsearch': {'threshold': 15.0}}
    result = find_et_cadence(
        ['a0.h5', 'b0.h5', 'a1.h5', 'c0.h5'],
        cfg,
        pattern='ABAC',
        off_threshold=5.0,
    )
    events, scans = result
    # The result records the config the first ON scan ran with
    assert result.config['scan'] == 0 and result.config['hitsearch']['threshold'] == 15.0
    assert closed == [0, 1, 2, 3]
    assert [t for _, t in calls] == [15.0, 5.0, 15.0, 5.0]
    assert len(scans) == 4
    assert events['event_id'].nunique() == 1

    # Handle is still closed even if Scan.from_data_array raises mid-cadence
    closed.clear()

    class _BrokenBrowser:
        hit_table = pd.DataFrame(columns=['f_start', 'drift_rate', 'snr'])
        config = {}
        data_array = None  # causes Scan.from_data_array to raise AttributeError

        def close(self):
            closed.append('broken')

    monkeypatch.setattr(fake_pipeline, 'find_et', lambda fn, cfg, **kw: _BrokenBrowser())
    with pytest.raises(AttributeError):
        find_et_cadence(['only.h5'], cfg, pattern='A')
    assert closed == ['broken']
