"""CPU tests for hyperseti.cadence (SeticoreEventSearch, Scan, CadenceResult, find_et_cadence)."""
import matplotlib
matplotlib.use("Agg")

import sys
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.cadence import CadenceResult, Scan, SeticoreEventSearch, find_et_cadence, find_events, parse_cadence
from hyperseti.core.data_array import from_metadata
from hyperseti.io.hit_db import HitDatabase

from ._helpers import _make_hits_df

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
    for method in ('seticore', 'hdbscan', 'track'):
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


def test_cadence_result_wrapper(tmp_path):
    hits_on = _make_hits_df().iloc[:1].copy()
    hits_off = _make_hits_df().iloc[0:0].copy()
    s0 = Scan(hits=hits_on, tstart=60000.0, tsamp=10.0, n_time=16, fch1=1420.0, foff=-1e-6, n_chan=512, is_on=True, source="A", filename="a0.h5")
    s1 = Scan(hits=hits_off, tstart=60000.003, tsamp=10.0, n_time=16, fch1=1420.0, foff=-1e-6, n_chan=512, is_on=False, source="B", filename="b0.h5")
    s2 = Scan(hits=hits_on.assign(f_start=hits_on['f_start'] + hits_on['drift_rate'] * (0.006 * 86400.0) / 1e6),
              tstart=60000.006, tsamp=10.0, n_time=16, fch1=1420.0, foff=-1e-6, n_chan=512, is_on=True, source="A", filename="a1.h5")

    res = CadenceResult(events=pd.DataFrame(), scans=[s0, s1, s2], pattern="ABA")
    ev = res.find_events(method='seticore', drift_tol=0.05)
    assert len(res) == 1 and len(ev) == 2
    ev_unpacked, scans_unpacked = res
    assert len(scans_unpacked) == 3 and len(ev_unpacked) == 2
    assert list(res.summary()['role']) == ['ON', 'OFF', 'ON']
    assert "CadenceResult" in res._repr_html_()

    labeled = res.label_hits(drift_tol=0.05, ddsk_tol=None)
    assert 'is_event' in labeled.columns

    fig_h, _ = res.plot_hits()
    assert fig_h is not None
    plt.close(fig_h)

    db_path = tmp_path / "cad.hitdb"
    res.to_db(db_path, mode='w', overwrite=True)
    with HitDatabase(db_path, mode='r') as db:
        assert len(db.list_obs()) == 3


def test_run_cadence_off_threshold_beats_threshold_override(monkeypatch):
    from hyperseti import pipeline
    from hyperseti.cadence import run_cadence

    seen = {}

    def fake_iter(filenames, per_file_configs=None, **kwargs):
        seen.update(configs=per_file_configs, kwargs=kwargs)
        raise RuntimeError('stop')

    monkeypatch.setattr(pipeline, 'iter_find_et', fake_iter)
    with pytest.raises(RuntimeError, match='stop'):
        run_cadence(['a.h5', 'b.h5'], pattern='AB', threshold=30, off_threshold=8)
    assert [c['hitsearch']['threshold'] for c in seen['configs']] == [30, 8]
    assert 'threshold' not in seen['kwargs']


def test_run_cadence_rejects_on_error_skip():
    from hyperseti.cadence import run_cadence

    with pytest.raises(ValueError, match='on_error'):
        run_cadence(['a.h5', 'b.h5'], pattern='AB', on_error='skip')


_REV_SCAN_GAP_S = 320.0


def _rev_make_scan(i: int, hits: pd.DataFrame | None, is_on: bool, foff: float = -2.79e-6,
                   filename: str | None = None) -> Scan:
    return Scan(hits=hits, tstart=60000.0 + i * _REV_SCAN_GAP_S / 86400.0, tsamp=18.25, n_time=16,
                fch1=1500.0, foff=foff, n_chan=1 << 20, is_on=is_on,
                source='A' if is_on else 'B', filename=filename or f's{i}.h5')


def _rev_make_hit(i: int, f_mhz: float, drift: float = -0.5, snr: float = 50.0, **extra) -> dict:
    return dict(f_start=f_mhz + drift * i * _REV_SCAN_GAP_S / 1e6, drift_rate=drift, snr=snr, **extra)


def _rev_make_cadence(hits_of_scan, foff: float = -2.79e-6) -> list[Scan]:
    return [_rev_make_scan(i, pd.DataFrame(hits_of_scan(i)), i % 2 == 0, foff=foff) for i in range(6)]


class _FakeBrowserStub:
    data_array = None

    def __init__(self, config):
        self.config = config
        self.hit_table = pd.DataFrame([_rev_make_hit(0, 1499.0)])

    def close(self):
        pass


@pytest.fixture
def searches(monkeypatch):
    import os
    import hyperseti.pipeline
    calls = []

    def fake_find_et(filename, config, **kwargs):
        calls.append((filename, config, kwargs))
        return _FakeBrowserStub(config)

    def fake_scan(cls, hits, data_array, is_on):
        i = len(calls) - 1
        return _rev_make_scan(i, hits, is_on, filename=os.fspath(calls[i][0]))

    monkeypatch.setattr(hyperseti.pipeline, 'find_et', fake_find_et)
    monkeypatch.setattr(Scan, 'from_data_array', classmethod(fake_scan))
    return calls


@pytest.mark.parametrize('kwargs, error', [
    ({'method': 'hdbcsan'}, ValueError),
    ({'method_kwargs': {'wigle_on': 1}}, TypeError),
])
def test_cadence_checks_event_search_before_searching(searches, kwargs, error):
    with pytest.raises(error):
        find_et_cadence(['a.h5', 'b.h5'], pattern='AB', **kwargs)
    assert searches == []


@pytest.mark.parametrize('kwargs', [
    {'threshold': 20.0},
    {'set_values': {'hitsearch.threshold': 20.0}},
])
def test_off_threshold_wins_over_threshold_override(searches, kwargs):
    find_et_cadence(['a.h5', 'b.h5'], pattern='AB', off_threshold=5.0, max_dd=2.0, **kwargs)
    assert [cfg['hitsearch']['threshold'] for _, cfg, _ in searches] == [20.0, 5.0]
    assert [cfg['dedoppler']['max_dd'] for _, cfg, _ in searches] == [2.0, 2.0]
    assert all('threshold' not in kw and 'set_values' not in kw for _, _, kw in searches)


def test_cadence_db_out_keeps_other_observations(searches, tmp_path):
    db_out = str(tmp_path / 'survey.hitdb')
    with HitDatabase(db_out, mode='a') as db:
        db.add_obs('earlier', pd.DataFrame([_rev_make_hit(0, 1499.0)]))
    find_et_cadence(['a.h5', 'b.h5'], pattern='AB', db_out=db_out)
    find_et_cadence(['a.h5', 'b.h5'], pattern='AB', db_out=db_out)   # replaces its own scans
    with HitDatabase(db_out) as db:
        assert set(db.list_obs()) == {'earlier', 'a.h5', 'b.h5'}

    searches.clear()
    with pytest.raises(FileExistsError):
        find_et_cadence(['a.h5', 'b.h5'], pattern='AB', db_out=db_out, overwrite_obs=False)
    assert searches == []


def test_scans_with_the_same_basename_are_refused(searches, tmp_path):
    files = [str(tmp_path / d / 'data.h5') for d in ('on', 'off')]
    db_out = str(tmp_path / 'cadence.hitdb')
    with pytest.raises(ValueError, match='data.h5'):
        find_et_cadence(files, pattern='AB', db_out=db_out)
    assert searches == []

    scans = [_rev_make_scan(i, pd.DataFrame([_rev_make_hit(i, 1499.0)]), i == 0, filename=fn)
             for i, fn in enumerate(files)]
    with pytest.raises(ValueError, match='data.h5'):
        CadenceResult(None, scans).to_db(db_out, mode='w', overwrite=True)


def test_check_cadence_applies_relative_tolerance_to_foff():
    from hyperseti.cadence import check_cadence

    scans = _rev_make_cadence(lambda i: [_rev_make_hit(i, 1499.0)])
    check_cadence(scans)
    scans[2].foff *= 1.003
    with pytest.raises(ValueError, match='foff'):
        check_cadence(scans)


def test_empty_events_keep_hit_table_dtypes():
    scans = _rev_make_cadence(lambda i: [_rev_make_hit(i, 1499.0, signal_class='CW_TONE',
                                                       f_corrected=1499.1, beam_idx=0)])
    events = find_events(scans)
    assert len(events) == 0
    for col in ('signal_class', 'f_corrected', 'beam_idx', 'f_start'):
        assert events[col].dtype == scans[0].hits[col].dtype, col


def test_cadence_scan_resolve_path_and_result_helpers(tmp_path):
    import logbook
    from hyperseti.cadence import check_cadence

    moved = tmp_path / 'obs.h5'
    moved.write_bytes(b'dummy')
    s = Scan(hits=None, tstart=60000.0, tsamp=10.0, n_time=8, fch1=1420.0, foff=-0.001,
             n_chan=64, is_on=True, source='', filename='/nonexistent/dir/obs.h5')
    assert s.resolve_path(tmp_path) == str(moved)

    s2 = Scan(hits=None, tstart=60000.01, tsamp=10.0, n_time=8, fch1=1420.0, foff=-0.001,
              n_chan=64, is_on=False, source='', filename='off.h5')
    with logbook.TestHandler() as handler:
        check_cadence([s, s2])
        assert not any('source name' in rec.message for rec in handler.records)

    s_on = Scan(
        hits=pd.DataFrame({'f_start': [1420.0], 'drift_rate': [0.5], 'snr': [30.0]}),
        tstart=60000.0, tsamp=10.0, n_time=8, fch1=1420.0, foff=-0.001, n_chan=64, is_on=True,
    )
    res = CadenceResult(events=pd.DataFrame(), scans=[s_on, s2], method='seticore')
    fig, ax = plt.subplots()
    try:
        fig2, ax2 = res.plot_hits(ax=ax, figsize=(8, 3), color='navy', alpha=0.5)
        assert fig2 is fig and ax2 is ax
    finally:
        plt.close(fig)

    db_path = tmp_path / 'cadence.hitdb'
    res.to_db(db_path, mode='w')
    assert db_path.exists()


def test_cadence_seticore_event():
    f0, drift = 1000.5, 0.2
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    scans = [_scan([[_drift_f(f0, drift, t), drift, 30.0]] if is_on else [], t, is_on)
             for t, is_on in zip(times, on)]
    ev = find_events(scans)
    assert ev['event_id'].nunique() == 1 and sorted(ev['scan_idx']) == [0, 2, 4]

    scans[3] = _scan([[_drift_f(f0, drift, 900), drift, 12.0]], 900, False)
    assert len(find_events(scans)) == 0
    assert len(find_events(scans, snr_off=15)) > 0

    scans = [_scan([[f0, 0.0, 30.0]] if is_on else [], t, is_on) for t, is_on in zip(times, on)]
    assert len(find_events(scans)) == 0


def test_cadence_drift_tol():
    f0, times, on = 1000.5, [0, 300, 600, 900, 1200, 1500], parse_cadence('ABACAD', 6)
    f_on = {0: f0, 600: _drift_f(f0, 0.2, 600) + 20 * DF / 1e6, 1200: _drift_f(f0, 0.2, 1200) + 40 * DF / 1e6}
    scans = [_scan([[f_on[t], 0.2, 30.0]] if is_on else [], t, is_on) for t, is_on in zip(times, on)]
    assert len(find_events(scans)) == 0
    assert find_events(scans, drift_tol=0.15)['event_id'].nunique() == 1


def test_cadence_custom_method():
    from hyperseti.cadence import EVENT_SEARCH_METHODS, EventSearch, get_event_search, register_event_search

    @register_event_search
    class EveryOnHit(EventSearch):
        name = 'test_every_on_hit'
        def find_events(self, scans):
            return pd.concat([s.hits.assign(scan_idx=i) for i, s in enumerate(scans) if s.is_on])
    try:
        scans = [_scan([[1000.1, 0.1, 20.0]], 0, True), _scan([], 300, False)]
        assert len(find_events(scans, method='test_every_on_hit')) == 1
        assert isinstance(get_event_search('test_every_on_hit'), EveryOnHit)
    finally:
        EVENT_SEARCH_METHODS.pop('test_every_on_hit')
    with pytest.raises(ValueError):
        get_event_search('nope')
