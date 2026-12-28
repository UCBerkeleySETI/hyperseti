"""Regression tests for the code review of cadence, cadence_cluster, comb and classify."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.cadence import CadenceResult, HDBSCANEventSearch, Scan, check_cadence, find_et_cadence, find_events
from hyperseti.cadence_cluster import cluster_tracks_hdbscan, find_frequency_combs
from hyperseti.processing.classification import classify_hits, load_catalog
from hyperseti.processing.hitsearch import harvest_comb_teeth
from hyperseti.core.data_array import from_metadata

SCAN_GAP_S = 320.0


def make_scan(i: int, hits: pd.DataFrame | None, is_on: bool, foff: float = -2.79e-6,
              filename: str | None = None) -> Scan:
    return Scan(hits=hits, tstart=60000.0 + i * SCAN_GAP_S / 86400.0, tsamp=18.25, n_time=16,
                fch1=1500.0, foff=foff, n_chan=1 << 20, is_on=is_on,
                source='A' if is_on else 'B', filename=filename or f's{i}.h5')


def make_hit(i: int, f_mhz: float, drift: float = -0.5, snr: float = 50.0, **extra) -> dict:
    """A hit in scan i of a signal at f_mhz when the cadence starts."""
    return dict(f_start=f_mhz + drift * i * SCAN_GAP_S / 1e6, drift_rate=drift, snr=snr, **extra)


def comb_hit(i: int, f_mhz: float, tooth: int, half_width: int = 50, spacing_hz: float = 1000.0) -> dict:
    """The one hit kept for a comb centred on f_mhz whose brightest tooth is number `tooth`."""
    hit = make_hit(i, f_mhz + tooth * spacing_hz / 1e6, snr=80.0)
    centre = hit['f_start'] - tooth * spacing_hz / 1e6
    hit.update(comb_n_teeth=2 * half_width + 1, comb_spacing_hz=spacing_hz,
               comb_f_min=centre - half_width * spacing_hz / 1e6,
               comb_f_max=centre + half_width * spacing_hz / 1e6)
    return hit


def make_cadence(hits_of_scan, foff: float = -2.79e-6) -> list[Scan]:
    return [make_scan(i, pd.DataFrame(hits_of_scan(i)), i % 2 == 0, foff=foff) for i in range(6)]


# ---------------------------------------------------------------- combs collapsed in OFF scans


@pytest.mark.parametrize('foff', [-2.79e-6, 2.79e-6])
@pytest.mark.parametrize('method', ['seticore', 'hdbscan'])
def test_off_comb_vetoes_signal_on_any_of_its_teeth(method, foff):
    """Comb blanking keeps one tooth per comb; the others must still count as OFF hits."""
    def scans(offset_hz):
        def hits(i):
            if i % 2 == 0:
                return [make_hit(i, 1499.0 + offset_hz / 1e6)]
            return [comb_hit(i, 1499.0, tooth=40)]
        return make_cadence(hits, foff=foff)

    for on_tooth in (0.0, -50e3, 50e3, 7e3):
        assert len(find_events(scans(on_tooth), method=method)) == 0
    # Beyond the last tooth: not seen in the OFF scans. HDBSCAN can also tell a signal between
    # two teeth from the comb; seticore's veto range is as wide as the signal drifts in the cadence.
    between = (500.0, 7500.0) if method == 'hdbscan' else ()
    for clear in (52e3, -52e3) + between:
        assert find_events(scans(clear), method=method)['event_id'].nunique() == 1


@pytest.mark.parametrize('method', ['seticore', 'hdbscan'])
def test_comb_with_different_brightest_tooth_is_no_event(method):
    scans = make_cadence(lambda i: [comb_hit(i, 1499.0, tooth=0 if i % 2 == 0 else 40)])
    assert len(find_events(scans, method=method)) == 0


@pytest.mark.parametrize('method', ['seticore', 'hdbscan'])
def test_off_comb_vetoes_only_in_its_own_beam(method):
    def hits(i):
        if i % 2 == 0:
            return [make_hit(i, 1499.0, beam_idx=0), make_hit(i, 1499.0, beam_idx=1)]
        return [{**comb_hit(i, 1499.0, tooth=40), 'beam_idx': 1}]
    events = find_events(make_cadence(hits), method=method)
    assert events['event_id'].nunique() == 1
    assert set(events['beam_idx']) == {0}


@pytest.mark.parametrize('prefilter', [True, False])
def test_hdbscan_labels_hit_on_off_comb_as_off_match(prefilter):
    scans = make_cadence(lambda i: [make_hit(i, 1499.0)] if i % 2 == 0 else [comb_hit(i, 1499.0, tooth=40)])
    labeled = HDBSCANEventSearch(prefilter=prefilter).label_hits(scans)
    assert len(labeled) == 6
    assert (labeled.loc[labeled['is_on'], 'rfi_reason'] == 'off_match').all()


def test_hdbscan_keeps_spacing_from_comb_blanking():
    scans = make_cadence(lambda i: [comb_hit(i, 1499.0, tooth=0)] if i % 2 == 0 else [make_hit(i, 1400.0)])
    events = find_events(scans, method='hdbscan')
    assert events['event_id'].nunique() == 1
    assert (events['comb_id'] == -1).all()
    np.testing.assert_allclose(events['comb_spacing_hz'], 1000.0)


# ---------------------------------------------------------------- HDBSCAN with recent NumPy


def test_hdbscan_epsilon_merge_does_not_crash():
    """sklearn's HDBSCAN raises TypeError with NumPy 2.4+ when epsilon merges clusters."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n = 60
        cluster_id, track_id = cluster_tracks_hdbscan(
            rng.uniform(0, 2000, n), rng.integers(0, 6, n) * SCAN_GAP_S, rng.normal(0.3, 0.02, n),
            freq_tol_hz=28.0, drift_tol=0.019)
        assert len(cluster_id) == n and (track_id >= 0).all()


def test_labels_from_tree_merges_below_epsilon():
    """Two tight pairs 1 apart, far from a third: epsilon joins the pairs but not the third."""
    from hyperseti.cadence_cluster import _hdbscan_labels, _labels_from_tree, _make_hdbscan
    X = np.array([[0.0], [0.1], [1.1], [1.2], [50.0], [50.1]])
    kw = dict(metric='euclidean', min_cluster_size=2, min_samples=2, allow_single_cluster=True)
    tree = _make_hdbscan(cluster_selection_epsilon=0.0, **kw).fit(X)._single_linkage_tree_
    for epsilon, n_clusters in ((0.5, 3), (2.0, 2)):
        labels = _labels_from_tree(tree, 2, epsilon)
        assert len(set(labels)) == n_clusters and (labels >= 0).all()
        np.testing.assert_array_equal(labels, _hdbscan_labels(X, cluster_selection_epsilon=epsilon, **kw))
    assert labels[0] == labels[2] != labels[4]


# ---------------------------------------------------------------- comb harvesting


def test_comb_representative_survives_a_second_drift_cluster():
    """Hits in the drift windows of two clusters: the comb must keep its representative."""
    rng = np.random.default_rng(1)
    n_drift, n_chan, df_hz = 41, 65536, 2.7939677
    teeth = np.round(500 + np.arange(170) * 1000.0 / df_hz).astype(int)
    plane = rng.normal(0, 1, (n_drift, 1, n_chan)).astype('float32')
    for didx, amp in ((18, 40), (19, 60), (20, 70), (21, 68), (22, 60), (23, 40)):
        for offset in (-1, 0, 1):
            plane[didx, 0, teeth + offset] += amp
    meta = {'frequency_start': 1550.0 * u.MHz, 'frequency_step': -df_hz * u.Hz,
            'time_start': Time(60000.0, format='mjd'), 'time_step': 18.25 * u.s,
            'dims': ('time', 'beam_id', 'frequency')}
    dedopp = from_metadata(plane, dict(meta))
    dedopp.drift_rate = np.arange(n_drift) * 0.0102
    data = from_metadata(rng.normal(0, 1, (16, 1, n_chan)).astype('float32'), dict(meta))

    # Drift rows 20-22 are taken first (11 hits), then rows 18-20: both windows hold row 20,
    # which has the brightest hit
    didx = np.array([19] * 4 + [20] * 4 + [21] * 3 + [22] * 4)
    channel = teeth[5 + 9 * np.arange(len(didx))]
    hits = pd.DataFrame({
        'beam_idx': 0, 'driftrate_idx': didx, 'gulp_channel_idx': channel, 'snr': 60.0,
        'f_start': 1550.0 - channel * df_hz / 1e6, 'drift_rate': didx * 0.0102,
        'extent_lower': 2, 'extent_upper': 2,
    })
    hits.loc[7, 'snr'] = 100.0
    result = harvest_comb_teeth(dedopp, data, hits)

    assert result.n_combs == 1 and list(result.rep_updates) == [7]
    assert result.rep_updates[7]['comb_n_teeth'] > 150
    assert 7 not in result.suppressed_indices
    assert len(result.suppressed_indices) == len(set(result.suppressed_indices))
    assert list(hits.drop(index=result.suppressed_indices).index) == [7]


# ---------------------------------------------------------------- find_et_cadence and CadenceResult


class _FakeBrowser:
    """Stand-in for the HitBrowser find_et returns."""
    data_array = None

    def __init__(self, config):
        self.config = config
        self.hit_table = pd.DataFrame([make_hit(0, 1499.0)])

    def close(self):
        pass


@pytest.fixture
def searches(monkeypatch):
    """Replace find_et by a stub; returns the list of (filename, config, kwargs) searched."""
    import hyperseti.pipeline
    calls = []

    def fake_find_et(filename, config, **kwargs):
        calls.append((filename, config, kwargs))
        return _FakeBrowser(config)

    def fake_scan(cls, hits, data_array, is_on):
        i = len(calls) - 1
        return make_scan(i, hits, is_on, filename=os.fspath(calls[i][0]))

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
    from hyperseti.io import HitDatabase
    db_out = str(tmp_path / 'survey.hitdb')
    with HitDatabase(db_out, mode='a') as db:
        db.add_obs('earlier', pd.DataFrame([make_hit(0, 1499.0)]))
    find_et_cadence(['a.h5', 'b.h5'], pattern='AB', db_out=db_out)
    find_et_cadence(['a.h5', 'b.h5'], pattern='AB', db_out=db_out)   # replaces its own scans
    with HitDatabase(db_out) as db:
        assert set(db.list_obs()) == {'earlier', 'a.h5', 'b.h5'}

    searches.clear()
    with pytest.raises(FileExistsError):
        find_et_cadence(['a.h5', 'b.h5'], pattern='AB', db_out=db_out, overwrite_obs=False)
    assert searches == []


def test_scans_with_the_same_basename_are_refused(searches, tmp_path):
    """They would overwrite each other in the hit database."""
    files = [str(tmp_path / d / 'data.h5') for d in ('on', 'off')]
    db_out = str(tmp_path / 'cadence.hitdb')
    with pytest.raises(ValueError, match='data.h5'):
        find_et_cadence(files, pattern='AB', db_out=db_out)
    assert searches == []

    scans = [make_scan(i, pd.DataFrame([make_hit(i, 1499.0)]), i == 0, filename=fn)
             for i, fn in enumerate(files)]
    with pytest.raises(ValueError, match='data.h5'):
        CadenceResult(None, scans).to_db(db_out, mode='w', overwrite=True)


def test_check_cadence_applies_relative_tolerance_to_foff():
    scans = make_cadence(lambda i: [make_hit(i, 1499.0)])
    check_cadence(scans)
    scans[2].foff *= 1.003
    with pytest.raises(ValueError, match='foff'):
        check_cadence(scans)


def test_empty_events_keep_hit_table_dtypes():
    scans = make_cadence(lambda i: [make_hit(i, 1499.0, signal_class='CW_TONE', f_corrected=1499.1,
                                             beam_idx=0)])
    events = find_events(scans)
    assert len(events) == 0
    for col in ('signal_class', 'f_corrected', 'beam_idx', 'f_start'):
        assert events[col].dtype == scans[0].hits[col].dtype, col


# ---------------------------------------------------------------- classification


@pytest.mark.parametrize('spacing_hz, expected', [(1000.0, 'GPS_L2C'), (50.0, 'GPS_L2C'), (300.0, 'GPS_L2C'),
                                                  (333.0, ''), (425.0, ''), (575.0, '')])
def test_harmonics_of_a_small_spacing_do_not_match_everything(spacing_hz, expected):
    hits = pd.DataFrame([dict(f_start=1227.6, drift_rate=0.4, snr=50.0, hit_sk=1.0, signal_extent=10.0,
                              comb_n_teeth=50, comb_spacing_hz=spacing_hz, comb_acf_r=0.5,
                              comb_f_min=1227.0, comb_f_max=1228.0, comb_peak_cv=0.9)])
    assert classify_hits(hits)['rfi_source'].iloc[0] == expected


def test_directory_does_not_hide_bundled_catalog(tmp_path, monkeypatch):
    (tmp_path / 'satellites').mkdir()
    monkeypatch.chdir(tmp_path)
    assert load_catalog('satellites')[0]['name'] == 'satellites'


# ---------------------------------------------------------------- chance alignments


def comb_veto_rate(n_background: int, teeth: tuple[int, ...], max_chance: float | None, n_trials: int = 10) -> float:
    """Fraction of trials in which a signal at 0 Hz is in a comb with OFF tracks.

    The OFF tracks are the given teeth of a 1 kHz comb that includes the signal, and unrelated
    tracks at random frequencies within 250 kHz.
    """
    n_vetoed = 0
    for seed in range(n_trials):
        rng = np.random.default_rng(seed)
        f = np.concatenate([[0.0], 1000.0 * np.array(teeth, dtype=float), rng.uniform(-250e3, 250e3, n_background)])
        res = find_frequency_combs(f, np.zeros(len(f)), np.zeros(len(f)), np.arange(len(f)) > 0,
                                   tol_hz=5.6, max_chance=max_chance)
        n_vetoed += bool(res['comb_has_off'][0])
    return n_vetoed / n_trials


def test_chance_alignment_is_not_a_comb():
    """Three unrelated tracks often line up in a crowded band; that must not veto a signal."""
    assert comb_veto_rate(80, (), max_chance=None) > 0
    assert comb_veto_rate(80, (), max_chance=0.01) == 0


@pytest.mark.parametrize('n_background, teeth', [(0, (-1, 1)), (40, (-2, -1, 1, 2)), (80, (1, 2, 3, 4, 5, 6, 7, 8))])
def test_real_combs_still_veto(n_background, teeth):
    """Three teeth are enough in an empty band; a crowded one needs more."""
    assert comb_veto_rate(n_background, teeth, max_chance=0.01) == 1


def test_known_spacing_needs_less_evidence():
    """Three teeth among other tracks are accepted if the spacing was given."""
    rng = np.random.default_rng(1)
    f = np.concatenate([[0.0, 1000.0, 2000.0], rng.uniform(-250e3, 250e3, 40)])
    args = (f, np.zeros(len(f)), np.zeros(len(f)), np.arange(len(f)) > 0)
    assert find_frequency_combs(*args, tol_hz=5.6)['comb_id'][0] == -1
    assert find_frequency_combs(*args, tol_hz=5.6, known_spacings_hz=[1000.0])['comb_id'][0] >= 0


def test_comb_max_chance_reaches_the_search():
    """The hdbscan option is passed on: with None, three teeth veto even in a crowded band."""
    rng = np.random.default_rng(2)
    background = 1499.0 + rng.uniform(-0.25, 0.25, 40)

    def hits(i):
        if i % 2 == 0:
            return [make_hit(i, 1499.0)]
        return [make_hit(i, f) for f in (1499.001, 1499.002, *background[i // 2::3])]

    def reasons(**kwargs):
        search = HDBSCANEventSearch(enable_property_clustering=False, **kwargs)
        labelled = search.label_hits(make_cadence(hits))
        return set(labelled.loc[labelled['is_on'], 'rfi_reason'])

    assert reasons(comb_max_chance=None) == {'comb_rfi'}
    assert reasons() == {''}
