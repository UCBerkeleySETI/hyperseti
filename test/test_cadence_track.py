"""CPU tests for the 'track' event search (hyperseti.cadence.track) and the data check (data_check)."""
import h5py
import numpy as np
import pandas as pd
import pytest

from hyperseti.cadence import CadenceResult, Scan, TrackEventSearch, check_events, find_events, search_events
from hyperseti.cadence import track as track_module

FOFF_HZ = -2.8
TSAMP = 18.0
N_TIME = 16
PATH_S = (N_TIME - 1) * TSAMP
GAP_S = 320.0       # between scan starts
F0_MHZ = 1500.0
STEP = abs(FOFF_HZ) / PATH_S     # one drift step (Hz/s)


def hit(i: int, f_hz: float, drift: float, snr: float = 30.0, sk: float = 1.0, accel: float = 0.0, **extra) -> dict:
    """Hit in scan i of a signal at f_hz (Hz from F0_MHZ) with this drift at the start of scan 0."""
    t_mid = i * GAP_S + PATH_S / 2
    d = drift + accel * t_mid
    f_mid = f_hz + drift * t_mid + 0.5 * accel * t_mid ** 2
    return dict(f_start=F0_MHZ + (f_mid - d * PATH_S / 2) / 1e6, drift_rate=d, snr=snr, hit_sk=sk, **extra)


def cadence(on=(), off=(), pattern: str = 'ABACAD', filenames=None, n_chan: int = 4096) -> list[Scan]:
    """Scans whose ON (or OFF) hits are made by calling each function in on (or off) with the scan index."""
    scans = []
    for i, c in enumerate(pattern):
        is_on = c == 'A'
        rows = [f(i) for f in (on if is_on else off)]
        hits = pd.DataFrame([r for r in rows if r is not None])
        if len(hits) == 0:
            hits = pd.DataFrame(columns=['f_start', 'drift_rate', 'snr', 'hit_sk'])
        scans.append(Scan(hits=hits, tstart=60000.0 + i * GAP_S / 86400.0, tsamp=TSAMP, n_time=N_TIME, fch1=F0_MHZ,
                          foff=FOFF_HZ / 1e6, n_chan=n_chan, is_on=is_on, source='ON' if is_on else 'OFF',
                          filename=filenames[i] if filenames else f's{i}.h5'))
    return scans


def n_events(events: pd.DataFrame) -> int:
    return events['event_id'].nunique() if len(events) else 0


def signal(i: int) -> dict:
    return hit(i, -4000.0, 0.3)


def test_finds_a_drifting_signal():
    ev = find_events(cadence(on=[signal]), method='track')
    assert list(ev['event_id']) == [0, 0, 0] and list(ev['scan_idx']) == [0, 2, 4]
    assert list(ev['filename']) == ['s0.h5', 's2.h5', 's4.h5']
    assert ev['hit_sk'].eq(1.0).all() and {'t_mid', 'f_mid'} <= set(ev.columns)
    # f_mid follows the drift from one scan to the next
    assert np.diff(ev['f_mid']) * 1e6 == pytest.approx(0.3 * 2 * GAP_S, abs=1e-3)
    assert ev['event_id'].dtype == np.dtype('int64')


def test_needs_a_hit_in_every_on_scan():
    assert n_events(find_events(cadence(on=[lambda i: signal(i) if i != 2 else None]), method='track')) == 0


@pytest.mark.parametrize('scans', [[], cadence(), cadence(on=[signal], pattern='BBB')])
def test_no_events(scans):
    ev = find_events(scans, method='track')
    assert len(ev) == 0 and {'event_id', 'scan_idx', 'filename', 'f_start', 'drift_rate', 'snr'} <= set(ev.columns)


def test_off_scan_first():
    ev = find_events(cadence(on=[signal], pattern='BACADA'), method='track')
    assert list(ev['scan_idx']) == [1, 3, 5]


def crossing(drift: float, sk: float = 1.0):
    """Interference at the signal's frequency in the middle of scan 1, with its own drift and kurtosis."""
    t1 = GAP_S + PATH_S / 2
    return lambda i: hit(i, -4000.0 + (0.3 - drift) * t1, drift, sk=sk)


def test_only_matching_off_hits_reject():
    def found(off, **kwargs):
        return n_events(find_events(cadence(on=[signal], off=[off]), method='track', **kwargs))
    assert found(crossing(0.3)) == 0                          # same frequency, drift and kurtosis
    assert found(crossing(0.3 + STEP)) == 0                   # within the drift tolerance
    assert found(crossing(0.3 + 6 * STEP)) == 1               # crosses at another drift rate
    assert found(crossing(-0.1)) == 1
    assert found(crossing(0.3, sk=8.0)) == 1                  # same drift, but clearly pulsed
    assert found(crossing(0.3, sk=8.0), sk_tol=None) == 0     # kurtosis ignored
    assert found(crossing(0.3), snr_off=50) == 1              # weaker than snr_off


def test_missing_kurtosis_is_ignored():
    scans = cadence(on=[signal], off=[crossing(0.3, sk=np.nan)])
    assert n_events(find_events(scans, method='track')) == 0
    for s in scans:
        s.hits = s.hits.drop(columns='hit_sk')
    assert n_events(find_events(scans, method='track')) == 0
    assert n_events(find_events(cadence(on=[lambda i: {**signal(i), 'hit_sk': np.nan}]), method='track')) == 1


def test_follows_a_changing_drift_rate():
    accel = 5e-5      # Hz/s^2: 4 drift steps over the cadence, as for a source near 8 GHz
    def curved(i):
        return hit(i, -4000.0, 0.3, accel=accel)
    assert n_events(find_events(cadence(on=[curved]), method='track', accel_tol=accel)) == 1
    # The OFF check follows it too, and is not fooled by where the first scan's drift would lead
    assert n_events(find_events(cadence(on=[curved], off=[curved]), method='track', accel_tol=accel)) == 0


def test_default_accel_tol_scales_with_frequency():
    low = cadence(on=[signal])
    high = cadence(on=[signal])
    for s in high:
        s.fch1 *= 5
    tol = [TrackEventSearch()._tolerances(s)[0].accel_tol for s in (low, high)]
    assert tol[1] == pytest.approx(5 * tol[0], rel=1e-3) and tol[0] == pytest.approx(1.24e-5, rel=0.01)


def test_zero_drift():
    scans = cadence(on=[lambda i: hit(i, -4000.0, 0.0)])
    assert n_events(find_events(scans, method='track')) == 0
    assert n_events(find_events(scans, method='track', remove_zero_drift=False)) == 1
    assert n_events(find_events(cadence(on=[signal]), method='track', zero_drift_tol=0.4)) == 0


def test_one_event_per_signal():
    # A second, weaker hit of the same signal in the first scan must not give a second event
    def sidelobe(i):
        return hit(i, -4006.0, 0.3, snr=12.0) if i == 0 else None
    ev = find_events(cadence(on=[sidelobe, signal]), method='track')
    assert n_events(ev) == 1 and ev['snr'].iloc[0] == 30.0


@pytest.mark.parametrize('tooth,drift,rejected', [(3, 0.3, True), (30, 0.3, False), (3.5, 0.3, False), (3, -0.3, False)])
def test_collapsed_off_comb(tooth, drift, rejected):
    """Comb blanking keeps one hit of a comb of 11 teeth: the signal may be on a tooth that was removed."""
    t1 = GAP_S + PATH_S / 2
    def comb(i):
        h = hit(i, -4000.0 + (0.3 - drift) * t1 - tooth * 1000.0, drift)
        return dict(h, comb_n_teeth=11, comb_spacing_hz=1000.0, comb_f_min=h['f_start'] - 0.005,
                    comb_f_max=h['f_start'] + 0.005)
    def plain(i):
        return dict(signal(i), comb_n_teeth=1, comb_spacing_hz=np.nan, comb_f_min=np.nan, comb_f_max=np.nan)
    assert n_events(find_events(cadence(on=[plain], off=[comb]), method='track')) == (0 if rejected else 1)


def test_beams():
    def beam(b, snr=30.0):
        return lambda i: dict(signal(i), beam_idx=b, snr=snr)
    # Each beam has its own OFF scans, and OFF hits of another beam do not count
    ev = find_events(cadence(on=[beam(0), beam(1)], off=[beam(1)]), method='track')
    assert n_events(ev) == 1 and ev['beam_idx'].eq(0).all()
    # beam_leakage: a source in beam 0 that leaks a tenth into beam 1 is kept in beam 0 only ...
    leak = cadence(on=[beam(0, 300.0), beam(1, 30.0)])
    assert n_events(find_events(leak, method='track')) == 2
    ev = find_events(leak, method='track', beam_leakage=0.3)
    assert n_events(ev) == 1 and ev['beam_idx'].eq(0).all()
    # ... and a signal as strong in both is interference. This also works without OFF scans.
    both = cadence(on=[beam(0), beam(1)], pattern='A')
    assert n_events(find_events(both, method='track')) == 2
    assert n_events(find_events(both, method='track', beam_leakage=0.3)) == 0


def test_pairs_match_brute_force(monkeypatch):
    """The sorted-frequency search finds the same pairs as comparing every hit, whatever the block size."""
    rng = np.random.default_rng(3)
    def crowd(i):
        return pd.DataFrame([hit(i, *r) for r in zip(rng.uniform(-3000, 0, 300), rng.choice(np.arange(-5, 6), 300) * STEP)])
    scans = cadence(pattern='AB')
    for i, s in enumerate(scans):
        s.hits = crowd(i)
    a, b = (track_module.View.from_scan(s, scans[0].tstart, F0_MHZ) for s in scans)
    tol = track_module.TrackTolerances(freq_tol_hz=14.0, drift_tol=2 * STEP, sk_tol=1.0)
    dt = b.t_mid - a.t_mid
    sigma_f = np.hypot(14.0, 0.5 * STEP * dt)
    df = b.f_mid[None] - a.f_mid[:, None] - 0.5 * (a.drift[:, None] + b.drift[None]) * dt
    expected = (df / sigma_f) ** 2 + ((b.drift[None] - a.drift[:, None]) / (2 * STEP)) ** 2 <= 1.5 ** 2
    assert expected.sum() > 50
    for max_pairs in (5_000_000, 40, 1):
        monkeypatch.setattr(track_module, '_MAX_PAIRS', max_pairs)
        i, j, _ = track_module._pairs_within(a, np.arange(len(a)), b, tol)
        assert set(zip(i, j)) == set(zip(*np.nonzero(expected)))


# ---- Data check ----------------------------------------------------------------------------

@pytest.fixture
def make_files(tmp_path):
    """Write one .h5 file per scan: noise plus tones (f_hz, drift, amplitude per time step) by scan."""
    def make(tones_of_scan, n_scans: int = 6, n_beam: int = 1, n_chan: int = 4096) -> list[str]:
        files = []
        for i in range(n_scans):
            data = np.random.default_rng(i).normal(100.0, 1.0, (N_TIME, n_beam, n_chan)).astype('float32')
            for f_hz, drift, amp, *beam in tones_of_scan(i):
                t = i * GAP_S + np.arange(N_TIME) * TSAMP
                data[np.arange(N_TIME), beam[0] if beam else 0, np.round((f_hz + drift * t) / FOFF_HZ).astype(int)] += amp
            path = tmp_path / f'scan{i}.h5'
            with h5py.File(path, 'w') as h5:
                d = h5.create_dataset('data', data=data)
                d.attrs.update({'tstart': 60000.0 + i * GAP_S / 86400.0, 'tsamp': TSAMP, 'fch1': F0_MHZ,
                                'foff': FOFF_HZ / 1e6, 'source_name': 'ON' if i % 2 == 0 else 'OFF', 'telescope_id': 6})
            files.append(str(path))
        return files
    return make


def checked(files, **kwargs):
    return check_events(find_events(cadence(on=[signal], filenames=files), method='track'),
                        cadence(on=[signal], filenames=files), **kwargs)


def test_data_check_passes_an_on_only_signal(make_files):
    ev = checked(make_files(lambda i: [(-4000.0, 0.3, 8.0)] if i % 2 == 0 else []))
    assert ev['data_check_pass'].all() and len(ev) == 3
    assert (ev['on_strength'] > 20).all() and (ev['ref_strength'] < 5).all()
    assert ev['ref_scan_idx'].isin([1, 3, 5]).all()


def test_data_check_rejects_a_signal_without_an_off_hit(make_files):
    # In scan 3 only, and at an S/N of about 8, below the usual search threshold
    files = make_files(lambda i: [(-4000.0, 0.3, 4.0)] if i % 2 == 0 else [(-4000.0, 0.3, 2.5)] if i == 3 else [])
    ev = checked(files)
    assert not ev['data_check_pass'].any() and ev['ref_scan_idx'].eq(3).all()
    assert checked(files, max_ratio=0.9)['data_check_pass'].all()      # allowed for a source that leaks


def test_data_check_keeps_a_signal_that_crosses_interference(make_files):
    # Much stronger than the signal, but on its path for only a few time steps of scan 1
    t1 = GAP_S + PATH_S / 2
    def tones(i):
        return [(-4000.0 + 0.9 * t1, -0.6, 100.0)] + ([(-4000.0, 0.3, 8.0)] if i % 2 == 0 else [])
    assert checked(make_files(tones))['data_check_pass'].all()


def test_data_check_follows_a_curved_path(make_files):
    accel = 1e-4
    def curved(i):
        return hit(i, -4000.0, 0.3, accel=accel)
    def tones(i):      # straight within each scan, which starts on the curve
        h = curved(i)
        return [((h['f_start'] - F0_MHZ) * 1e6 - h['drift_rate'] * i * GAP_S, h['drift_rate'], 8.0)]
    scans = cadence(on=[curved], filenames=make_files(tones))
    ev = find_events(scans, method='track', accel_tol=accel)
    assert n_events(ev) == 1
    out = check_events(ev, scans)
    # The signal is in the OFF scans as well: all of its strength is found between the ON scans
    assert not out['data_check_pass'].any() and out['ref_strength'].iloc[0] > 0.8 * out['on_strength'].median()


def test_data_check_other_beams(make_files):
    def tones(i):
        return [(-4000.0, 0.3, 8.0, 0), (-4000.0, 0.3, 8.0, 1)] if i == 0 else []
    files = make_files(tones, n_scans=1, n_beam=2)
    scans = cadence(on=[lambda i: dict(signal(i), beam_idx=0)], pattern='A', filenames=files)
    ev = find_events(scans, method='track')
    alone = check_events(ev, scans)
    assert alone['data_check_pass'].all() and np.isnan(alone['ref_strength']).all()      # nothing to compare with
    both = check_events(ev, scans, other_beams=True)
    assert not both['data_check_pass'].any() and both['ref_beam_idx'].eq(1).all()
    # A search that compares beams checks their data as well
    passed, rejected = search_events(scans, method='track', method_kwargs={'beam_leakage': 0.3})
    assert n_events(passed) == 0 and n_events(rejected) == 1


def test_data_check_at_the_band_edge_and_without_noise(make_files):
    files = make_files(lambda i: [])
    scans = cadence(on=[lambda i: hit(i, 3000.0, -0.3)], filenames=files)    # above the top of the band
    out = check_events(find_events(scans, method='track'), scans)
    assert len(out) == 3 and out['data_check_pass'].all() and out['on_strength'].isna().all()
    with h5py.File(files[1], 'a') as h5:
        h5['data'][:] = 0.0
    assert checked(files)['data_check_pass'].all()


def test_search_events_defaults(make_files):
    files = make_files(lambda i: [(-4000.0, 0.3, 8.0)])       # in every scan, but hits only in the ON scans
    scans = cadence(on=[signal], filenames=files)
    passed, rejected = search_events(scans, method='track')
    assert n_events(passed) == 0 and n_events(rejected) == 1
    assert n_events(search_events(scans, method='track', data_check=False)[0]) == 1
    assert n_events(search_events(scans, method='track', data_check={'max_ratio': 2.0})[0]) == 1
    # Off by default for the other methods, and available to them
    assert n_events(search_events(scans, method='seticore')[0]) == 1
    assert n_events(search_events(scans, method='seticore', data_check=True)[0]) == 0

    res = CadenceResult(events=pd.DataFrame(), scans=scans)
    assert len(res.find_events(method='track')) == 0 and n_events(res.rejected_events) == 1
    assert n_events(res.find_events(method='track', data_check=False)) == 1 and len(res.rejected_events) == 0


def test_event_ids_count_from_zero(make_files):
    def other(i):
        return hit(i, -7000.0, 0.3)
    files = make_files(lambda i: [(-7000.0, 0.3, 8.0)] + ([(-4000.0, 0.3, 8.0)] if i % 2 == 0 else []))
    passed, rejected = search_events(cadence(on=[signal, other], filenames=files), method='track')
    assert list(passed['event_id']) == [0, 0, 0] and list(rejected['event_id']) == [0, 0, 0]
    assert abs(passed['f_start'].iloc[0] - F0_MHZ) * 1e6 < 4100 < abs(rejected['f_start'].iloc[0] - F0_MHZ) * 1e6


def test_missing_data_files():
    scans = cadence(on=[signal])
    assert n_events(search_events(scans, method='track')[0]) == 1         # warns, and keeps the events
    with pytest.raises(FileNotFoundError):
        search_events(scans, method='track', data_check=True)


def test_data_dir(make_files, tmp_path):
    make_files(lambda i: [(-4000.0, 0.3, 8.0)])
    scans = cadence(on=[signal], filenames=[f'/moved/scan{i}.h5' for i in range(6)])
    assert n_events(search_events(scans, method='track', data_dir=tmp_path)[1]) == 1


def test_command_line_options():
    from hyperseti.cli.findET import build_parser
    p = build_parser()
    args = p.parse_args(['a.h5', '--cadence', 'A', '--cadence-method', 'track', '--rejected-out', 'r.csv'])
    assert args.cadence_method == 'track' and args.data_check is None and args.rejected_out == 'r.csv'
    assert p.parse_args(['a.h5', '--no-data-check']).data_check is False
