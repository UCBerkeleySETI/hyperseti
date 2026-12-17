""" Tests for HDBSCAN cadence RFI filtering, midpoint matching, combs, and property clustering """
import numpy as np
import pandas as pd
import pytest

from hyperseti.cadence import (
    Scan,
    HDBSCANEventSearch,
    find_events,
    get_event_search,
    parse_cadence,
    midpoint_frequency_diff,
    find_frequency_combs,
)
from hyperseti.cadence_cluster import pairwise_track_distance

DF = 2.79       # Hz
DT = 18.0       # s
N_TIME = 16     # scan duration = 288 s


def _scan(rows, t_offset_s, is_on, foff_hz=DF, fch1=1000.0, extra_cols=None):
    cols = ['f_start', 'drift_rate', 'snr'] + (extra_cols or [])
    df = pd.DataFrame(rows, columns=cols)
    return Scan(
        hits=df,
        tstart=60000.0 + t_offset_s / 86400.0,
        tsamp=DT,
        n_time=N_TIME,
        fch1=fch1,
        foff=foff_hz / 1e6,
        n_chan=2**20,
        is_on=is_on,
        source='ON_SRC' if is_on else 'OFF_SRC',
        filename=f"scan_{int(t_offset_s)}.h5",
    )


def _drift_f(f0_mhz, drift_hz_s, t_s):
    return f0_mhz + drift_hz_s * t_s / 1e6


def _accel_f_and_drift(f0_mhz, d0_hz_s, accel_hz_s2, t_start_s, dur_s):
    """ Frequency at scan start and effective linear drift over [t_start, t_start + dur] """
    f_start = f0_mhz + (d0_hz_s * t_start_s + 0.5 * accel_hz_s2 * t_start_s**2) / 1e6
    drift_eff = d0_hz_s + accel_hz_s2 * (t_start_s + 0.5 * dur_s)
    return f_start, drift_eff


# --- midpoint frequency comparison ----------------------------------------------

def test_midpoint_frequency_diff_constant_and_accelerating():
    # Constant drift: exact 0 discrepancy at midpoint (within float64 ULP at GHz frequencies)
    f0, d, t1, t2 = 1420.5, -0.35, 100.0, 700.0
    f1 = _drift_f(f0, d, t1)
    f2 = _drift_f(f0, d, t2)
    assert np.isclose(midpoint_frequency_diff(f1, d, t1, f2, d, t2), 0.0, atol=1e-6)

    # Constant acceleration: exact 0 discrepancy at midpoint when using instantaneous midpoint drifts
    accel = 0.002  # Hz/s^2
    d0 = 0.1
    f1_a = f0 + (d0 * t1 + 0.5 * accel * t1**2) / 1e6
    f2_a = f0 + (d0 * t2 + 0.5 * accel * t2**2) / 1e6
    d1_a = d0 + accel * t1
    d2_a = d0 + accel * t2
    assert np.isclose(midpoint_frequency_diff(f1_a, d1_a, t1, f2_a, d2_a, t2), 0.0, atol=1e-6)

    # Symmetry in magnitude and same-time limit
    d12 = midpoint_frequency_diff(f1, d, t1, f2 + 5e-6, d + 0.01, t2)
    d21 = midpoint_frequency_diff(f2 + 5e-6, d + 0.01, t2, f1, d, t1)
    assert np.isclose(d12, -d21, atol=1e-6)
    assert np.isclose(midpoint_frequency_diff(1000.0, 0.5, 50.0, 1000.0001, -0.2, 50.0), 100.0, atol=1e-6)

    # Vectorized inputs
    arr = midpoint_frequency_diff(np.array([f1, f1]), np.array([d, d]), np.array([t1, t1]),
                                  np.array([f2, f2 + 10e-6]), np.array([d, d]), np.array([t2, t2]))
    assert arr.shape == (2,)
    assert np.allclose(arr, [0.0, 10.0], atol=1e-6)


# --- basic cadence & track clustering -------------------------------------------

def test_hdbscan_basic_event_off_veto_and_zero_drift():
    f0, drift = 1000.5, 0.25
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)

    # Clean ON-only signal
    scans = [_scan([[_drift_f(f0, drift, t), drift, 30.0]] if is_on else [], t, is_on)
             for t, is_on in zip(times, on)]
    ev = find_events(scans, method='hdbscan')
    assert ev['event_id'].nunique() == 1
    assert sorted(ev['scan_idx']) == [0, 2, 4]

    # OFF hit on same drift track vetoes it
    scans_off = list(scans)
    scans_off[3] = _scan([[_drift_f(f0, drift, 900), drift, 12.0]], 900, False)
    assert len(find_events(scans_off, method='hdbscan')) == 0
    labeled = get_event_search('hdbscan').label_hits(scans_off)
    assert set(labeled.loc[labeled['is_on'], 'rfi_reason']) == {'off_match'}

    # snr_off threshold ignores weak OFF hit
    ev_snr = find_events(scans_off, method='hdbscan', snr_off=15.0)
    assert ev_snr['event_id'].nunique() == 1

    # Zero-drift hits are flagged as zero_drift and not returned as events
    scans_zd = [_scan([[f0, 0.0, 30.0]] if is_on else [], t, is_on) for t, is_on in zip(times, on)]
    assert len(find_events(scans_zd, method='hdbscan')) == 0
    lbl_zd = get_event_search('hdbscan').label_hits(scans_zd)
    assert set(lbl_zd['rfi_reason']) == {'zero_drift'}


def test_hdbscan_crossing_off_track_does_not_false_veto():
    """ An OFF RFI signal crossing the ON signal's frequency range at a different drift rate
    vetoes SeticoreEventSearch (frequency-box overlap) but is separated by HDBSCAN.
    """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)

    f_on0, d_on = 1000.5, 0.40
    # Crossing track meets ON frequency around t=600 s with opposite drift rate
    d_off = -0.45
    f_meet = _drift_f(f_on0, d_on, 600)
    f_off0 = f_meet - d_off * 600 / 1e6

    scans = []
    for t, is_on in zip(times, on):
        if is_on:
            scans.append(_scan([[_drift_f(f_on0, d_on, t), d_on, 35.0]], t, True))
        else:
            scans.append(_scan([[_drift_f(f_off0, d_off, t), d_off, 25.0]], t, False))

    assert len(find_events(scans, method='seticore')) == 0
    ev = find_events(scans, method='hdbscan', drift_tol=0.05)
    assert ev['event_id'].nunique() == 1
    assert sorted(ev['scan_idx']) == [0, 2, 4]


def test_hdbscan_accelerating_signal_and_drift_jitter():
    """ Accelerating spacecraft-like signal and noisy drift rates match via midpoint allowance """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    dur = N_TIME * DT

    f0, d0, accel = 1000.5, 0.20, 0.00025  # +0.375 Hz/s shift over 1500 s
    scans = []
    for t, is_on in zip(times, on):
        if is_on:
            f_s, d_eff = _accel_f_and_drift(f0, d0, accel, t, dur)
            scans.append(_scan([[f_s, d_eff, 40.0]], t, True))
        else:
            scans.append(_scan([], t, False))

    # Seticore with default drift_tol=0 misses accelerating track
    assert len(find_events(scans, method='seticore')) == 0
    # HDBSCAN with accel_tol recovers it cleanly via midpoint comparison
    ev = find_events(scans, method='hdbscan', freq_tol_hz=25.0, drift_tol=0.03, accel_tol=0.0004)
    assert ev['event_id'].nunique() == 1

    # Drift-rate measurement jitter across ON scans
    rng = np.random.default_rng(42)
    scans_jit = []
    for t, is_on in zip(times, on):
        if is_on:
            d_jit = 0.25 + rng.uniform(-0.02, 0.02)
            scans_jit.append(_scan([[_drift_f(1000.8, 0.25, t), d_jit, 30.0]], t, True))
        else:
            scans_jit.append(_scan([], t, False))
    ev_jit = find_events(scans_jit, method='hdbscan', freq_tol_hz=25.0, drift_tol=0.04)
    assert ev_jit['event_id'].nunique() == 1


def test_hdbscan_single_cluster_plus_far_off_outlier():
    """ allow_single_cluster=True must NOT glue a distant OFF outlier onto a tight ON cluster """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    scans = []
    for t, is_on in zip(times, on):
        if is_on:
            scans.append(_scan([[_drift_f(1000.5, 0.30, t), 0.30, 30.0]], t, True))
        elif t == 900:
            # Far away in frequency (500 Hz away) and drift rate
            scans.append(_scan([[_drift_f(1000.5, 0.30, t) + 500e-6, 0.90, 25.0]], t, False))
        else:
            scans.append(_scan([], t, False))

    ev = find_events(scans, method='hdbscan', freq_tol_hz=25.0, drift_tol=0.05, max_distance=2.0)
    assert ev['event_id'].nunique() == 1


# --- signal properties (ddsk / hit_sk / extra_features) -------------------------

def test_hdbscan_ddsk_separates_bursty_off_but_keeps_steady_off_veto():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    f0, drift = 1000.5, 0.25

    # Bursty OFF hit (ddsk=20) near steady ON track (ddsk=0.4) -> separated by ddsk_tol
    scans_bursty = []
    for t, is_on in zip(times, on):
        if is_on:
            scans_bursty.append(_scan([[_drift_f(f0, drift, t), drift, 35.0, 0.4]], t, True, extra_cols=['ddsk']))
        elif t == 900:
            scans_bursty.append(_scan([[_drift_f(f0, drift, t), drift, 20.0, 20.0]], t, False, extra_cols=['ddsk']))
        else:
            scans_bursty.append(_scan([], t, False, extra_cols=['ddsk']))

    ev = find_events(scans_bursty, method='hdbscan', ddsk_tol=0.5)
    assert ev['event_id'].nunique() == 1

    # Steady sidelobe OFF hit (ddsk=0.9) has log1p diff ~0.30 < ddsk_tol=0.75 -> still vetoes ON track
    scans_sidelobe = list(scans_bursty)
    scans_sidelobe[3] = _scan([[_drift_f(f0, drift, 900), drift, 15.0, 0.9]], 900, False, extra_cols=['ddsk'])
    assert len(find_events(scans_sidelobe, method='hdbscan', ddsk_tol=0.75)) == 0


def test_hdbscan_hit_sk_fallback_and_nan_handling():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    # Use hit_sk instead of ddsk, with one NaN entry
    scans = []
    for idx, (t, is_on) in enumerate(zip(times, on)):
        if is_on:
            sk_val = np.nan if idx == 2 else 0.5
            scans.append(_scan([[_drift_f(1000.5, 0.25, t), 0.25, 30.0, sk_val]], t, True, extra_cols=['hit_sk']))
        else:
            scans.append(_scan([], t, False, extra_cols=['hit_sk']))

    ev = find_events(scans, method='hdbscan')
    assert ev['event_id'].nunique() == 1


def test_hdbscan_extra_features_separation():
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    f0, drift = 1000.5, 0.20

    scans = []
    for t, is_on in zip(times, on):
        if is_on:
            scans.append(_scan([[_drift_f(f0, drift, t), drift, 30.0, 10.0]], t, True, extra_cols=['signal_extent']))
        elif t == 900:
            # Broadband RFI at same freq/drift but huge signal_extent
            scans.append(_scan([[_drift_f(f0, drift, t), drift, 30.0, 1000.0]], t, False, extra_cols=['signal_extent']))
        else:
            scans.append(_scan([], t, False, extra_cols=['signal_extent']))

    ev = find_events(scans, method='hdbscan', extra_features={'signal_extent': 50.0})
    assert ev['event_id'].nunique() == 1


# --- frequency combs ------------------------------------------------------------

def test_hdbscan_comb_drifting_100hz_vetoes_on_only_tooth():
    """ 5-tooth drifting comb spaced 100 Hz apart: 4 teeth in OFF, 1 tooth ON-only -> vetoed;
    an off-lattice ON-only signal survives.
    """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    drift = 0.35
    f_base = 1000.5
    off_teeth = [0, 1, 3, 4]   # 0, 100, 300, 400 Hz
    on_tooth = 2                 # 200 Hz (ON-only)
    off_lattice_hz = 637.0       # Not a multiple of 100 Hz

    scans = []
    drift_sig = -0.20
    for t, is_on in zip(times, on):
        rows = []
        if is_on:
            rows.append([_drift_f(f_base + on_tooth * 100.0 / 1e6, drift, t), drift, 40.0, 1.0])
            rows.append([_drift_f(f_base + off_lattice_hz / 1e6, drift_sig, t), drift_sig, 32.0, 0.5])
        else:
            for k in off_teeth:
                rows.append([_drift_f(f_base + k * 100.0 / 1e6, drift, t), drift, 25.0, 1.0])
        scans.append(_scan(rows, t, is_on, extra_cols=['ddsk']))

    search = HDBSCANEventSearch(freq_tol_hz=20.0, drift_tol=0.05, comb_tol_hz=8.0)
    labeled = search.label_hits(scans)
    ev = search.find_events(scans)

    assert ev['event_id'].nunique() == 1
    assert np.isclose(ev['f_start'].iloc[0], f_base + off_lattice_hz / 1e6, atol=1e-6)

    # Check the 200 Hz ON-only tooth was flagged as comb_rfi with spacing ~100 Hz
    comb_on = labeled[labeled['is_on'] & (labeled['rfi_reason'] == 'comb_rfi')]
    assert len(comb_on) == 3
    assert np.allclose(comb_on['comb_spacing_hz'], 100.0, atol=1.0)


def test_hdbscan_comb_with_missing_tooth():
    """ Comb with teeth at [0, 100, 300, 400] Hz (missing k=2) still finds spacing ~100 Hz """
    f_mid = np.array([0.0, 100.0, 300.0, 400.0])
    t_mid = np.array([150.0, 450.0, 750.0, 1050.0])
    drift = np.full(4, 0.15)
    f_obs = f_mid + drift * (t_mid - 150.0)
    has_off = np.array([True, False, True, True])

    res = find_frequency_combs(f_obs, t_mid, drift, has_off, min_spacing_hz=20.0, tol_hz=5.0, max_gap=3)
    assert np.all(res['comb_id'] == 0)
    assert np.allclose(res['comb_spacing_hz'], 100.0, atol=0.5)
    assert res['comb_has_off'].all()


def test_hdbscan_on_only_voyager_comb_preserved_unless_max_size_set():
    """ ON-only 3-tooth comb (carrier + sidebands) is annotated but NOT vetoed by default """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    drift = -0.36
    f_carrier = 8419.54
    offsets_hz = [-22500.0, 0.0, 22500.0]

    scans = []
    for t, is_on in zip(times, on):
        rows = []
        if is_on:
            for off_hz in offsets_hz:
                rows.append([_drift_f(f_carrier + off_hz / 1e6, drift, t), drift, 100.0 if off_hz == 0 else 25.0, 0.6])
        scans.append(_scan(rows, t, is_on, fch1=8419.0, extra_cols=['ddsk']))

    ev_keep = find_events(scans, method='hdbscan', comb_max_spacing_hz=50000.0)
    assert ev_keep['event_id'].nunique() == 3
    assert (ev_keep['comb_id'] >= 0).all()
    assert np.allclose(ev_keep['comb_spacing_hz'], 22500.0, atol=1.0)

    # Vetoed when max_on_only_comb_size=3
    ev_veto = find_events(scans, method='hdbscan', comb_max_spacing_hz=50000.0, max_on_only_comb_size=3)
    assert len(ev_veto) == 0


# --- non-local property clustering ----------------------------------------------

def test_hdbscan_nonlocal_property_clustering():
    """ OFF hits and an ON track at irregular frequencies sharing (drift_rate, ddsk)
    cluster in property space and veto the ON track; a different-ddsk ON track survives.
    """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)

    # Three OFF-only tracks at irregular frequencies, all with drift=0.42, ddsk=12.0
    off_rfi_freqs = [1000.11, 1000.29, 1000.83]
    off_rfi_drifts = [0.42, 0.425, 0.415]
    # One ON-only bursty RFI track sharing (drift ~ 0.42, ddsk = 12.0) at an irregular freq
    on_bursty_f = 1001.47
    # One ON-only steady narrowband signal with same drift (0.42) but ddsk = 0.4
    on_steady_f = 1002.15

    scans = []
    for t, is_on in zip(times, on):
        rows = []
        if is_on:
            rows.append([_drift_f(on_bursty_f, 0.42, t), 0.42, 30.0, 12.0])
            rows.append([_drift_f(on_steady_f, 0.42, t), 0.42, 30.0, 0.4])
        else:
            for ff, dd in zip(off_rfi_freqs, off_rfi_drifts):
                rows.append([_drift_f(ff, dd, t), dd, 20.0, 12.0])
        scans.append(_scan(rows, t, is_on, extra_cols=['ddsk']))

    search = HDBSCANEventSearch(drift_tol=0.05, ddsk_tol=0.75, property_min_cluster_size=3, property_min_off_tracks=2)
    labeled = search.label_hits(scans)
    ev = search.find_events(scans)

    assert ev['event_id'].nunique() == 1
    assert np.isclose(ev['f_start'].iloc[0], on_steady_f, atol=1e-6)

    bursty_on = labeled[labeled['is_on'] & (labeled['ddsk'] == 12.0)]
    assert (bursty_on['rfi_reason'] == 'property_rfi').all()


# --- edge cases & invariants ----------------------------------------------------

def test_hdbscan_edge_cases():
    # Negative foff, scan 0 is OFF (BACADA), partial cadence (min_on_scans=2), multiple hits per ON scan
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('BACADA', 6)   # B is first letter -> False? Wait: parse_cadence('BACADA') treats B as ON!
    # Explicitly construct OFF-first flags: OFF, ON, OFF, ON, OFF, ON
    flags = [False, True, False, True, False, True]
    f0, drift = 1420.5, -0.30

    scans = []
    for i, (t, is_on) in enumerate(zip(times, flags)):
        rows = []
        if is_on and i in (1, 3):  # Only present in 2 of 3 ON scans
            rows.append([_drift_f(f0, drift, t), drift, 45.0])
            if i == 1:
                # Weaker duplicate hit nearby in same ON scan
                rows.append([_drift_f(f0, drift, t) + 2e-6, drift + 0.005, 18.0])
        scans.append(_scan(rows, t, is_on, foff_hz=-2.79, fch1=1421.0))

    # Default min_on_scans=3 finds 0 events
    assert len(find_events(scans, method='hdbscan')) == 0

    # min_on_scans=2 recovers it and picks highest SNR hit per ON scan
    ev = find_events(scans, method='hdbscan', min_on_scans=2)
    assert ev['event_id'].nunique() == 1
    assert len(ev) == 2
    assert ev.loc[ev['scan_idx'] == 1, 'snr'].iloc[0] == 45.0

    # Empty scans and 1-hit scan
    assert len(find_events([], method='hdbscan')) == 0
    assert len(find_events([_scan([], 0, True), _scan([], 300, False)], method='hdbscan')) == 0
    assert len(find_events([_scan([[1000.5, 0.2, 20.0]], 0, True), _scan([], 300, False)], method='hdbscan')) == 1

    # Symmetry of pairwise_track_distance
    D = pairwise_track_distance(
        np.array([0.0, 5.0, 100.0]),
        np.array([0.0, 600.0, 300.0]),
        np.array([0.2, 0.21, -0.4]),
        freq_tol_hz=20.0,
        drift_tol=0.05,
        feature_arrays=[np.array([0.5, np.nan, 2.0])],
        feature_scales=[0.75],
    )
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0.0)


# --- pre-HDBSCAN candidate filtering ------------------------------------------

def test_hdbscan_prefilter_reduces_candidates():
    """ Pre-filter prunes zero-drift, incomplete ONs, OFF-only noise, and persistent ON+OFF RFI """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)

    rows_by_scan = [[] for _ in range(6)]
    # 1. 100 zero-drift hits spread across scans (50 ON, 50 OFF)
    for k in range(100):
        sc_idx = k % 6
        rows_by_scan[sc_idx].append([1000.0 + 0.01 * k, 0.0, 25.0, 0.5])

    # 2. 100 single-scan drifting ON hits (incomplete cadence)
    for k in range(100):
        sc_idx = [0, 2, 4][k % 3]
        rows_by_scan[sc_idx].append([1002.0 + 0.01 * k, 0.15, 22.0, 0.5])

    # 3. 100 OFF-only hits at unrelated frequencies/drifts
    for k in range(100):
        sc_idx = [1, 3, 5][k % 3]
        rows_by_scan[sc_idx].append([1004.0 + 0.01 * k, -0.35, 20.0, 0.5])

    # 4. 50 persistent ON+OFF RFI tracks (present in all 6 scans -> 150 ON + 150 OFF hits)
    for k in range(50):
        f_rfi = 1006.0 + 0.02 * k
        for sc_idx, t in enumerate(times):
            rows_by_scan[sc_idx].append([_drift_f(f_rfi, 0.25, t), 0.25, 30.0, 1.0])

    # 5. 1 genuine ON-only drifting event (3 hits)
    f_sig, d_sig = 1009.5, -0.28
    for sc_idx, (t, is_on) in enumerate(zip(times, on)):
        if is_on:
            rows_by_scan[sc_idx].append([_drift_f(f_sig, d_sig, t), d_sig, 45.0, 0.4])

    scans = [_scan(rows_by_scan[i], times[i], on[i], extra_cols=['ddsk']) for i in range(6)]
    search = HDBSCANEventSearch(drift_tol=0.05)
    labeled = search.label_hits(scans)
    ev = search.find_events(scans)

    assert ev['event_id'].nunique() == 1
    assert np.isclose(ev['f_start'].iloc[0], f_sig, atol=1e-6)
    stats = search.last_prefilter_stats_
    assert stats['n_total'] == 603
    assert stats['n_zero_drift'] == 50
    assert stats['n_incomplete_on'] == 100
    assert stats['n_pre_off_veto'] == 150
    assert stats['n_cand_on'] == 3
    assert stats['n_to_hdbscan'] == 3
    assert int(labeled['prefilter_pass'].sum()) == 3


def test_hdbscan_prefilter_matches_unfiltered():
    """ prefilter=True and prefilter=False produce identical events on complex cadences """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)

    # Crossing OFF track + clean ON event + 100 Hz OFF-contaminated comb + 3-tooth ON comb + property RFI
    f_clean, d_clean = 1000.5, -0.15
    d_cross = 0.55
    f_cross0 = _drift_f(f_clean, d_clean, 600) - d_cross * 600 / 1e6

    scans = []
    for t, is_on in zip(times, on):
        rows = []
        if is_on:
            # Clean ON event (crossed by OFF track)
            rows.append([_drift_f(f_clean, d_clean, t), d_clean, 35.0, 0.4])
            # ON-only tooth of 100 Hz comb
            rows.append([_drift_f(1002.0 + 200e-6, 0.35, t), 0.35, 38.0, 1.0])
            # 3-tooth ON-only Voyager-style comb (should survive)
            for off_hz in (-22500.0, 0.0, 22500.0):
                rows.append([_drift_f(1005.0 + off_hz / 1e6, -0.36, t), -0.36, 40.0, 0.5])
            # Bursty ON RFI sharing (drift=0.60, ddsk=12.0) with OFF tracks
            rows.append([_drift_f(1008.2, 0.60, t), 0.60, 28.0, 12.0])
        else:
            # Crossing OFF hit
            rows.append([_drift_f(f_cross0, d_cross, t), d_cross, 25.0, 0.4])
            # 4 OFF teeth of 100 Hz comb
            for k in (0, 1, 3, 4):
                rows.append([_drift_f(1002.0 + k * 100e-6, 0.35, t), 0.35, 25.0, 1.0])
            # 3 OFF property-RFI tracks at irregular frequencies
            for f_off in (1007.1, 1007.43, 1007.91):
                rows.append([_drift_f(f_off, 0.60, t), 0.60, 20.0, 12.0])
        scans.append(_scan(rows, t, is_on, extra_cols=['ddsk']))

    ev_pre = find_events(scans, method='hdbscan', drift_tol=0.05, comb_tol_hz=8.0,
                         comb_max_spacing_hz=50000.0, prefilter=True)
    ev_full = find_events(scans, method='hdbscan', drift_tol=0.05, comb_tol_hz=8.0,
                          comb_max_spacing_hz=50000.0, prefilter=False)

    assert ev_pre['event_id'].nunique() == 4
    assert ev_full['event_id'].nunique() == 4
    cols = ['event_id', 'scan_idx', 'f_start', 'drift_rate']
    pd.testing.assert_frame_equal(ev_pre[cols], ev_full[cols])


def test_hdbscan_prefilter_zero_candidates_skips_hdbscan():
    """ When prefilter eliminates all ON candidates, HDBSCAN is skipped and RFI reasons stay accurate """
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)

    scans = []
    for i, (t, is_on) in enumerate(zip(times, on)):
        rows = []
        if is_on:
            rows.append([1000.1, 0.0, 25.0])                        # zero drift
            if i == 0:
                rows.append([1000.5, 0.25, 25.0])                   # single-scan incomplete ON
            rows.append([_drift_f(1001.0, 0.30, t), 0.30, 30.0])    # persistent ON+OFF RFI
        else:
            rows.append([_drift_f(1001.0, 0.30, t), 0.30, 25.0])    # OFF match
        scans.append(_scan(rows, t, is_on))

    search = HDBSCANEventSearch(drift_tol=0.05)
    labeled = search.label_hits(scans)
    ev = search.find_events(scans)

    assert len(ev) == 0
    assert search.last_prefilter_stats_['n_to_hdbscan'] == 0
    assert not labeled['prefilter_pass'].any()
    assert set(labeled.loc[~labeled['is_on'], 'rfi_reason']) == {'off_scan'}
    assert set(labeled.loc[labeled['is_on'] & (labeled['drift_rate'] == 0.0), 'rfi_reason']) == {'zero_drift'}
    assert set(labeled.loc[labeled['is_on'] & (labeled['f_start'] > 1000.9), 'rfi_reason']) == {'off_match'}
