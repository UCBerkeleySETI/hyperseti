"""Tests for Stage 1 frequency-comb iterative blanking (hyperseti.processing.hitsearch.comb and GulpPipeline)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.processing.hitsearch import COMB_COLUMNS, detect_comb_period, harvest_comb_teeth, init_comb_columns
from hyperseti.processing.hitsearch.comb import (
    _is_same_comb,
    coherent_group_labels,
    coherent_group_mask,
    local_lattice_mask,
    temporal_pack_gate,
)
from hyperseti.config import merge_config, resolve_config
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.io.hit_db import HitDatabase


# ---------------------------------------------------------------- CPU unit tests


def test_detect_comb_period_periodic_and_subharmonic():
    rng = np.random.default_rng(7)
    n_chan = 65536
    df_hz = 2.7939677238464355
    period_ch = 1000.0 / df_hz  # ~357.914 ch
    row = rng.normal(0.0, 1.0, size=n_chan).astype(np.float32)

    # Inject 1 kHz comb with alternating slightly stronger even teeth (tests sub-harmonic check!)
    k = 0
    while True:
        c = int(round(500 + k * period_ch))
        if c >= n_chan - 500:
            break
        amp = 80.0 if (k % 2 == 0) else 55.0
        row[c - 2:c + 3] += amp
        k += 1

    per = detect_comb_period(row, df_hz)
    assert per['is_periodic'] is True
    assert abs(per['fund_hz'] - 1000.0) < 3.0
    assert per['acf_r'] > 0.4
    assert per['contrast'] > 0.25
    assert per['h_count'] >= 3


def test_detect_comb_period_rejects_noise_single_tone_and_sparse_sidebands():
    rng = np.random.default_rng(11)
    n_chan = 65536
    df_hz = 2.7939677238464355

    # Pure noise
    noise = rng.normal(0.0, 1.0, size=n_chan).astype(np.float32)
    assert detect_comb_period(noise, df_hz)['is_periodic'] is False

    # Single bright CW tone
    single = noise.copy()
    single[30000:30005] += 500.0
    assert detect_comb_period(single, df_hz)['is_periodic'] is False

    # Sparse Voyager-like carrier + two symmetric sidebands (±22.5 kHz)
    voy = noise.copy()
    voy[32000:32005] += 800.0
    off = int(round(22500.0 / df_hz))
    voy[32000 - off - 10:32000 - off + 10] += 100.0
    voy[32000 + off - 10:32000 + off + 10] += 100.0
    assert detect_comb_period(voy, df_hz)['is_periodic'] is False


def test_local_lattice_mask_zero_phase_walk_and_off_lattice_protection():
    # Fractional period over 260,000 channels (~7,260 teeth): global modulo with 0.01 ch error would drift out of phase,
    # while local_lattice_mask keeps 100% of teeth and rejects an isolated off-lattice ETI signal!
    period = 35.7913
    teeth_a = np.round(np.arange(100, 260000, period)).astype(np.int64)
    # Second phase-offset sub-comb at +12 channels
    teeth_b = np.round(np.arange(112, 260000, period)).astype(np.int64)
    # Off-lattice isolated ETI signal placed halfway between sub-combs at ~130000
    eti_ch = int(round(100 + 3630 * period + 24.0))
    pks = np.sort(np.concatenate([teeth_a, teeth_b, [eti_ch]]))

    # Pass slightly imperfect period estimate (+0.02 ch error) to test zero phase walk!
    mask = local_lattice_mask(pks, period + 0.02, tol=3.0, min_matches=2)
    eti_pos = int(np.searchsorted(pks, eti_ch))
    assert mask[eti_pos] is np.bool_(False)
    # Every comb tooth away from array boundaries is captured
    comb_only = np.delete(mask, eti_pos)
    assert comb_only.mean() > 0.995


def test_temporal_pack_gate_exempts_steady_cw_and_skips_steady_packs():
    rng = np.random.default_rng(42)
    n_time, n_chan = 16, 8192
    n_acc = 102
    p_sys = np.sqrt(float(n_acc))

    # Build a bursty non-periodic dense pack (40 teeth bursting together + 20 independent bursty calls)
    # plus 5 steady CW signals at the exact same drift rate!
    pack_chs = np.sort(rng.choice(np.arange(100, n_chan - 100, 30), size=65, replace=False))
    burst_a = pack_chs[:40]
    burst_b = pack_chs[40:60]
    steady_eti = pack_chs[60:]

    raw = rng.gamma(shape=n_acc, scale=p_sys / n_acc, size=(n_time, 1, n_chan)).astype(np.float64)
    # Shared sidelobe burst profile (active strongly in first 5 integrations)
    prof_a = np.array([4.0, 3.5, 2.5, 1.5, 0.8] + [0.0] * 11)
    for c in burst_a:
        raw[:, 0, c] = rng.gamma(shape=n_acc, scale=(p_sys + 8.0 * prof_a) / n_acc)
    # Independent bursty user calls (different time slots -> high SK, low correlation with prof_a)
    for i, c in enumerate(burst_b):
        prof_i = np.zeros(n_time)
        prof_i[(6 + (i % 8)):(9 + (i % 8))] = 4.5
        raw[:, 0, c] = rng.gamma(shape=n_acc, scale=(p_sys + 8.0 * prof_i) / n_acc)
    # Steady CW ETI signals (SNR ~ 40 -> mean excess ~ 10 per timestep)
    for c in steady_eti:
        raw[:, 0, c] = rng.gamma(shape=n_acc, scale=(p_sys + 10.0) / n_acc)

    norm = (raw - p_sys).astype(np.float32)
    md = {
        'frequency_start': 1550.0 * u.MHz,
        'frequency_step': -2.7939677238464355 * u.Hz,
        'time_start': Time(60000.0, format='mjd'),
        'time_step': 18.253611008 * u.s,
        'dims': ('time', 'beam_id', 'frequency'),
    }
    da = from_metadata(norm, md)
    da.attrs['preprocess'] = {
        'level': np.full((1, n_chan), p_sys, dtype=np.float32),
        'scale': np.ones((1, n_chan), dtype=np.float32),
        'time_offset': np.zeros((1, n_time), dtype=np.float32),
    }

    row_snrs = norm[:, 0, pack_chs].sum(axis=0) / np.sqrt(n_time)
    member, pack_tcorr, pack_med_sk = temporal_pack_gate(
        da, dr_hz_s=0.0, pks=pack_chs, row_snrs=row_snrs, beam_idx=0,
        z_thresh=3.0, sk_thresh=4.0, min_pack_sk=6.0,
    )
    assert pack_med_sk > 10.0
    assert pack_tcorr > 0.4
    # Almost all bursty RFI teeth (both group A and independent group B!) are caught
    assert member[:60].mean() >= 0.95
    # Steady CW ETI signals are exempted!
    assert member[60:].sum() == 0

    # Now test a steady non-periodic pack (low SK): gate must return all False!
    raw_steady = rng.gamma(shape=n_acc, scale=p_sys / n_acc, size=(n_time, 1, n_chan)).astype(np.float64)
    for c in pack_chs:
        raw_steady[:, 0, c] = rng.gamma(shape=n_acc, scale=(p_sys + 10.0) / n_acc)
    da_steady = from_metadata((raw_steady - p_sys).astype(np.float32), md)
    da_steady.attrs['preprocess'] = da.attrs['preprocess']
    snrs_s = da_steady.data[:, 0, pack_chs].sum(axis=0) / np.sqrt(n_time)
    member_s, _, med_sk_s = temporal_pack_gate(da_steady, 0.0, pack_chs, snrs_s, beam_idx=0)
    assert med_sk_s < 3.0
    assert not member_s.any()


def test_comb_config_validation_and_shorthands():
    cfg = merge_config()
    assert cfg['hitsearch']['comb_blanking']['enabled'] is True
    assert cfg['hitsearch']['comb_blanking']['min_cluster_hits'] == 4

    # Shorthand bool and flat override
    assert merge_config({'hitsearch': {'comb_blanking': False}})['hitsearch']['comb_blanking']['enabled'] is False
    assert resolve_config(None, comb_blanking=False)['hitsearch']['comb_blanking']['enabled'] is False
    assert resolve_config(None, comb_blanking={'padding': 5})['hitsearch']['comb_blanking']['padding'] == 5

    # Bound checks
    with pytest.raises(ValueError, match='must be <= 1.0'):
        merge_config({'hitsearch': {'comb_blanking': {'max_blank_frac': 1.5}}})
    with pytest.raises(ValueError, match='must be >= 2'):
        merge_config({'hitsearch': {'comb_blanking': {'min_cluster_hits': 1}}})


def test_init_comb_columns_and_hit_db_roundtrip(tmp_path):
    df = pd.DataFrame({
        'snr': np.array([100.0, 35.0], dtype='float32'),
        'f_start': np.array([1575.42, 1575.60], dtype='float64'),
        'drift_rate': np.array([-0.49, 2.50], dtype='float64'),
        'channel_idx': np.array([1000, 2000], dtype='int32'),
        'gulp_channel_idx': np.array([1000, 2000], dtype='int32'),
        'beam_idx': np.array([0, 0], dtype='int32'),
        'driftrate_idx': np.array([10, 50], dtype='int32'),
        'gulp_idx': np.array([1, 1], dtype='int64'),
        'gulp_size': np.array([65536, 65536], dtype='int64'),
        'n_integration': np.array([16, 16], dtype='int32'),
        'boxcar_size': np.array([1, 1], dtype='int32'),
    })
    init_comb_columns(df)
    for col in COMB_COLUMNS:
        assert col in df.columns
    df.loc[0, 'comb_n_teeth'] = np.int32(42)
    df.loc[0, 'comb_spacing_hz'] = np.float32(1000.0)
    df.loc[0, 'comb_acf_r'] = np.float32(0.85)
    df.loc[0, 'comb_f_min'] = 1575.30
    df.loc[0, 'comb_f_max'] = 1575.55
    df.loc[0, 'comb_bw_hz'] = 250000.0
    df.loc[0, 'comb_tcorr'] = np.float32(0.79)

    # Concatenating a new row without comb columns and re-calling init_comb_columns fills only the new row
    df2 = pd.concat([df, df.iloc[[1]].drop(columns=list(COMB_COLUMNS))], ignore_index=True)
    init_comb_columns(df2)
    assert df2.loc[0, 'comb_n_teeth'] == 42
    assert df2.loc[2, 'comb_n_teeth'] == 1
    assert df2.loc[2, 'comb_f_min'] == pytest.approx(1575.60)
    assert df2.loc[2, 'comb_bw_hz'] == 0.0

    db_path = tmp_path / 'comb.hitdb'
    with HitDatabase(db_path, mode='w') as db:
        db.add_obs('obs1', df)
    with HitDatabase(db_path, mode='r') as db:
        loaded = db.get_obs('obs1')
    for col in COMB_COLUMNS:
        assert col in loaded.columns
    assert int(loaded.loc[0, 'comb_n_teeth']) == 42
    assert float(loaded.loc[0, 'comb_spacing_hz']) == pytest.approx(1000.0)
    assert int(loaded.loc[1, 'comb_n_teeth']) == 1


def test_coherent_group_mask_needs_neighbours_with_a_shared_profile():
    rng = np.random.default_rng(5)
    burst = np.zeros(16)
    burst[3:8] = 10.0
    pack = burst + rng.normal(0, 1, (30, 16))           # 30 teeth, 100 channels apart, bursting together
    unrelated = rng.normal(0, 1, (30, 16))              # 30 peaks as dense as the pack, nothing in common
    lone = burst + rng.normal(0, 1, (1, 16))            # same profile as the pack, but far from it
    channels = np.r_[1000 + 100 * np.arange(30), 50000 + 100 * np.arange(30), 90000]
    series = np.vstack([pack, unrelated, lone])
    order = rng.permutation(len(channels))              # any order of the peaks

    keep = coherent_group_mask(series[order], channels[order], max_gap_ch=1000)
    np.testing.assert_array_equal(keep, order < 30)
    # A group smaller than min_size is no pack, however alike its members are
    assert not coherent_group_mask(series[:3], channels[:3], max_gap_ch=1000, min_size=4).any()
    assert len(coherent_group_mask(series[:0], channels[:0], max_gap_ch=1000)) == 0

    # A single non-finite sample excludes only that peak rather than poisoning the entire group
    series_nan = pack.copy()
    series_nan[0, 5] = np.nan
    keep_nan = coherent_group_mask(series_nan, channels[:30], max_gap_ch=1000)
    assert not keep_nan[0] and keep_nan[1:].all()
    assert np.all(coherent_group_labels(series_nan, channels[:30], max_gap_ch=1000)[1:] == 0)


def test_two_separate_coherent_packs_stay_separate_combs():
    """Two disjoint coherent non-periodic packs at the same drift rate emit two comb rows, not one."""
    rng = np.random.default_rng(11)
    n_chan, df_hz = 262144, 2.7939677238464355
    pack_a = 10000 + np.cumsum(rng.integers(30, 140, 20))
    pack_b = 200000 + np.cumsum(rng.integers(30, 140, 20))
    all_ch = np.r_[pack_a, pack_b]
    plane = rng.normal(0, 1, (3, 1, n_chan)).astype('float32')
    plane[1, 0, all_ch] = 60.0
    data_np = rng.normal(0, 1, (16, 1, n_chan)).astype('float32')
    burst_a = np.zeros(16); burst_a[2:6] = 20.0
    burst_b = np.zeros(16); burst_b[10:14] = 20.0
    data_np[:, 0, pack_a] += burst_a[:, None]
    data_np[:, 0, pack_b] += burst_b[:, None]

    dedopp = from_metadata(plane, _metadata(df_hz))
    dedopp.drift_rate = np.array([-0.01, 0.0, 0.01])
    data = from_metadata(data_np, _metadata(df_hz))
    hits = pd.DataFrame({
        'beam_idx': 0, 'driftrate_idx': 1, 'gulp_channel_idx': all_ch, 'snr': 60.0,
        'f_start': 1550.0 - all_ch * df_hz / 1e6, 'drift_rate': 0.0, 'extent_lower': 0, 'extent_upper': 0,
    })

    result = harvest_comb_teeth(dedopp, data, hits, threshold=20.0)
    assert result.n_combs == 2
    assert len(result.rep_updates) == 2
    assert len(result.suppressed_indices) == len(all_ch) - 2
    for upd in result.rep_updates.values():
        assert int(upd['comb_n_teeth']) == 20
        assert upd['comb_bw_hz'] < 5000.0
        assert upd['comb_tcorr'] > 0.8


def test_is_same_comb_wide_periodic_spacing_and_zero_guard():
    """Periodic combs with spacing above max_pack_gap_hz still merge adjoining pass-2 teeth."""
    prev = {'comb_f_min': 1550.00, 'comb_f_max': 1550.10, 'comb_spacing_hz': 10000.0}
    assert _is_same_comb(prev, 1550.11, 1550.15, 10000.0, max_gap_hz=5000.0)
    assert not _is_same_comb(prev, 1550.20, 1550.25, 10000.0, max_gap_hz=5000.0)
    zero_sp = {'comb_f_min': 1550.00, 'comb_f_max': 1550.10, 'comb_spacing_hz': 0.0}
    assert not _is_same_comb(zero_sp, 1550.10, 1550.15, 1000.0, max_gap_hz=5000.0)


def _metadata(df_hz: float = 2.7939677238464355) -> dict:
    return {'frequency_start': 1550.0 * u.MHz, 'frequency_step': -df_hz * u.Hz,
            'time_start': Time(60000.0, format='mjd'), 'time_step': 18.253611008 * u.s,
            'dims': ('time', 'beam_id', 'frequency')}


def test_later_comb_is_merged_only_into_the_comb_it_belongs_to():
    """A later blanking pass: teeth elsewhere in the gulp at the same drift rate are another comb."""
    rng = np.random.default_rng(2)
    n_chan, df_hz = 131072, 2.7939677238464355
    period_ch = 1000.0 / df_hz
    teeth = np.round(80000 + np.arange(60) * period_ch).astype(int)
    plane = rng.normal(0, 1, (3, 1, n_chan)).astype('float32')
    for offset in (-1, 0, 1):
        plane[1, 0, teeth + offset] += 60.0
    dedopp = from_metadata(plane, _metadata())
    dedopp.drift_rate = np.array([-0.01, 0.0, 0.01])
    data = from_metadata(rng.normal(0, 1, (16, 1, n_chan)).astype('float32'), _metadata())
    channel = teeth[5:50:9]
    hits = pd.DataFrame({
        'beam_idx': 0, 'driftrate_idx': 1, 'gulp_channel_idx': channel, 'snr': 60.0,
        'f_start': 1550.0 - channel * df_hz / 1e6, 'drift_rate': 0.0, 'extent_lower': 2, 'extent_upper': 2,
    }, index=np.arange(10, 10 + len(channel)))

    def harvest(first_ch: int, spacing_hz: float):
        f_hi = 1550.0 - first_ch * df_hz / 1e6
        existing = pd.DataFrame({
            'beam_idx': [0], 'driftrate_idx': [1], 'snr': [90.0], 'comb_n_teeth': [20],
            'comb_spacing_hz': [spacing_hz], 'comb_acf_r': [0.5], 'comb_tcorr': [0.5], 'comb_peak_cv': [0.3],
            'comb_f_min': [f_hi - 0.05], 'comb_f_max': [f_hi],
        }, index=[0])
        return harvest_comb_teeth(dedopp, data, hits, existing_peaks=existing)

    # Next to the new teeth (which start at channel 80000) and with their spacing: more of the same comb
    assert list(harvest(61000, 1000.0).existing_updates) == [0]
    # 200 kHz away, or with a spacing that is no multiple of the new one: a comb of its own
    for first_ch, spacing_hz in ((10000, 1000.0), (61000, 1300.0)):
        result = harvest(first_ch, spacing_hz)
        assert result.existing_updates == {} and len(result.rep_updates) == 1


# ---------------------------------------------------------------- GPU integration tests


def _make_synth_da(n_time=16, n_beam=1, n_chan=65536, seed=7, df_hz=-2.7939677238464355, dt_s=18.253611008):
    """Create a realistic chi2-like synthetic DataArray (time, beam, freq)."""
    rng = np.random.default_rng(seed)
    n_acc = max(1, int(round(2.0 * dt_s * abs(df_hz))))
    data = rng.gamma(shape=n_acc, scale=100.0 / n_acc, size=(n_time, n_beam, n_chan)).astype(np.float32)
    md = {
        'frequency_start': 1576.0 * u.MHz,
        'frequency_step': df_hz * u.Hz,
        'time_start': Time(60000.0, format='mjd'),
        'time_step': dt_s * u.s,
        'dims': ('time', 'beam_id', 'frequency'),
    }
    return from_metadata(data, md), n_acc


def _add_drifting_tone(da, c0: float, dr_hz_s: float, snr: float, beam: int = 0, t_weights=None):
    """Inject a physically smeared narrowband tone into raw chi2/gamma DataArray."""
    n_time, _, n_chan = da.shape
    df_hz = float(da.frequency.step.to('Hz').value)
    dt_s = float(da.time.step.to('s').value)
    n_acc = max(1, int(round(2.0 * dt_s * abs(df_hz))))
    noise_std = 100.0 / np.sqrt(float(n_acc))
    ch_per_step = dr_hz_s * dt_s / df_hz
    n_smear = max(1, int(np.ceil(abs(ch_per_step))))
    n_sub = max(16, 4 * n_smear)
    total_flux_per_t = snr * noise_std * np.sqrt(n_smear / n_time)
    sub_frac = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    if t_weights is None:
        t_weights = np.ones(n_time, dtype=np.float64)
    for t in range(n_time):
        c_sub = c0 + (t + sub_frac) * ch_per_step
        idx = np.round(c_sub).astype(np.int64)
        valid = (idx >= 0) & (idx < n_chan)
        np.add.at(da.data[t, beam], idx[valid], float(total_flux_per_t * t_weights[t] / n_sub))


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_periodic_comb_collapsed_and_crossing_plus_off_lattice_eti_recovered():
    from hyperseti import find_et

    da, _ = _make_synth_da(n_chan=65536, seed=101)
    df_abs = abs(float(da.frequency.step.to('Hz').value))
    period_ch = 1000.0 / df_abs  # 1 kHz comb (~358 ch)

    # Inject a 1 kHz drifting comb at dr = -0.50 Hz/s across channels 4000..60000 (~156 teeth!)
    dr_comb = -0.50
    teeth_ch = []
    for k in range(155):
        c = 4000.0 + k * period_ch
        if c > 60000.0:
            break
        teeth_ch.append(c)
        snr_tooth = 60.0 + (200.0 if k == 70 else (k % 7) * 15.0)
        _add_drifting_tone(da, c, dr_comb, snr=snr_tooth)

    # Inject 1) a weaker crossing ETI signal right through the comb (dr = +2.5 Hz/s, SNR = 35)
    c_cross = 30000.0
    dr_cross = 2.5
    _add_drifting_tone(da, c_cross, dr_cross, snr=35.0)

    # Inject 2) an off-lattice ETI signal at the EXACT SAME drift rate as the comb,
    # halfway between tooth 90 and tooth 91!
    c_offlat = 4000.0 + 90.5 * period_ch
    _add_drifting_tone(da, c_offlat, dr_comb, snr=40.0)

    # Run WITH comb_blanking=True (default) vs comb_blanking=False
    da_on = from_metadata(da.data.copy(), da.metadata)
    da_off = from_metadata(da.data.copy(), da.metadata)

    with find_et(da_on, max_dd=6.0, threshold=20.0, gulp_size=65536, verbose=False, comb_blanking=True) as hb_on:
        hits_on = hb_on.hit_table.copy()
    with find_et(da_off, max_dd=6.0, threshold=20.0, gulp_size=65536, verbose=False, comb_blanking=False) as hb_off:
        hits_off = hb_off.hit_table.copy()

    # Off: no comb columns, huge uncollapsed hit table
    assert 'comb_n_teeth' not in hits_off.columns
    assert len(hits_off) > 50

    # On: collapsed dramatically, comb metadata accurate
    for col in COMB_COLUMNS:
        assert col in hits_on.columns
    assert len(hits_on) <= 10
    comb_rows = hits_on[hits_on['comb_n_teeth'] > 1]
    assert len(comb_rows) == 1
    row = comb_rows.iloc[0]
    assert row['comb_n_teeth'] >= 120
    assert abs(float(row['comb_spacing_hz']) - 1000.0) < 5.0
    assert float(row['comb_acf_r']) > 0.3
    assert float(row['comb_bw_hz']) > 100e3

    # Crossing ETI signal recovered as a normal single hit!
    cross_match = hits_on[
        (np.abs(hits_on['channel_idx'] - c_cross) <= 30)
        & (np.abs(hits_on['drift_rate'] - dr_cross) <= 0.15)
    ]
    assert len(cross_match) == 1
    assert int(cross_match.iloc[0]['comb_n_teeth']) == 1

    # Off-lattice same-drift ETI signal ALSO survived and was recovered!
    offlat_match = hits_on[
        (np.abs(hits_on['channel_idx'] - c_offlat) <= 20)
        & (np.abs(hits_on['drift_rate'] - dr_comb) <= 0.10)
        & (hits_on['comb_n_teeth'] == 1)
    ]
    assert len(offlat_match) == 1


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_sparse_voyager_like_tones_not_collapsed_in_stage1():
    from hyperseti import find_et

    da, _ = _make_synth_da(n_chan=65536, seed=202)
    df_abs = abs(float(da.frequency.step.to('Hz').value))
    off = 22500.0 / df_abs
    dr = -0.37
    _add_drifting_tone(da, 32000.0, dr, snr=400.0)
    _add_drifting_tone(da, 32000.0 - off, dr, snr=80.0)
    _add_drifting_tone(da, 32000.0 + off, dr, snr=80.0)

    with find_et(da, max_dd=4.0, threshold=20.0, gulp_size=65536, verbose=False, comb_blanking=True) as hb:
        hits = hb.hit_table.copy()

    assert len(hits) == 3
    assert (hits['comb_n_teeth'] == 1).all()
    assert hits['comb_spacing_hz'].isna().all()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_non_periodic_bursty_pack_protects_steady_same_drift_eti():
    from hyperseti import find_et

    rng = np.random.default_rng(303)
    da, _ = _make_synth_da(n_chan=65536, seed=303)
    # Irregularly spaced bursty zero-drift pack (80 teeth, non-periodic, high SK!)
    # Space teeth >= 500 ch apart across 60k ch? Wait: 60 teeth across 60k ch -> avg 1000 ch, jittered randomly
    base = np.linspace(3000, 61000, 90)
    jitter = rng.uniform(-220, 220, size=len(base))
    pack_ch = np.sort(base + jitter)
    # Keep a quiet slot around ch 33000 for our steady same-drift ETI signal!
    pack_ch = pack_ch[np.abs(pack_ch - 33000.0) > 1500.0]

    # Shared burst profile (active strongly in 4 of 16 integrations -> SK ~ 30+)
    w_burst = np.zeros(16)
    w_burst[2:6] = 4.0
    for c in pack_ch:
        _add_drifting_tone(da, float(c), 0.0, snr=80.0, t_weights=w_burst)

    # Inject a steady CW ETI signal at the EXACT SAME drift rate (0.0 Hz/s) at ch 33000!
    _add_drifting_tone(da, 33000.0, 0.0, snr=45.0)

    with find_et(da, max_dd=4.0, threshold=20.0, gulp_size=65536, verbose=False, comb_blanking=True) as hb:
        hits = hb.hit_table.copy()

    # The irregular bursty pack should be collapsed into 1 comb hit
    comb_rows = hits[hits['comb_n_teeth'] > 1]
    assert len(comb_rows) == 1
    assert int(comb_rows.iloc[0]['comb_n_teeth']) >= 50

    # And the steady CW ETI signal at the exact same drift rate must survive as a normal hit!
    eti = hits[(np.abs(hits['channel_idx'] - 33000) <= 15) & (hits['comb_n_teeth'] == 1)]
    assert len(eti) == 1


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_unrelated_intermittent_tones_at_one_drift_rate_are_not_a_comb():
    """Time-varying signals with a drift rate in common, but no spacing or time profile."""
    from hyperseti import find_et

    da, _ = _make_synth_da(n_chan=262144, seed=505)
    rng = np.random.default_rng(505)
    dr = 0.30
    channels = 6000 + 6000 * np.arange(40) + rng.integers(-1500, 1500, 40)
    for c in channels:
        weights = np.zeros(16)
        weights[rng.choice(16, 6, replace=False)] = 16 / 6
        _add_drifting_tone(da, float(c), dr, snr=60.0, t_weights=weights)

    with find_et(da, max_dd=4.0, threshold=20.0, gulp_size=262144, verbose=False, comb_blanking=True) as hb:
        hits = hb.hit_table.copy()

    assert (hits['comb_n_teeth'] == 1).all()
    found = [(np.abs(hits['channel_idx'] - c) <= 30).any() for c in channels]
    assert all(found)


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_multibeam_comb_isolation():
    from hyperseti import find_et

    da, _ = _make_synth_da(n_beam=2, n_chan=65536, seed=404)
    df_abs = abs(float(da.frequency.step.to('Hz').value))
    period_ch = 1000.0 / df_abs
    dr_comb = -0.45

    # Beam 0: dense 1 kHz comb (100 teeth)
    for k in range(100):
        c = 4000.0 + k * period_ch
        if c < 60000.0:
            _add_drifting_tone(da, c, dr_comb, snr=90.0, beam=0)

    # Beam 1: single narrowband signal at the EXACT same drift rate and frequency as a tooth!
    c_b1 = 4000.0 + 40 * period_ch
    _add_drifting_tone(da, c_b1, dr_comb, snr=50.0, beam=1)

    with find_et(da, max_dd=4.0, threshold=20.0, gulp_size=65536, verbose=False, comb_blanking=True) as hb:
        hits = hb.hit_table.copy()

    b0 = hits[hits['beam_idx'] == 0]
    b1 = hits[hits['beam_idx'] == 1]
    assert (b0['comb_n_teeth'] > 1).any()
    assert len(b1) == 1
    assert int(b1.iloc[0]['comb_n_teeth']) == 1
    assert abs(float(b1.iloc[0]['channel_idx']) - c_b1) <= 15


def test_comb_representative_survives_a_second_drift_cluster():
    from hyperseti.processing.hitsearch import harvest_comb_teeth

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


def test_comb_analysis_is_skipped_once_the_blanking_budget_is_spent():
    """No comb can be blanked beyond max_blank_frac, so no drift planes should be computed to look for one."""
    grid = from_metadata(np.zeros((9, 1, 4096), dtype='float32'), {
        'frequency_start': 1000 * u.MHz, 'frequency_step': 2.79 * u.Hz,
        'drift_start': -4 * u.Hz / u.s, 'drift_step': 1 * u.Hz / u.s,
        'dims': ('drift_rate', 'beam_id', 'frequency'),
    })
    ch = np.arange(200, 4000, 200)
    hits = pd.DataFrame({
        'gulp_channel_idx': ch, 'beam_idx': 0, 'driftrate_idx': 4, 'drift_rate': 0.0, 'snr': 50.0,
        'f_start': 1000 + ch * 2.79e-6, 'extent_lower': -2, 'extent_upper': 2,
    })

    class PlanesComputed(Exception):
        pass

    def make_planes(trials):
        raise PlanesComputed

    blank_mask = np.zeros((16, 1, 4096), dtype=bool)
    with pytest.raises(PlanesComputed):
        harvest_comb_teeth(grid, None, hits, make_planes=make_planes, blank_mask=blank_mask)
    blank_mask[..., :2048] = True
    history = {}
    result = harvest_comb_teeth(grid, None, hits, make_planes=make_planes, blank_mask=blank_mask, drift_history=history)
    assert result.n_combs == 0 and len(result.tooth_df) == 0
    assert history == {0: {4: len(hits)}}       # still counted, as in any other iteration
