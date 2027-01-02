"""Tests for hyperseti.injection: signal injection, injection-recovery and sensitivity."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from hyperseti.config import resolve_config
from hyperseti.utils.drift import calc_delta_dd, drift_offsets
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.injection import (estimate_noise, inject_signals, injection_recovery, make_background, match_hits,
                                 min_eirp, min_flux_density, plot_recovery, recovery_summary, sensitivity,
                                 _assign_gulps, _count_lost_to_combs, _draw_slots, _drift_groups, _slot_capacity,
                                 _slot_segments)

N_TIME = 16


def _zeros(n_chan=1024, n_beam=1):
    """Noise-free background with GBT-like metadata (data set to zero)."""
    bg = make_background(n_chan=n_chan, n_beam=n_beam, noise='gaussian', mean=0.0, std=1.0, seed=0)
    bg.data[:] = 0
    return bg


def _config(threshold=10.0, max_dd=0.5, n_boxcar=1):
    """Complete, explicit pipeline config so tests do not depend on defaults."""
    return {
        'preprocess': {
            'preflag': {'enabled': False},
            'dc_spike': {'enabled': False},
            'flagging': {'enabled': False},
            'normalize': {'enabled': True, 'method': 'std', 'bandpass': {'enabled': False}},
            'blank_extrema': {'enabled': False},
            'block_sk': {'enabled': False},
        },
        'dedoppler': {'kernel': 'dedoppler', 'max_dd': max_dd, 'min_dd': 'auto',
                      'plan': 'optimal', 'apply_smearing_corr': False,
                      'boxcar_search': {'enabled': n_boxcar > 1, 'n_trials': n_boxcar}},
        'hitsearch': {
            'threshold': threshold,
            'min_fdistance': 'auto',
            'iterative_blanking': {'enabled': False},
            'merge_duplicates': True,
        },
    }


# ---------------------------------------------------------------- CPU: injection

def test_inject_amplitude_and_not_mutated():
    bg = _zeros()
    out, tab = inject_signals(bg, {'channel': 300, 'snr': 40.0}, noise_std=1.0, return_table=True)
    # Input untouched, output is a new array
    assert np.all(bg.data == 0)
    assert out.data is not bg.data
    # S/N = A * sqrt(N_time) => A = 40 / 4 = 10 in one channel per timestep
    assert np.allclose(out.data[:, 0, 300], 10.0)
    assert np.isclose(out.data.sum(), 10.0 * N_TIME)
    assert np.isclose(tab.loc[0, 'amp_per_step'], 10.0)
    # The dedoppler-style S/N (path sum / sqrt(N_time) in units of sigma) is the target
    assert np.isclose(out.data[:, 0, 300].sum() / np.sqrt(N_TIME), 40.0)


def test_inject_inplace():
    bg = _zeros()
    out = inject_signals(bg, [{'channel': 10, 'snr': 8.0}], noise_std=1.0, inplace=True)
    assert out is bg
    assert np.isclose(bg.data[:, 0, 10].sum(), 8.0 * np.sqrt(N_TIME))


@pytest.mark.parametrize('shift', [1, 3, 7, -5, 15, 22, -31])
def test_inject_follows_drift_convention(shift):
    bg = _zeros()
    _, delta_dd = calc_delta_dd(bg)
    c0 = 500
    out = inject_signals(bg, {'channel': c0, 'snr': 20.0, 'drift_rate': shift * delta_dd}, noise_std=1.0,
                         smear=False)
    t = np.arange(N_TIME)
    expected = c0 + drift_offsets(shift, t, N_TIME)
    peak = np.argmax(out.data[:, 0, :], axis=1)
    assert np.array_equal(peak, expected)
    # One channel per timestep, all of the power
    assert np.count_nonzero(out.data) == N_TIME


def test_inject_f_start_matches_channel():
    bg = _zeros()
    f0 = bg.frequency.start.to('MHz').value
    df = bg.frequency.step.to('MHz').value
    _, tab = inject_signals(bg, {'f_start': (f0 + 123 * df) * u.MHz, 'snr': 10.0}, noise_std=1.0,
                            return_table=True)
    assert np.isclose(tab.loc[0, 'channel'], 123.0)
    # f_end follows the drift rate over (N_time - 1) * tsamp
    _, tab = inject_signals(bg, {'channel': 50, 'snr': 10.0, 'drift_rate': 0.2}, noise_std=1.0,
                            return_table=True)
    tsamp = bg.time.step.to('s').value
    assert np.isclose((tab.loc[0, 'f_end'] - tab.loc[0, 'f_start']) * 1e6, 0.2 * (N_TIME - 1) * tsamp)


@pytest.mark.parametrize('width', [0.0, 3.0])
def test_inject_doppler_smearing(width):
    bg = _zeros()
    _, delta_dd = calc_delta_dd(bg)
    c0, shift = 300, 45                     # 3 channels per timestep
    sig = {'channel': c0, 'snr': 40.0, 'drift_rate': shift * delta_dd, 'width_chans': width}
    out = inject_signals(bg, sig, noise_std=1.0)
    d = out.data[:, 0]
    assert np.allclose(d.sum(axis=1), 10.0, rtol=1e-4)            # power conserved
    assert (np.count_nonzero(d, axis=1) >= 3).all()               # spread over the sweep
    centroid = (d * np.arange(d.shape[1])).sum(axis=1) / d.sum(axis=1)
    assert np.allclose(centroid, c0 + 3.0 * np.arange(N_TIME), atol=1e-3)
    # The unsmeared signal has the same total power in one channel per timestep
    d0 = inject_signals(bg, sig, noise_std=1.0, smear=False).data[:, 0]
    assert d.max() < d0.max()


@pytest.mark.parametrize('profile', ['box', 'gaussian'])
def test_inject_wide_profiles_conserve_power(profile):
    bg = _zeros()
    out, tab = inject_signals(bg, {'channel': 400.3, 'snr': 32.0, 'width_chans': 6.0, 'profile': profile},
                              noise_std=1.0, return_table=True)
    per_step = out.data[:, 0].sum(axis=1)
    assert np.allclose(per_step, 8.0, rtol=1e-4)
    assert tab.loc[0, 'peak_amp'] < 8.0 / 3   # spread over several channels
    centroid = (out.data[0, 0] * np.arange(out.shape[2])).sum() / out.data[0, 0].sum()
    assert abs(centroid - 400.3) < 1e-3


def test_inject_uses_noise_estimate_and_beam():
    bg = make_background(n_chan=4096, n_beam=2, noise='gaussian', mean=5.0, std=2.0, seed=4)
    out, tab = inject_signals(bg, {'channel': 1000, 'snr': 40.0, 'beam': 1}, return_table=True)
    assert abs(tab.loc[0, 'noise_std'] - 2.0) < 0.05
    diff = out.data - bg.data
    assert np.allclose(diff[:, 0], 0)
    assert np.allclose(diff[:, 1, 1000], 40.0 / 4 * tab.loc[0, 'noise_std'], rtol=1e-5)


def test_estimate_noise_robust():
    bg = make_background(n_chan=8192, noise='gaussian', mean=10.0, std=3.0, seed=2)
    # A bandpass slope and a strong drifting signal should not bias the estimate
    bg.data += np.linspace(0, 50, bg.shape[2], dtype='float32')[None, None, :]
    noisy = inject_signals(bg, {'channel': 2000, 'snr': 5000.0, 'drift_rate': 0.3}, noise_std=3.0)
    assert abs(estimate_noise(noisy)[0] - 3.0) < 0.1
    # chi-squared default noise: std = mean * sqrt(2 / dof)
    chi = make_background(n_chan=8192, seed=3)
    dof = chi.attrs['noise_dof']
    assert abs(estimate_noise(chi)[0] / np.sqrt(2.0 / dof) - 1.0) < 0.05


def test_make_background_metadata():
    bg = make_background(n_chan=256, n_time=8, n_beam=2, seed=1)
    assert bg.shape == (8, 2, 256)
    assert bg.dtype == np.float32
    assert np.isclose(bg.frequency.step.to('Hz').value, -2.7939677238464355)
    assert np.isclose(bg.time.step.to('s').value, 18.253611008)
    assert bg.attrs['noise_dof'] == 2 * 2 * 51
    with pytest.raises(ValueError):
        make_background(n_chan=16, noise='poisson')


# ---------------------------------------------------------------- CPU: matching and summaries

def test_match_hits_tolerances():
    foff, path_len = -2.79, 15 * 18.25
    delta_dd = foff / path_len
    inj = pd.DataFrame({'f_start': [1500.0, 1500.01], 'drift_rate': [0.0, 0.5], 'snr': [20.0, 30.0],
                        'width': [0.0, 0.0], 'beam': [0, 0]})
    hits = pd.DataFrame({
        # hit 0: right place; hit 1: drift slightly off but same mid-path frequency;
        # hit 2: far away (false positive)
        'f_start': [1500.0 + 1e-6, 1500.01 - 0.02 * path_len / 2 / 1e6, 1500.5],
        'drift_rate': [0.0, 0.52, 0.0],
        'snr': [21.0, 29.0, 12.0],
        'beam_idx': [0, 0, 0],
        'channel_idx': [1, 2, 3],
        'boxcar_size': [1, 1, 1],
    })
    m, used = match_hits(inj, hits, foff, path_len, delta_dd)
    assert m['recovered'].tolist() == [True, True]
    assert used.tolist() == [True, True, False]
    assert np.isclose(m.loc[1, 'f_mid_err_hz'], 0.0, atol=1e-3)
    assert np.isclose(m.loc[0, 'snr_ratio'], 21 / 20)
    # Drift error beyond tolerance -> not matched
    hits.loc[1, 'drift_rate'] = 0.9
    m, _ = match_hits(inj, hits, foff, path_len, delta_dd)
    assert m['recovered'].tolist() == [True, False]
    assert np.isnan(m.loc[1, 'rec_snr'])
    # Wrong beam -> not matched
    hits['beam_idx'] = 1
    m, _ = match_hits(inj, hits, foff, path_len, delta_dd)
    assert not m['recovered'].any()


def test_recovery_summary_and_plot():
    df = pd.DataFrame({
        'snr': [5, 5, 5, 5, 50, 50, 50, 50],
        'drift_rate': [0, 0, 1, 1, 0, 0, 1, 1],
        'recovered': [False, False, True, False, True, True, True, True],
        'snr_ratio': [np.nan, np.nan, 1.1, np.nan, 1.0, 0.9, 1.0, 1.2],
        'drift_err': [np.nan, np.nan, 0.0, np.nan, 0.0, 0.01, -0.01, 0.0],
        'f_mid_err_hz': [np.nan, np.nan, 0.5, np.nan, 0.1, -0.2, 0.3, 0.0],
    })
    s = recovery_summary(df, by='snr')
    assert s.loc[5, 'completeness'] == 0.25
    assert s.loc[50, 'completeness'] == 1.0
    assert s.loc[50, 'n_injected'] == 4
    assert s.loc[5, 'completeness_lo'] < 0.25 < s.loc[5, 'completeness_hi']
    assert np.isclose(s.loc[50, 'median_snr_ratio'], 1.0)
    s2 = recovery_summary(df, by=['snr', 'drift_rate'])
    assert s2.loc[(5, 1), 'completeness'] == 0.5
    fig, ax = plot_recovery(df, x='snr', by='drift_rate')
    assert len(ax.lines) >= 2
    assert ax.get_xscale() == 'log'


# ---------------------------------------------------------------- CPU: sensitivity

def test_min_flux_density_hand_calculation():
    # Enriquez et al. (2017): S/N 25, SEFD 10 Jy, 3 Hz channels, 5 min, 2 pols -> ~17 Jy
    s = min_flux_density(25, 10 * u.Jy, 3 * u.Hz, 300 * u.s, n_pol=2)
    assert s.unit == u.Jy
    assert np.isclose(s.value, 25 * 10 * np.sqrt(3 / 600))      # 17.68 Jy
    # Signal filling one channel: S_min = snr * SEFD / sqrt(n_pol * t * dnu)
    s_chan = min_flux_density(25, 10 * u.Jy, 3 * u.Hz, 300 * u.s, signal_bw=3 * u.Hz)
    assert np.isclose(s_chan.value, 25 * 10 / np.sqrt(2 * 300 * 3))
    # Negative channel width is treated as |foff|
    assert np.isclose(min_flux_density(25, 10 * u.Jy, -3 * u.Hz, 300 * u.s).value, s.value)


def test_min_eirp_hand_calculation():
    s = min_flux_density(25, 10 * u.Jy, 3 * u.Hz, 300 * u.s)
    d = 10 * u.lyr
    eirp = min_eirp(d, s)
    d_m = 10 * 9.4607304725808e15
    expected = 4 * np.pi * d_m**2 * 1.0 * s.value * 1e-26
    assert eirp.unit == u.W
    assert np.isclose(eirp.value, expected, rtol=1e-6)
    # EIRP does not depend on the assumed transmitter bandwidth
    s3 = min_flux_density(25, 10 * u.Jy, 3 * u.Hz, 300 * u.s, signal_bw=3 * u.Hz)
    assert np.isclose(min_eirp(d, s3, signal_bw=3 * u.Hz).value, eirp.value)


def test_sensitivity_from_data_array():
    bg = make_background(n_chan=64, n_time=16, seed=0)
    out = sensitivity(bg, snr_min=10, sefd=10 * u.Jy, distance=50 * u.pc)
    t_obs = 16 * 18.253611008
    chan_bw = 2.7939677238464355
    assert np.isclose(out['t_obs'].to_value(u.s), t_obs)
    assert np.isclose(out['chan_bw'].to_value(u.Hz), chan_bw)
    assert np.isclose(out['s_min'].to_value(u.Jy), 10 * 10 * np.sqrt(chan_bw / (2 * t_obs)))
    assert np.isclose(out['flux_min'].to_value(u.W / u.m**2), out['s_min'].to_value(u.Jy) * 1e-26)
    assert out['eirp_min'].unit == u.W


# ---------------------------------------------------------------- GPU: injection-recovery

@pytest.mark.skipif(not HAS_CUPY, reason="CuPy/GPU required")
def test_injection_recovery_high_and_low_snr():
    config = _config(threshold=10.0, max_dd=0.5)
    bg = make_background(n_chan=1, seed=0)
    _, delta_dd = calc_delta_dd(bg)
    # On-grid drift rates (integer channel shifts), signals on channel centres
    drifts = [0.0, 5 * delta_dd, -12 * delta_dd, 30 * delta_dd]
    df = injection_recovery(config, snr=[3.0, 40.0], drift_rate=drifts, n_per_cell=8, seed=11,
                            subchannel_offset=False, smear=False,
                            max_noise_bias=0.05)
    assert len(df) == 2 * len(drifts) * 8
    assert df.attrs['n_batches'] == 1

    hi = df[df['snr'] == 40.0]
    lo = df[df['snr'] == 3.0]
    assert hi['recovered'].mean() >= 0.97
    # S/N close to injected (normalize 'std' over 16 timesteps reads ~3 % high)
    assert 0.9 < hi['snr_ratio'].median() < 1.15
    # Drift rate recovered to within one grid step, frequency within a channel
    assert (hi['drift_err'].abs() <= abs(delta_dd) * 1.01).mean() >= 0.95
    assert (hi['f_mid_err_hz'].abs() <= abs(df.attrs['foff_hz'])).mean() >= 0.95
    assert lo['recovered'].mean() <= 0.1

    summary = recovery_summary(df, by=['snr'])
    assert summary.loc[40.0, 'completeness'] >= 0.97


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy/GPU required")
def test_injection_recovery_wide_signals_with_boxcar():
    # 4-channel wide box signals, sub-channel offsets, boxcar trials up to 4 channels
    config = _config(threshold=10.0, max_dd=0.25, n_boxcar=3)
    bg = make_background(n_chan=1, seed=0)
    foff = abs(bg.frequency.step.to('Hz').value)
    df = injection_recovery(config, snr=[60.0], drift_rate=[0.0, 0.1], width=[4 * foff],
                            n_per_cell=10, seed=5, subchannel_offset=True,
                            max_noise_bias=0.05)
    assert df['recovered'].mean() >= 0.95
    # Boxcar of matching width recovers ~ snr / sqrt(width) = 30
    assert 20 < df['rec_snr'].median() < 40


# ---------------------------------------------------------------- Placing signals clear of comb blanking

def test_slots_are_irregular_and_keep_their_margins():
    spacing, edge, nfpc, gulp = 100, 82, 8192, 16384
    for g0 in (0, gulp):
        segments = _slot_segments(g0, gulp, spacing, edge, nfpc)
        n = int(_slot_capacity(segments, spacing).sum())
        assert n > 80
        for n_slots in (1, 7, n):
            slots = _draw_slots(segments, spacing, n_slots, np.random.default_rng(3))
            assert len(slots) == n_slots
            assert slots.min() >= g0 + edge + spacing / 2 and slots.max() <= g0 + gulp - edge - spacing / 2
            pos = slots % nfpc
            assert np.minimum(pos, nfpc - pos).min() >= edge
            assert np.abs(pos - nfpc // 2).min() >= spacing / 2 + 4
            assert n_slots == 1 or np.diff(slots).min() >= spacing - 1e-6
        # Even when full, the intervals vary by more than the comb detector's tolerance
        assert np.diff(slots).std() > 20
    same, other = (_draw_slots(segments, spacing, n, np.random.default_rng(s)) for s in (3, 4))
    np.testing.assert_array_equal(slots, same)
    assert not np.allclose(slots, other)


def test_assign_gulps_limits_signals_with_one_drift_rate():
    drift = np.random.default_rng(0).permutation(np.repeat([0.0, 0.01, 0.5, 2.0], [10, 10, 30, 5]))
    groups = _drift_groups(drift, delta_dd=0.01)
    assert len(np.unique(groups)) == 3                      # 0 and 0.01 Hz/s are one trial apart
    capacity = [4, 6]
    gulp = _assign_gulps(groups, capacity, max_same=3)
    assert set(gulp) == set(range(gulp.max() + 1))          # no empty gulps
    for k in range(gulp.max() + 1):
        assert (gulp == k).sum() <= capacity[k % 2]
        assert np.bincount(groups[gulp == k]).max() <= 3
    # Without a limit, only the capacity counts
    np.testing.assert_array_equal(np.bincount(_assign_gulps(groups, capacity, None))[:10], [4, 6] * 5)


def test_count_lost_to_combs():
    inj = pd.DataFrame({'f_start': [1400.0, 1400.001, 1400.001, 1400.001, 1401.0], 'beam': 0,
                        'drift_rate': [0.3, 0.3, 0.3, 2.0, 0.3],
                        'recovered': [True, False, True, False, False]})
    hits = pd.DataFrame({'comb_n_teeth': [5, 1], 'comb_f_min': [1400.0, 1401.0], 'comb_f_max': [1400.002, 1401.0],
                         'drift_rate': [0.3, 0.3], 'beam_idx': [0, 0]})
    assert _count_lost_to_combs(inj, hits, foff_hz=-2.8, delta_dd=0.01) == 1
    assert _count_lost_to_combs(inj, hits.iloc[1:], foff_hz=-2.8, delta_dd=0.01) == 0
    assert _count_lost_to_combs(inj, hits[['drift_rate']], foff_hz=-2.8, delta_dd=0.01) == 0


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy/GPU required")
@pytest.mark.parametrize('drifts', [
    (0.25, 0.31, 0.5),      # merged as a periodic comb when evenly spaced
    (0.05,),                # merged at any spacing: power varies along the drift path
])
def test_injection_recovery_with_comb_blanking(drifts):
    """Comb blanking (on by default) does not merge the injected signals into one hit."""
    recovered = {}
    for enabled in (True, False):
        config = resolve_config('standard', threshold=8, max_dd=4.0,
                                set_values={'hitsearch.comb_blanking.enabled': enabled})
        df, hits = injection_recovery(config, snr=100, drift_rate=drifts, n_per_cell=30, seed=11, return_hits=True)
        assert len(df) == 30 * len(drifts)
        assert df.attrs['n_lost_to_combs'] == 0
        recovered[enabled] = df['recovered'].mean()
        if enabled:
            assert (hits['comb_n_teeth'] == 1).all()
    assert recovered[False] >= 0.98
    assert recovered[True] >= 0.98


def test_inject_into_integer_data():
    bg = make_background(n_chan=1024, seed=1)
    bg.data = (bg.data * 50).astype('uint8')
    original = bg.data.copy()
    out = inject_signals(bg, {'channel': 100, 'snr': 50}, smear=False)
    assert out.data.dtype == np.float32
    assert np.array_equal(bg.data, original)
    added = out.data - original
    assert (added[:, 0, 100] > 0).all() and np.count_nonzero(added) == 16
    with pytest.raises(ValueError, match='in place'):
        inject_signals(bg, {'channel': 100, 'snr': 50}, inplace=True)


def test_inject_signals_mixed_channel_and_f_start():
    bg = _zeros()
    f0 = bg.frequency.start.to('MHz').value
    foff = bg.frequency.step.to('MHz').value
    signals = [{'channel': 100, 'snr': 40.0},
               {'f_start': f0 + 300 * foff, 'snr': 40.0},
               {'f_start': (f0 + 500 * foff) * u.MHz, 'snr': 40.0, 'drift_rate': None}]
    out, tab = inject_signals(bg, signals, noise_std=1.0, return_table=True)
    assert np.allclose(tab['channel'], [100, 300, 500])
    assert np.allclose(tab['drift_rate'], 0.0)
    for ch in (100, 300, 500):
        assert np.allclose(out.data[:, 0, ch], 10.0)


def test_inject_signals_mixed_width():
    bg = _zeros()
    foff_hz = abs(bg.frequency.step.to('Hz').value)
    signals = [{'channel': 100, 'snr': 40.0},
               {'channel': 300, 'snr': 40.0, 'width': 4 * foff_hz},
               {'channel': 500, 'snr': 40.0, 'width_chans': 2.0}]
    _, tab = inject_signals(bg, signals, noise_std=1.0, return_table=True)
    assert np.allclose(tab['width_chans'], [0.0, 4.0, 2.0])
    assert np.allclose(tab['width'], np.array([0.0, 4.0, 2.0]) * foff_hz)


def test_inject_signals_row_without_position_or_snr_raises():
    bg = _zeros()
    with pytest.raises(ValueError, match=r"'f_start' \(MHz\) or 'channel'.*\[1\]"):
        inject_signals(bg, [{'channel': 100, 'snr': 10.0}, {'snr': 10.0}], noise_std=1.0)
    with pytest.raises(ValueError, match=r"'snr'.*\[0\]"):
        inject_signals(bg, [{'channel': 100}, {'channel': 200, 'snr': 10.0}], noise_std=1.0)


@pytest.mark.parametrize('z', [1.0, 1.96, 2.0])
def test_wilson_brackets_p_at_extremes(z):
    from hyperseti.injection import _wilson

    n = np.arange(1, 200, dtype='float64')
    for k in (np.zeros_like(n), n):
        lo, hi = _wilson(k, n, z)
        p = k / n
        assert np.all(lo <= p) and np.all(p <= hi)
        assert np.all(lo >= 0) and np.all(hi <= 1)


def test_plot_recovery_zero_and_full_completeness():
    n = 49
    df = pd.DataFrame({
        'snr': [5] * n + [50] * n,
        'recovered': [False] * n + [True] * n,
        'snr_ratio': [np.nan] * n + [1.0] * n,
        'drift_err': [np.nan] * n + [0.0] * n,
        'f_mid_err_hz': [np.nan] * n + [0.0] * n,
    })
    s = recovery_summary(df, by='snr')
    assert s.loc[5, 'completeness_lo'] == 0.0
    assert s.loc[50, 'completeness_hi'] == 1.0
    fig, ax = plot_recovery(df, x='snr')
    assert len(ax.lines) >= 1
