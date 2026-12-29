""" Tests for coarse-channel metadata, DC spike removal, robust normalisation, block SK,
per-hit RFI features, screening rules, .dat/.hits writers and cadence event search
"""
import os
import cupy as cp
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.core.data_array import from_metadata
from hyperseti.observation.coarse_channel import infer_nfpc, get_nfpc
from hyperseti.observation.telescopes import telescope_id
from hyperseti.processing.preprocess import remove_dc_spike
from hyperseti.processing.preprocess import normalize, moving_average_bandpass, moving_median_bandpass, normalize_cutout
from hyperseti.processing.preprocess import block_sk
from hyperseti.processing.hitsearch import hit_features
from hyperseti.utils.stats import n_accumulations
from hyperseti.processing.screening import screen_hits, load_rules, SCREEN_FLAGS
from hyperseti.cadence import (Scan, find_events, register_event_search, EventSearch,
                               get_event_search, parse_cadence, EVENT_SEARCH_METHODS)
from hyperseti.pipeline import GulpPipeline

DF, DT = 2.79, 18.0      # Hz, s (N_acc = 2 * 18 * 2.79 = 100)


def _make_array(data, attrs=None, f0=1000.0):
    md = {'frequency_start': f0*u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': DT*u.s, 'frequency_step': DF*u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(cp.asarray(data, dtype='float32'), md)
    d.attrs.update({'name': 'test', 'source': 'TEST'})
    if attrs:
        d.attrs.update(attrs)
    return d


def _noise(T=16, B=1, F=8192, mean=100.0, seed=0):
    """ Chi-squared-like power data: mean * (1 + N(0,1)/sqrt(N_acc)) """
    rng = np.random.default_rng(seed)
    n_acc = int(DT / (1 / DF / 2))
    return (mean * (1 + rng.normal(0, 1, (T, B, F)) / np.sqrt(n_acc))).astype('float32')


# --- coarse channels -------------------------------------------------------------
def test_infer_nfpc():
    assert infer_nfpc(1048576 * 4, 2.79, 18.25) == (1048576, 'HSR-Rev2A')
    assert infer_nfpc(1033216, -2.84, 17.98)[0] == 1033216
    assert infer_nfpc(1000, 2.79, 18.25) == (None, 'unknown')
    assert infer_nfpc(1000, 2.79, 18.25, nfpc=100) == (100, 'header')
    assert telescope_id('GBT') == 6 and telescope_id('Green Bank') == 6 and telescope_id(4) == 4
    with pytest.raises(ValueError):
        telescope_id('nonexistent')


def test_get_nfpc_on_gulp():
    d = _make_array(np.zeros((16, 1, 4096)), attrs={'nfpc': 1024})
    g = d.sel({'frequency': slice(1024, 2048)})
    assert get_nfpc(g) == 1024


# --- DC spike --------------------------------------------------------------------
def test_remove_dc_spike():
    x = _noise(F=4096)
    nfpc = 1024
    dc = np.arange(nfpc // 2, 4096, nfpc)
    x[:, :, dc] *= 50                      # DC spike in centre of each coarse channel
    d = _make_array(x, attrs={'nfpc': nfpc})
    g = d.sel({'frequency': slice(1024, 3072)})    # gulp offset by one coarse channel
    g = remove_dc_spike(g, n_chan=1, n_avg=4)
    out = cp.asnumpy(g.data)
    for c in (512, 1536):                  # DC bins relative to the gulp
        assert np.all(out[:, 0, c] < 2 * 100)
        expected = (out[:, 0, c - 4:c].sum(-1) + out[:, 0, c + 1:c + 5].sum(-1)) / 8
        assert np.allclose(out[:, 0, c], expected)
    assert np.array_equal(out[:, 0, 100], x[:, 0, 1124])     # elsewhere untouched


def test_remove_dc_spike_adaptive_leakage():
    """Adaptive DC blanking measures leakage wings via signal_extent and adds +/- padding."""
    x = _noise(F=4096)
    nfpc = 1024
    dc = nfpc // 2
    # Inject a strong DC spike with +/- 5-channel leakage wings in coarse channel 1 (at 1536)
    offsets = np.arange(-5, 6)
    wings = 100.0 / (1.0 + offsets**2)
    x[:, :, nfpc + dc + offsets] += wings[None, None, :] * 100.0
    # Leave coarse channel 2 (at 2560) with a narrow 1-bin spike only
    x[:, :, 2 * nfpc + dc] *= 50

    d = _make_array(x, attrs={'nfpc': nfpc})
    g = d.sel({'frequency': slice(1024, 3072)})
    g = remove_dc_spike(g, n_chan='auto', padding=2, n_avg=4)
    out = cp.asnumpy(g.data)

    # Coarse channel 1 (relative c=512): +/-5 wings + +/-2 padding -> [505, 519] replaced
    med = np.median(out[:, 0, 200:400])
    mad = np.median(np.abs(out[:, 0, 200:400] - med)) * 1.4826
    assert np.max(np.abs(out[:, 0, 512 - 7:512 + 8].mean(axis=0) - med)) < 5 * mad
    # Coarse channel 2 (relative c=1536): 1-bin spike + +/-2 padding -> 5 bins replaced, +/-3 untouched
    assert np.all(out[:, 0, 1536] < 2 * 100)
    assert np.array_equal(out[:, 0, 1536 - 3], x[:, 0, 1024 + 1536 - 3])
    assert np.array_equal(out[:, 0, 1536 + 3], x[:, 0, 1024 + 1536 + 3])


def test_remove_dc_spike_unknown_nfpc_skips():
    x = _noise(F=1000)
    d = remove_dc_spike(_make_array(x))
    assert np.array_equal(cp.asnumpy(d.data), x)


# --- normalisation ---------------------------------------------------------------
def _raw_from_normalized(d):
    """Raw data recovered from normalize()'s stored statistics, (time, beam, chan)."""
    pp = d.attrs['preprocess']
    norm = cp.asnumpy(d.data).astype('float64')
    t_off = np.asarray(pp['time_offset'], dtype='float64')          # (beam, time)
    return ((norm + t_off.T[:, :, None]) * cp.asnumpy(cp.asarray(pp['scale']))[None]
            + cp.asnumpy(cp.asarray(pp['level']))[None])


def test_moving_average_normalisation_flat_noise():
    """ Strongly varying gain: moving-average bandpass gives unit noise across the band """
    F = 65536
    gain = 1 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, F)) + np.linspace(0, 1, F)
    x = _noise(F=F) * gain[None, None, :].astype('float32')
    x[:, 0, 30000] *= 5                    # a bright narrowband signal
    d = normalize(_make_array(x), bandpass='moving_average', noise='mad')
    out = cp.asnumpy(d.data)[:, 0]
    # Unit noise in every 4096-channel segment, despite a 3x gain change
    noise_only = np.delete(out, [30000], axis=1)[:, :F // 4096 * 4096 - 4096]
    seg_std = noise_only.reshape(16, -1, 4096).std(axis=(0, 2))
    assert np.allclose(seg_std, 1.0, atol=0.05)
    assert out[:, 30000].mean() > 30       # signal preserved (4x level / 0.1 noise = 40 sigma)
    pp = d.attrs['preprocess']
    # raw = (normalized + time_offset[t]) * scale + level, exactly
    assert np.allclose(_raw_from_normalized(d)[:, 0], x[:, 0], rtol=1e-5)
    assert pp['time_offset'].shape == (1, 16) and np.any(pp['time_offset'] != 0)


@pytest.mark.parametrize('bandpass', ['moving_median', 'moving_average', None])
def test_hit_sk_uses_exact_raw_power(bandpass):
    """ hit_sk of a zero-drift path equals the SK of the raw samples of that channel, even when the
    gain changes between integrations (the per-integration offset the moving bandpasses remove) """
    F = 8192
    x = _noise(F=F)
    x *= (1 + 0.02 * np.arange(16) / 16)[:, None, None].astype('float32')   # gain drift over time
    x[:, 0, 4000] *= np.linspace(0.5, 1.5, 16).astype('float32')           # a variable channel
    raw = x[:, 0, 4000].astype('float64')
    d = normalize(_make_array(x.copy()), bandpass=bandpass)
    hits = pd.DataFrame({'gulp_channel_idx': [4000], 'beam_idx': [0], 'drift_rate': [0.0], 'snr': [10.0]})
    hit_features(hits, d)
    n, n_acc = len(raw), n_accumulations(d)
    sk_raw = (n * n_acc + 1.0) / (n - 1.0) * (n * (raw ** 2).sum() / raw.sum() ** 2 - 1.0)
    assert hits['hit_sk'].iloc[0] == pytest.approx(sk_raw, rel=1e-4)


def test_moving_average_window_from_n_points():
    """ Window = n_points / N_time channels; ignores outliers """
    spec = cp.ones(10000)
    spec[5000] = 1000
    bp = moving_average_bandpass(spec, 625)
    assert np.allclose(cp.asnumpy(bp), 1.0, atol=1e-3)


def test_moving_median_normalisation_and_edge_behavior():
    """ Strongly varying gain: moving-median bandpass gives unit noise and ignores edge/interior spikes """
    F = 65536
    gain = 1 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, F)) + np.linspace(0, 1, F)
    x = _noise(F=F) * gain[None, None, :].astype('float32')
    x[:, 0, 30000] *= 5                    # bright narrowband signal
    x[:, 0, 10] *= 50                      # bright unmasked edge spike
    d = normalize(_make_array(x), bandpass='moving_median')
    out = cp.asnumpy(d.data)[:, 0]
    pp = d.attrs['preprocess']
    assert pp['bandpass'] == 'moving_median'
    assert pp['noise'] == 'mad'
    assert 'bandpass_window' in pp and 'bp_centre' in pp and 'bp_spread' in pp
    noise_only = np.delete(out, [10, 30000], axis=1)[:, :F // 4096 * 4096 - 4096]
    seg_std = noise_only.reshape(16, -1, 4096).std(axis=(0, 2))
    assert np.allclose(seg_std, 1.0, atol=0.05)
    assert out[:, 30000].mean() > 30
    assert np.allclose(_raw_from_normalized(d)[:, 0], x[:, 0], rtol=1e-5)

    # Sloped ramp with unmasked edge outlier (CPU and GPU backends match)
    n = 4096
    ramp = 1e6 + 5e5 * np.linspace(0.0, 1.0, n, dtype='float64')
    noisy_ramp = ramp.copy()
    noisy_ramp[5] = 1e9
    noisy_ramp[2000] = 1e9
    bp_cpu = moving_median_bandpass(noisy_ramp, 625)
    bp_gpu = moving_median_bandpass(cp.asarray(noisy_ramp), 625)
    assert isinstance(bp_cpu, np.ndarray) and isinstance(bp_gpu, cp.ndarray)
    assert np.allclose(bp_cpu, cp.asnumpy(bp_gpu))
    assert np.max(np.abs(bp_cpu - ramp) / ramp) < 1e-3

    # Masked interior gap and edge channels are excluded and extrapolated cleanly
    mask = np.zeros(n, dtype=bool)
    mask[:32] = True
    mask[-32:] = True
    mask[1500:1800] = True
    gap_ramp = ramp.copy()
    gap_ramp[mask] = 1e9
    bp_mask = moving_median_bandpass(gap_ramp, 625, mask=mask)
    assert np.max(np.abs(bp_mask - ramp) / ramp) < 1e-3

    # All-masked returns zeros without NaNs
    assert np.all(moving_median_bandpass(ramp, 625, mask=np.ones(n, dtype=bool)) == 0.0)

    # Window >= n_chan returns constant median (immune to broadband outlier)
    flat = np.ones(1024, dtype='float64')
    flat[500:600] = 100.0
    assert np.allclose(moving_median_bandpass(flat, 4096), 1.0)

    # normalize_cutout dispatches to moving_median_bandpass for moving_median hit rows
    hit_row = pd.Series({
        'beam_idx': 0,
        'bandpass': 'moving_median',
        'bandpass_window': pp['bandpass_window'],
        'gulp_size': F,
        'b0_bp_centre': pp['bp_centre'][0],
        'b0_bp_spread': pp['bp_spread'][0],
    })
    raw_da = _make_array(x)
    c0, c1 = 29500, 30500
    norm_cut, cut_pp, method = normalize_cutout(x[:, :, c0:c1], hit_row, c0, c1, c0, full_data_array=raw_da)
    assert method == 'gulp' and cut_pp is not None
    assert norm_cut[:, 0, 30000 - c0].mean() > 30
    # Matches full-gulp normalization closely away from clipped outliers
    assert np.allclose(norm_cut[:, 0, :400], out[:, c0:c0 + 400], atol=0.15)


def test_moving_median_bandpass_noisy_sloped_edges():
    """ Noisy sloped spectrum keeps edge boxcar unbiased (no nearest-clamping noise pinning) """
    rng = np.random.default_rng(7)
    T, F = 16, 8192
    base = (1e6 + 5e5 * np.linspace(0.0, 1.0, F)).astype('float32')
    n_acc = max(1, int(round(2.0 * DT * DF)))
    data = (base[None, None, :] * (1.0 + rng.normal(0.0, 1.0, (T, 1, F)) / np.sqrt(n_acc))).astype('float32')
    da = normalize(_make_array(data), bandpass='moving_median', bandpass_window=625, noise='mad')
    spec_norm = cp.asnumpy(da.data.mean(axis=0)[0]) * np.sqrt(T)
    assert abs(float(spec_norm[:64].mean())) < 1.0
    assert abs(float(spec_norm[-64:].mean())) < 1.0
    assert np.max(np.abs(spec_norm[:64])) < 4.5
    assert np.max(np.abs(spec_norm[-64:])) < 4.5


def test_mad_robust_to_rfi():
    x = _noise(F=8192)
    x[:, :, ::50] *= 20                     # 2% of channels with strong RFI
    std_est = float(normalize(_make_array(x), noise='std').attrs['preprocess']['std'][0])
    mad_est = float(normalize(_make_array(x), noise='mad').attrs['preprocess']['std'][0])
    true = 100 / np.sqrt(100)
    assert abs(mad_est / true - 1) < 0.05
    assert std_est > 3 * true


def test_normalize_all_flagged_no_nan():
    d = normalize(_make_array(_noise()), mask=cp.ones(8192, dtype=bool))
    assert not bool(cp.isnan(d.data).any())


# --- block SK / hit features -----------------------------------------------------
def test_block_sk_noise_and_broadband():
    F = 16 * 8192
    x = _noise(F=F)
    rng = np.random.default_rng(5)
    # Broadband RFI with per-channel structure in subband 5 (raises spectral std/mean)
    x[:, :, 5 * 8192:6 * 8192] *= (1 + 0.1 * rng.normal(0, 1, (16, 1, 8192))).astype('float32')
    d = normalize(_make_array(x), bandpass='moving_average', noise='mad', bandpass_window=200000)
    blk = block_sk(d, n_chan_subband=8192, n_dilate=1)
    clean = np.delete(blk['blk_sk'][0], [4, 5, 6])
    assert np.allclose(clean, 1.0, atol=0.15)
    assert blk['bb_flag'][0, 5] and blk['bb_flag'][0, 4] and blk['bb_flag'][0, 6]     # dilated
    assert not blk['bb_flag'][0, 0]


def test_hit_features_sk_power_flags():
    x = _noise(F=4096)
    x[:, 0, 1000] += 500                    # steady tone: SK -> ~0
    rng = np.random.default_rng(1)
    x[::4, 0, 3000] += 2000                 # bursty: SK >> 1
    d = normalize(_make_array(x))
    mask = cp.zeros(4096, dtype=bool)
    mask[3000] = True
    hits = pd.DataFrame({'gulp_channel_idx': [1000, 3000, 2000], 'beam_idx': [0, 0, 0],
                         'drift_rate': [0.0, 0.0, 0.0], 'snr': [10.0, 10.0, 10.0]})
    hits = hit_features(hits, d, mask=mask)
    assert hits['hit_sk'][0] < 0.2
    assert hits['hit_sk'][1] > 3
    assert abs(hits['hit_sk'][2] - 1) < 0.6           # noise path
    assert hits['flag_frac'].tolist() == [0, 1, 0]
    sc = float(d.attrs['preprocess']['scale'][0, 1000])
    assert np.isclose(hits['power'][0], 10 * sc / 4)


def test_pipeline_adds_hit_columns():
    x = _noise(F=8192)
    x[:, 0, 4000] += 100
    d = _make_array(x, attrs={'nfpc': 4096, 'telescope_id': 6})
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
    assert np.isclose(h['duration'], 16 * DT)
    assert np.isclose(h['t_start'], Time('2025-01-01T00:00:00').mjd)
    assert h['blank_count'] == 1


# --- screening -------------------------------------------------------------------
def _hits_for_screen():
    return pd.DataFrame({'f_start': [800.0, 2250.0, 5000.0, 5000.0, 8200.0, 8200.0],
                         'drift_rate': [0.5, 0.5, 0.5, 0.0, 0.05, 0.5],
                         'snr': [20.0] * 6,
                         'hit_sk': [5.0, 1.0, 20.0, 1.0, 1.0, 1.0],
                         'blk_sk': [1.0, 1.0, 1.0, 1.0, 1.0, 3.0],
                         'in_bb_segment': [False, False, False, True, False, False]})


def test_screen_gbt_rules():
    h = screen_hits(_hits_for_screen(), 'gbt_seticore2', telescope='GBT')
    f = h['screen_flags'].tolist()
    assert f[0] == SCREEN_FLAGS['hit_sk']            # blc47 region: hit_sk_limit 3
    assert f[1] == SCREEN_FLAGS['region_reject']     # 2245-2255 MHz rejected
    assert f[2] == SCREEN_FLAGS['hit_sk']            # default limit 15
    assert f[3] == SCREEN_FLAGS['zero_drift_bb']     # zero drift in broadband segment
    assert f[4] == SCREEN_FLAGS['zero_drift_bb']     # blc00 region: zero-drift veto
    assert f[5] == SCREEN_FLAGS['blk_sk']
    assert h['screen_pass'].tolist() == [False] * 6


def test_screen_rules_check_telescope():
    h = screen_hits(_hits_for_screen(), 'gbt_seticore2', telescope='Parkes')
    assert h['screen_pass'].all()
    h = _hits_for_screen()
    h['telescope_id'] = 6
    assert not screen_hits(h, 'gbt_seticore2')['screen_pass'].any()


def test_screen_custom_rules_and_drop():
    rules = {'name': 'custom', 'defaults': {'drop_zero_drift': True, 'max_flag_frac': 0.5},
             'regions': [{'name': 'r', 'f_lo': 0, 'f_hi': 1000, 'reject': True, 'telescope': 'ATA'}]}
    h = pd.DataFrame({'f_start': [500.0, 500.0, 1500.0], 'drift_rate': [0.1, 0.0, 0.1],
                      'snr': [20.0] * 3, 'flag_frac': [0.0, 0.0, 0.9]})
    out = screen_hits(h, rules, telescope='GBT')     # ATA-only region does not apply
    assert out['screen_flags'].tolist() == [0, SCREEN_FLAGS['zero_drift'], SCREEN_FLAGS['flag_frac']]
    assert len(screen_hits(h, rules, telescope='ATA', drop=True)) == 0
    assert load_rules('gbt_seticore2')['telescope'] == 'GBT'


# --- writers ---------------------------------------------------------------------
def _writer_inputs(tmp_path):
    x = _noise(F=4096)
    d = _make_array(x, attrs={'nfpc': 2048, 'telescope_id': 6})
    from astropy.coordinates import SkyCoord
    d.attrs['sky_coord'] = SkyCoord('17h12m40s', '12d24m13s')
    hits = pd.DataFrame({'f_start': [1000.001, 1000.006], 'f_end': [1000.0011, 1000.0059],
                         'drift_rate': [0.3, -0.3], 'snr': [50.0, 30.0], 'channel_idx': [358, 2150],
                         'beam_idx': [0, 0], 'coarse_channel': [0, 1], 'coarse_channel_idx': [358, 102],
                         'power': [1.0, 2.0], 'hit_sk': [0.5, 1.2], 'blk_sk': [1.0, 1.1]})
    return d, hits, x


def test_write_dat(tmp_path):
    from hyperseti.io.hit_writers import write_dat
    d, hits, _ = _writer_inputs(tmp_path)
    fn = str(tmp_path / 'out.dat')
    write_dat(hits, fn, d, max_drift_rate=4.0)
    lines = open(fn).read().splitlines()
    assert lines[3] == '# Source:TEST'
    assert 'max_drift_rate:   4.000000' in lines[5]
    rows = [l.split('\t') for l in lines if not l.startswith('#')]
    assert len(rows) == 2 and all(len(r) == 12 for r in rows)
    assert rows[0][0] == '000001' and int(rows[1][5]) == 102 and int(rows[1][10]) == 1
    write_dat(hits, fn, d, extra_columns=True)
    rows = [l.split('\t') for l in open(fn).read().splitlines() if not l.startswith('#')]
    assert all(len(r) == 14 for r in rows)


def test_write_hits_capnp_roundtrip(tmp_path):
    pytest.importorskip('capnp')
    from hyperseti.io.hit_writers import write_hits_capnp, read_hits_capnp, drift_steps
    d, hits, x = _writer_inputs(tmp_path)
    fn = str(tmp_path / 'out.hits')
    write_hits_capnp(hits, fn, d, stamp_margin=10)
    r = read_hits_capnp(fn)
    assert len(r) == 2
    s, fb = r[1]['signal'], r[1]['filterbank']
    assert s['index'] == 102 and s['coarseChannel'] == 1 and np.isclose(s['snr'], 30.0)
    ds = drift_steps([-0.3], 16, DT, DF / 1e6)[0]
    assert s['driftSteps'] == ds
    assert fb['startChannel'] == min(102, 102 + ds) - 10 and fb['telescopeId'] == 6
    stamp = np.array(fb['data'], dtype='float32').reshape(16, fb['numChannels'])
    c0 = 2048 + fb['startChannel']
    assert np.array_equal(stamp, x[:, 0, c0:c0 + fb['numChannels']])


# --- cadence ---------------------------------------------------------------------
def _scan(hits, t_offset_s, is_on):
    return Scan(hits=pd.DataFrame(hits, columns=['f_start', 'drift_rate', 'snr']),
                tstart=60000.0 + t_offset_s / 86400, tsamp=DT, n_time=16, fch1=1000.0,
                foff=DF / 1e6, n_chan=2**20, is_on=is_on, source='A' if is_on else 'B')


def _drift_f(f0, drift, t):
    return f0 + drift * t / 1e6


def test_cadence_seticore_event():
    f0, drift = 1000.5, 0.2
    times = [0, 300, 600, 900, 1200, 1500]
    on = parse_cadence('ABACAD', 6)
    scans = [_scan([[_drift_f(f0, drift, t), drift, 30.0]] if is_on else [], t, is_on)
             for t, is_on in zip(times, on)]
    ev = find_events(scans)
    assert ev['event_id'].nunique() == 1 and sorted(ev['scan_idx']) == [0, 2, 4]

    # A hit near the path in an OFF scan vetoes the event
    scans[3] = _scan([[_drift_f(f0, drift, 900), drift, 12.0]], 900, False)
    assert len(find_events(scans)) == 0
    # ... unless it is below snr_off
    assert len(find_events(scans, snr_off=15)) > 0

    # Zero-drift hits are not events
    scans = [_scan([[f0, 0.0, 30.0]] if is_on else [], t, is_on) for t, is_on in zip(times, on)]
    assert len(find_events(scans)) == 0


def test_cadence_drift_tol():
    """ Drift changing between scans: fixed window misses, drift_tol recovers """
    f0, times, on = 1000.5, [0, 300, 600, 900, 1200, 1500], parse_cadence('ABACAD', 6)
    f_on = {0: f0, 600: _drift_f(f0, 0.2, 600) + 20 * DF / 1e6, 1200: _drift_f(f0, 0.2, 1200) + 40 * DF / 1e6}
    scans = [_scan([[f_on[t], 0.2, 30.0]] if is_on else [], t, is_on) for t, is_on in zip(times, on)]
    assert len(find_events(scans)) == 0
    assert find_events(scans, drift_tol=0.15)['event_id'].nunique() == 1


def test_cadence_custom_method():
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
