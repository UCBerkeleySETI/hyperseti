"""Tests of ``hitsearch.burst_search``, ``dedoppler.smearing_width`` and ``hyperseti.significance``."""
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time
from scipy import stats

from hyperseti.config import merge_config, resolve_config
from hyperseti.data_array import from_metadata
from hyperseti.gpu import HAS_CUPY, cp
from hyperseti.hits import merge_hits, yielding_hits
from hyperseti.significance import BURST_CUT, burst_lut, burst_sigma, sum_sigma

needs_gpu = pytest.mark.skipif(not HAS_CUPY, reason="needs CuPy")

N_TIME, N_CHAN, N_ACC = 16, 2**15, 102
TSAMP, FOFF = 18.253611008, -2.7939677238464355
DRIFT_STEP = abs(FOFF) / ((N_TIME - 1) * TSAMP)        # Hz/s for a shift of one channel
NEW_COLUMNS = {'sigma', 'is_burst', 'n_on', 'on_fraction'}


# ------------------------------------------------------------------ helpers
def make_noise(seed=1, n_beam=1, n_time=N_TIME):
    """Gamma noise with zero mean and unit variance, shape (time, beam, channel)."""
    g = np.random.default_rng(seed).standard_gamma(N_ACC, (n_time, n_beam, N_CHAN))
    return ((g - N_ACC) / np.sqrt(N_ACC)).astype('float32')


def add_tone(x, chan, shift, snr, on=range(N_TIME), beam=0):
    """Tone in one channel per row; ``snr`` is the S/N summed over the rows in which it is on."""
    on = np.asarray(on)
    for t in on:
        x[t, beam, chan + int(np.floor(shift * t / (N_TIME - 1) + 0.5))] += snr / np.sqrt(len(on))


def add_smeared_tone(x, chan, shift, snr):
    """Steady tone whose power in each row is spread evenly over the channels it crosses."""
    tau = (np.arange(200) + 0.5) / 200 - 0.5
    for t in range(N_TIME):
        rows = np.floor(chan + shift / (N_TIME - 1) * (t + tau) + 0.5).astype(int)
        np.add.at(x[t, 0], rows, snr / np.sqrt(N_TIME) / 200)


def to_data_array(x):
    return from_metadata(cp.asarray(x), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'), 'time_step': TSAMP * u.s, 'beam_id_start': 0, 'beam_id_step': 1,
        'frequency_start': 8421.0 * u.MHz, 'frequency_step': FOFF * u.Hz,
    })


def search(x, burst=True, set_values=None, **kwargs):
    from hyperseti.pipeline import GulpPipeline
    cfg = resolve_config('standard', normalize=False, **{'max_dd': 2.0, 'threshold': 10, **kwargs},
                         set_values={'hitsearch.burst_search.enabled': burst, **(set_values or {})})
    return GulpPipeline(to_data_array(x), cfg).run().sort_values('gulp_channel_idx', ignore_index=True)


# ------------------------------------------------------------------ significance (CPU)
def test_sum_sigma_is_the_gamma_tail():
    for snr, n_pix in ((3.0, 16), (6.0, 16), (10.0, 160)):
        a = N_ACC * n_pix
        p = stats.gamma.sf(a + snr * np.sqrt(a), a)
        assert sum_sigma(snr, N_ACC, n_pix) == pytest.approx(stats.norm.isf(p), abs=1e-6)
    # Nearly Gaussian for many accumulations, monotonic and finite where the probability underflows
    assert sum_sigma(8.0, 1e7, 16) == pytest.approx(8.0, abs=0.01)
    s = sum_sigma(np.geomspace(1, 1e5, 400), N_ACC, 16)
    assert np.isfinite(s).all() and (np.diff(s) > 0).all()


@pytest.mark.parametrize('n_time', [8, 16, 37])
def test_burst_sigma_matches_simulated_noise(n_time):
    z = (np.random.default_rng(5).standard_gamma(N_ACC, (4_000_000, n_time), dtype='f4') - N_ACC) / np.sqrt(N_ACC)
    score = np.maximum(z - BURST_CUT, 0).sum(axis=1) / np.sqrt(n_time)
    for target in (2.5, 3.0, 3.5):
        expected = stats.norm.sf(target) * len(z)
        found = np.sum(burst_sigma(score, N_ACC, n_time) >= target)
        assert abs(found - expected) < 4 * np.sqrt(expected) + 0.03 * expected


def test_burst_sigma_is_monotonic_and_follows_the_path_sum_when_bright():
    s = burst_sigma(np.geomspace(0.3, 1e4, 2000), N_ACC, 16)
    assert (np.diff(s) >= 0).all()
    # A steady tone well above the cut is as significant either way, but never more so in the burst score
    z = 40.0
    steady, pulsed = sum_sigma(4 * z, N_ACC, 16), burst_sigma(4 * (z - BURST_CUT), N_ACC, 16)
    assert steady - 1 < pulsed < steady
    lut = burst_lut(N_ACC, 16, BURST_CUT)
    assert np.interp(np.log2(3.7) + 2, np.linspace(0, 22, len(lut)), lut) == pytest.approx(
        float(burst_sigma(3.7, N_ACC, 16)), abs=0.01)


# ------------------------------------------------------------------ hit tables (CPU)
def _table(rows):
    return pd.DataFrame(rows, columns=['gulp_channel_idx', 'sigma', 'is_burst']).assign(beam_idx=0)


def test_yielding_hits():
    # A burst hit whose track crosses that of a stronger steady hit yields, others stay
    hits = _table([(1000, 50.0, False), (1100, 20.0, True), (3000, 20.0, True)])
    assert yielding_hits(hits, np.array([0, -200, 0]), np.ones(3)).tolist() == [False, True, False]
    # The other way round, the steady hit yields, unless both are about equal
    hits = _table([(1000, 10.0, False), (1001, 12.0, True)])
    assert yielding_hits(hits, np.zeros(2), np.ones(2)).tolist() == [True, False]
    hits = _table([(1000, 10.0, False), (1001, 10.5, True)])
    assert yielding_hits(hits, np.zeros(2), np.ones(2)).tolist() == [False, True]
    # Path-sum hits never yield to each other, nor hits to those of another beam
    hits = _table([(1000, 50.0, False), (1001, 20.0, False)])
    assert not yielding_hits(hits, np.zeros(2), np.ones(2)).any()
    hits = _table([(1000, 50.0, False), (1001, 20.0, True)]).assign(beam_idx=[0, 1])
    assert not yielding_hits(hits, np.zeros(2), np.ones(2)).any()


def test_merge_hits_ranks_by_the_given_column():
    hits = pd.DataFrame({'snr': [9.0, 5.0], 'sigma': [8.0, 12.0], 'driftrate_idx': [3, 3],
                         'channel_idx': [100, 101], 'boxcar_size': [1, 1]})
    assert merge_hits(hits)['snr'].tolist() == [9.0]
    assert merge_hits(hits, rank_col='sigma')['snr'].tolist() == [5.0]


# ------------------------------------------------------------------ configuration (CPU)
def test_config():
    cfg = merge_config({})
    assert cfg['hitsearch']['burst_search'] == {'enabled': False, 'cut': 2.2, 'flatten': 128, 'threshold': 'auto'}
    assert cfg['dedoppler']['smearing_width'] == 'next'
    for bad in ({'hitsearch': {'burst_search': {'enabled': True, 'cut': 0}}},
                {'dedoppler': {'smearing_width': 'ceil'}}):
        with pytest.raises(ValueError):
            merge_config(bad)


# ------------------------------------------------------------------ search (GPU)
@needs_gpu
@pytest.mark.parametrize('n_beam', [1, 2])
def test_kernel_matches_brute_force(n_beam):
    from hyperseti.kernels.burst_search import BurstMan, box_starts, smear_width
    x = make_noise(n_beam=n_beam)[:, :, :2000]
    shifts = np.array([0, 1, -1, 7, -8, 22, 23, -40, 75, -97])
    man = BurstMan()
    man.init(x.shape, shifts, N_ACC)
    best, trial = (cp.asnumpy(a) for a in man.execute(cp.asarray(x)))
    width, start = smear_width(shifts, N_TIME), box_starts(shifts, N_TIME)
    assert width.tolist() == [1, 1, 1, 1, 1, 2, 2, 3, 6, 7]
    sigma = np.zeros((len(shifts), n_beam, x.shape[2]))
    padded = np.pad(x, ((0, 0), (0, 0), (200, 200)))
    for i in range(len(shifts)):
        score = 0
        for t in range(N_TIME):
            c = np.arange(x.shape[2]) + 200 + start[i, t]
            z = sum(padded[t][:, c + k] for k in range(width[i])) / np.sqrt(width[i])
            # The kernel leaves out boxes that start below channel 0
            score = score + np.where(c < 200, 0, np.maximum(z - BURST_CUT, 0))
        sigma[i] = burst_sigma(score / 4, N_ACC * width[i], N_TIME)
        sigma[i][score / 4 <= 0.25] = 0
    np.testing.assert_allclose(best, sigma.max(axis=0), atol=0.02)
    clear = np.partition(sigma, -2, axis=0)[-2] < sigma.max(axis=0) - 0.05        # no ties
    assert clear.sum() > 300
    np.testing.assert_array_equal(trial[clear], sigma.argmax(axis=0)[clear])


@needs_gpu
@pytest.mark.parametrize('kernel', ['ddsk', 'dedoppler', 'jetsum'])
def test_finds_tone_that_is_partly_on(kernel):
    if kernel == 'jetsum':
        pytest.importorskip('jetsum')
    x = make_noise()
    add_tone(x, 8000, 12, 20.0, on=(3, 4, 11))
    add_tone(x, 20000, -45, 25.0)
    plain, both = search(x, burst=False, kernel=kernel), search(x, kernel=kernel)
    assert plain['gulp_channel_idx'].tolist() == pytest.approx([20000], abs=2)
    assert both['gulp_channel_idx'].tolist() == pytest.approx([8000, 20000], abs=3)
    assert both['is_burst'].tolist() == [True, False]
    pulsed, steady = both.iloc[0], both.iloc[1]
    assert pulsed['n_on'] in (3, 4) and pulsed['on_fraction'] < 0.35 < 0.7 < steady['on_fraction']
    assert pulsed['snr'] < 10 < pulsed['sigma'] and steady['sigma'] < steady['snr']


@needs_gpu
def test_off_by_default_and_steady_hits_unchanged():
    x = make_noise()
    for i, (shift, snr) in enumerate([(0, 15), (10, 40), (-30, 25), (60, 40), (-90, 100)]):
        add_smeared_tone(x, 3000 + 5000 * i, shift, snr)
    plain, both = search(x, burst=False), search(x)
    assert not NEW_COLUMNS & set(plain.columns) and NEW_COLUMNS <= set(both.columns)
    assert len(plain) >= 5 and not both['is_burst'].any()
    shared = [c for c in plain.columns if c != 'n_blank']
    pd.testing.assert_frame_equal(plain[shared], both[shared])


@needs_gpu
def test_burst_next_to_bright_steady_tone_is_found_after_blanking():
    x = make_noise()
    add_tone(x, 9000, 0, 300.0)
    add_tone(x, 9100, -60, 25.0, on=(0, 1, 2))
    hits = search(x)
    assert (hits['is_burst'] & (hits['gulp_channel_idx'] - 9100).abs().le(4)).sum() == 1
    assert (~hits['is_burst'] & (hits['gulp_channel_idx'] == 9000)).sum() == 1


@needs_gpu
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_bad_sample_does_not_hide_a_burst(bad):
    x = make_noise()
    add_tone(x, 8000, 0, 22.0, on=(3, 4, 11))
    x[7, 0, 8000] = bad
    hits = search(x)
    assert (hits['is_burst'] & (hits['gulp_channel_idx'] - 8000).abs().le(3)).any()


@needs_gpu
def test_wider_smearing_width_recovers_more():
    from hyperseti.pipeline import GulpPipeline
    x = np.zeros((N_TIME, 1, N_CHAN), dtype='float32')
    add_smeared_tone(x, 9000, 27, 160)                  # 1.8 channels per time sample
    snr = {}
    for width in ('floor', 'nearest', 'next'):
        cfg = resolve_config('standard', kernel='ddsk', normalize=False, max_dd=2.0, threshold=10, n_blank=1,
                             set_values={'dedoppler.smearing_width': width})        # jetsum does not use it
        snr[width] = GulpPipeline(to_data_array(x), cfg).run()['snr'].max()
    assert min(snr['nearest'], snr['next']) > 1.1 * snr['floor']
    assert snr['next'] >= snr['nearest']


@needs_gpu
def test_flatten_rows_removes_broadband_pulses_only():
    from hyperseti.kernels.burst_search import flatten_rows
    x = cp.asarray(np.random.default_rng(4).standard_normal((N_TIME, 1, 4096)).astype('float32'))
    assert flatten_rows(x, 128) is x                        # noise is left alone
    y = x.copy()
    y[5, 0, 1024:2048] = 4 * y[5, 0, 1024:2048] + 3         # a pulse eight blocks wide
    y[:, 0, 3000] += 30                                     # and a steady tone elsewhere
    out = flatten_rows(y, 128)
    pulse = cp.asnumpy(out[5, 0, 1024:2048])
    assert abs(np.median(pulse)) < 0.3 and pulse.std() < 1.3
    other = cp.ones(y.shape, dtype=bool)
    other[5, 0, 1024:2048] = False
    assert bool((out[other] == y[other]).all())
