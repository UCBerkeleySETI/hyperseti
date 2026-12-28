"""Tests of the joint search of ON scans (``hyperseti.cadence_stack``)."""
import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.data_array import from_metadata
from hyperseti.gpu import HAS_CUPY, cp
from hyperseti.significance import median_offset, sum_sigma

pytestmark = pytest.mark.skipif(not HAS_CUPY, reason="needs CuPy")

N_TIME, N_CHAN, N_ACC = 16, 2**15, 102
TSAMP, FOFF = 18.253611008, -2.7939677238464355
EPOCH = np.arange(6) * 330.0 / TSAMP        # start of each scan in samples
ON = (0, 2, 4)


# ------------------------------------------------------------------ helpers
def make_scans(tones, seed=1):
    """Raw power of six scans. tones: (channel at the start, channels/sample, channels/sample^2, S/N per scan)."""
    rng = np.random.default_rng(seed)
    scans = []
    for s in range(6):
        x = rng.standard_gamma(N_ACC, (N_TIME, 1, N_CHAN)) / N_ACC * 1e9
        for chan, slope, curve, snr in tones:
            t = EPOCH[s] + np.arange(N_TIME)
            at = np.rint(chan + slope * t + curve * t * t / 2).astype(int)
            x[np.arange(N_TIME), 0, at] += snr[s] / np.sqrt(N_TIME) * 1e9 / np.sqrt(N_ACC)
        scans.append(from_metadata(x.astype('float32'), {
            'dims': ('time', 'beam_id', 'frequency'), 'time_start': Time(59046.0 + s * 330.0 / 86400, format='mjd'),
            'time_step': TSAMP * u.s, 'beam_id_start': 0, 'beam_id_step': 1,
            'frequency_start': 1400.0 * u.MHz, 'frequency_step': FOFF * u.Hz}))
    return scans


def on_off(on, off=0.0):
    return [on if s in ON else off for s in range(6)]


def search(tones, seed=1, **stack):
    from hyperseti.cadence_stack import stack_cadence
    return stack_cadence(make_scans(tones, seed), stack=stack, max_dd=1.0, threshold=10, plan='stepped')


def near(table, tone, tol=4):
    """Rows of a table whose track passes the tone in the middle of the reference scan (scan 2)."""
    t = EPOCH[2] + (N_TIME - 1) / 2
    return table[(table['channel'] - (tone[0] + tone[1] * t + tone[2] * t * t / 2)).abs() <= tol]


# ------------------------------------------------------------------ joint search kernel
def test_kernel_matches_direct_sums():
    """The kernel's score is the sum of the path it reports, for each scan and channel."""
    from hyperseti.kernels.burst_search import box_starts
    from hyperseti.kernels.stack_search import StackMan
    rng = np.random.default_rng(3)
    x = [cp.asarray(rng.standard_normal((N_TIME, 4000)), dtype='f4') for _ in range(3)]
    epoch = np.array([-36.0, 0.0, 36.0])
    man = StackMan()
    man.init(4000, N_TIME, epoch, 0.9, 0.001, N_ACC)        # slopes below 1: single channels
    sigma, arg = (cp.asnumpy(a).copy() for a in man.execute(x, least=-100.0))
    data = [cp.asnumpy(a) for a in x]
    t, last = np.arange(N_TIME), N_TIME - 1
    for f in (1500, 2000, 2222):
        j, c = divmod(int(arg[f]), len(man.dd))
        slope, total = man.trials[j] / last, 0.0
        for d, e in zip((data[1], data[0], data[2]), (0.0, -36.0, 36.0)):
            q = man.trials[j] if e == 0 else man.trials[j] + round((man.dd[c] + man.aa[c] * e) * last)
            mid = f + slope * last / 2 + (slope + man.dd[c]) * e + man.aa[c] * e * e / 2
            start = f if e == 0 else f + int(np.rint(mid - q / last * last / 2 - f))
            total += d[t, start + box_starts([q], N_TIME)[0]].sum()
        assert sigma[f] == pytest.approx(sum_sigma(total / 48 ** 0.5, N_ACC, 48), abs=0.02)


# ------------------------------------------------------------------ search
def test_finds_tone_below_the_single_scan_threshold():
    tone = (15000, 0.9, 0.001, on_off(6.5))
    r = search([tone])
    assert all(len(s.hits) == 0 for s in r.scans)
    found = near(r.candidates, tone)
    assert len(found) == 1 and len(r.candidates) == 1
    t = found.iloc[0]
    assert t['is_weak'] and t['snr'] == pytest.approx(6.5 * 3 ** 0.5, abs=2.5)
    assert t['slope'] == pytest.approx(tone[1] + tone[2] * (EPOCH[2] + 7.5), abs=0.05)
    assert len(r.control[r.control['reason'] == '']) == 0
    ev = r.to_events()
    assert ev['scan_idx'].tolist() == list(ON)
    chan = (ev['f_start'].to_numpy() - 1400.0) * 1e6 / FOFF
    want = [tone[0] + tone[1] * e + tone[2] * e * e / 2 for e in EPOCH[list(ON)]]
    np.testing.assert_allclose(chan, want, atol=4)


@pytest.mark.parametrize('tone, reason', [
    ((15000, 0.9, 0.0, on_off(20.0, 20.0)), 'off'),
    ((15000, 0.9, 0.0, on_off(10.0, 2.7)), 'off_joint'),
    ((15000, 0.0, 0.0, on_off(20.0)), 'zero_drift'),
    ((15000, 0.9, 0.0, [30.0, 0, 0, 0, 0, 0]), 'rest'),
    ((15000, 0.9, 0.0, [40.0, 0, 30.0, 0, 5.0, 0]), 'unsteady'),
])
def test_interference_is_rejected_with_a_reason(tone, reason):
    r = search([tone])
    assert len(near(r.candidates, tone)) == 0
    assert reason in set(near(r.tracks, tone)['reason'])


def test_bright_tone_is_reported_once():
    tone = (15000, -0.6, 0.0, on_off(80.0))
    r = search([tone])
    assert len(near(r.candidates, tone)) == 1 and len(r.candidates) == 1
    assert not r.candidates['is_weak'].iloc[0]
    assert all(len(r.scans[s].hits) == 1 for s in ON)


def test_lines_next_to_a_carrier_are_kept():
    """Sidebands raise parallel tracks, which is not the uneven noise that `scatter` rejects."""
    tones = [(15000 + 60 * k, 0.9, 0.0, on_off(6.5)) for k in range(-1, 2)]
    r = search(tones)
    assert all(len(near(r.candidates, tone)) == 1 for tone in tones)


def test_flatten_removes_most_candidates_from_broadband_pulses():
    """Short pulses during the ON scans only, which raise the spread and not the level. A few can remain."""
    from hyperseti.cadence_stack import stack_cadence
    n = {}
    for flatten in (0, 128):
        scans = make_scans([])
        for s in ON:
            x = np.array(scans[s].data)
            pulse = x[[3, 9], 0, 12000:18000]
            x[[3, 9], 0, 12000:18000] = 1e9 + 5 * (pulse - 1e9)
            scans[s].data = x
        r = stack_cadence(scans, stack={'flatten': flatten, 'control': False}, max_dd=1.0, threshold=10, plan='stepped')
        n[flatten] = len(r.candidates)
    assert n[0] > 20 and n[128] <= 2


def test_control_can_be_switched_off_and_arguments_are_checked():
    from hyperseti.cadence_stack import stack_cadence
    assert search([], control=False).control is None
    scans = make_scans([])
    with pytest.raises(ValueError, match='two ON scans'):
        stack_cadence(scans[:2], pattern='AB')
    with pytest.raises(TypeError, match='unknown arguments'):
        stack_cadence(scans, gulp_size=1024)


def test_zero_mean_noise():
    from hyperseti.kernels.burst_search import zero_mean_noise
    g = np.random.default_rng(2).standard_gamma(N_ACC, (N_TIME, 1, 2**18))
    x = (g - np.median(g)) / np.sqrt(N_ACC)
    assert x.mean() == pytest.approx(median_offset(N_ACC), abs=0.003)
    x[3, 0, :500] = 0                                       # blanked samples stay zero
    y = zero_mean_noise(cp.asarray(x, dtype='f4'), N_ACC)
    assert abs(float(y.mean())) < 0.01 and not bool(y[3, 0, :500].any())
