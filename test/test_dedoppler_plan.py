from hyperseti.processing.dedoppler import plan_hybrid, plan_optimal, plan_stepped, dedoppler
from hyperseti.core.data_array import from_metadata
from astropy import units as u
from astropy.time import Time
import cupy as cp
import numpy as np
import pytest

def test_plan_optimal():
    """ Test that plan_full() works as intended """ 
    assert len(plan_optimal(16, -500, 500)) == 1001
    assert len(plan_optimal(16, 0, 500)) == 501
    assert len(plan_optimal(16, -500, 0)) == 501
    assert np.allclose(plan_optimal(16, -500, 0), plan_optimal(16, 0, -500)[::-1])

def test_plan_stepped():
    """ Test that plan_stepped() works as intended """
    # Check generating lower -> 0 and upper -> 0 separately gives same
    # result as generating from lower -> upper
    ps_full  = plan_stepped(16, -500, 500)
    ps_lower = plan_stepped(16, -500, 0)
    ps_upper = plan_stepped(16, 0, 500)
    assert np.allclose(ps_lower, ps_full[:len(ps_lower)])
    assert np.allclose(ps_upper, ps_full[len(ps_lower)-1:])

    # Check that it works if non-zero starts are given: trials stay within
    # [100, 300], include both limits, and keep the stepped spacing in between
    ps_nonzero_start = plan_stepped(16, 100, 300)
    assert ps_nonzero_start[0] == 100
    assert ps_nonzero_start[-1] == 300
    assert np.array_equal(ps_nonzero_start[:4], [100, 104, 108, 112])
    assert np.array_equal(ps_nonzero_start[-3:], [272, 288, 300])
    assert ps_nonzero_start.shape[0] == 24
    
    # Check that lower > upper gives reversed output
    assert np.allclose(plan_stepped(16, 0, -500), plan_stepped(16, -500, 0)[::-1])
    assert np.allclose(plan_stepped(16, 100, 500), plan_stepped(16, 500, 100)[::-1])
    
def _stepped_reference_grid(N_time, n_max):
    """ Unclipped stepped grid (0..N_time-1 step 1, then step 2, 4, ...) up to n_max """
    vals, step, curval = [], 1, 0
    while curval <= n_max:
        vals.extend(curval + step * i for i in range(N_time))
        curval += N_time * step
        step *= 2
    vals = np.array(vals)
    return np.union1d(-vals, vals)


def test_plan_stepped_within_limits():
    """ Regression: plan_stepped() must never search beyond the requested limits.

    Previously the last doubling stage was appended in full, so the plan could
    run to nearly twice the limit. GBT Voyager file (N_time=16,
    delta_dd=-0.009566 Hz/s) with max_dd=5 Hz/s gives N_dopp=+/-522, and the
    old plan reached +/-976 channels = +/-9.34 Hz/s.
    """
    N_time, delta_dd, max_dd = 16, -0.009566, 5.0
    N_dopp_upper = int(max_dd / delta_dd)    # -522 (negative foff)
    N_dopp_lower = int(-max_dd / delta_dd)   # +522
    assert (N_dopp_upper, N_dopp_lower) == (-522, 522)

    for lower, upper in ((N_dopp_lower, N_dopp_upper),    # negative foff
                         (N_dopp_upper, N_dopp_lower)):   # positive foff
        ps = plan_stepped(N_time, lower, upper)
        assert ps.dtype == np.int32
        assert np.max(np.abs(ps)) == 522
        assert np.max(np.abs(ps * delta_dd)) <= max_dd
        # both limits are searched, so coverage reaches max_dd
        assert ps[0] == lower and ps[-1] == upper
        # monotonic in the requested direction, no duplicates
        d = np.diff(ps.astype('int64'))
        assert np.all(d > 0) if upper > lower else np.all(d < 0)
        # every trial inside the range is the same as the unclipped stepped grid
        ref = _stepped_reference_grid(N_time, 1000)
        ref = ref[np.abs(ref) <= 522]
        assert np.array_equal(np.setdiff1d(ps, [-522, 522]), ref)

    # Asymmetric (positive) range for positive foff: N_dopp in [0, 522]
    ps = plan_stepped(N_time, 0, 522)
    assert ps[0] == 0 and ps[-1] == 522
    assert np.all((ps >= 0) & (ps <= 522))
    assert np.array_equal(ps[-3:], [480, 496, 522])

    # Range ending exactly on a stage boundary is unchanged: no extra trial
    ps = plan_stepped(N_time, -15, 15)
    assert np.array_equal(ps, np.arange(-15, 16))

    # Zero range gives a single zero-drift trial
    assert np.array_equal(plan_stepped(N_time, 0, 0), [0])


def test_plan_hybrid():
    """ The step doubles at 4, 8, 16, ... channels per time sample, and the limits are included """
    ps = plan_hybrid(16, -391, 391)
    assert ps.dtype == np.int32 and len(ps) == 279
    assert np.array_equal(ps, -ps[::-1])
    for lo, hi, step in ((0, 60, 1), (60, 120, 2), (120, 240, 4), (240, 384, 8)):
        assert np.array_equal(ps[(ps >= lo) & (ps <= hi)], np.arange(lo, hi + 1, step))
    assert np.array_equal(ps[ps > 384], [391])
    # Any range is a part of the full plan, plus its end points, in either order
    for lower, upper in ((0, 391), (99, 131), (-391, -7), (-70, 263)):
        part = plan_hybrid(16, lower, upper)
        assert np.array_equal(part, np.union1d(ps[(ps >= lower) & (ps <= upper)], [lower, upper]))
        assert np.array_equal(plan_hybrid(16, upper, lower), part[::-1])
    assert np.array_equal(plan_hybrid(16, 0, 0), [0])
    assert plan_hybrid(1, -3, 3).tolist() == [-3, -2, -1, 0, 1, 2, 3]


def _drifting_tone(foff_hz, drift_hz_s, n_time=32, n_chan=1024, f0_chan=500):
    """ DataArray with one tone drifting at drift_hz_s (physical frequency drift) """
    d = np.zeros((n_time, 1, n_chan), dtype='float32')
    for t in range(n_time):
        d[t, 0, f0_chan + int(np.floor(drift_hz_s * t / foff_hz + 0.5))] = 10
    md = {'frequency_start': 1000 * u.MHz, 'time_start': Time('2026-01-01'),
          'time_step': 1.0 * u.s, 'frequency_step': foff_hz * u.Hz,
          'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(cp.asarray(d), md)


@pytest.mark.parametrize('plan', ['stepped', 'optimal', 'hybrid'])
@pytest.mark.parametrize('foff', [1.0, -1.0])
def test_dedoppler_drift_range(foff, plan):
    """ dedoppler() searches exactly [min_dd, max_dd] for either sign of foff.

    Regression: with foff < 0 the shifts were sign-flipped after planning, so an
    asymmetric request such as [0, 1] Hz/s searched [-1, 0] Hz/s instead.
    """
    delta_dd = abs(foff) / 32   # 32 x 1 s integrations
    for min_dd, max_dd in ((-0.75, 0.75), (0.0, 0.75), (-0.75, 0.0), (0.2, 0.75)):
        da = _drifting_tone(foff, 0.5)
        out = dedoppler(da, max_dd=max_dd, min_dd=min_dd, plan=plan)
        dr = cp.asnumpy(out.drift_rate.data)
        # never outside the requested range, and reaches it to within one trial
        assert dr.min() >= min_dd - 1e-9 and dr.max() <= max_dd + 1e-9
        assert dr.min() < min_dd + delta_dd and dr.max() > max_dd - delta_dd
        # drift_rate axis is ascending whatever the sign of foff
        assert np.all(np.diff(dr) > 0)
        # tone at +0.5 Hz/s is recovered whenever it is inside the range
        if min_dd <= 0.5 <= max_dd:
            i_dr = np.unravel_index(np.argmax(cp.asnumpy(out.data)), out.data.shape)[0]
            assert abs(dr[i_dr] - 0.5) <= 1.01 * delta_dd


if __name__ == "__main__":
    test_plan_optimal()
    test_plan_stepped()
    test_plan_stepped_within_limits()
    test_plan_hybrid()
