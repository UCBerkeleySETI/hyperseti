"""Drift plans: which drift rates to search (``dedoppler.plan``)."""
from __future__ import annotations

import numpy as np
from astropy import units as u

from ...core.data_array import DataArray
from ...utils.drift import calc_delta_dd, drift_denominator


def plan_stepped(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.ndarray:
    """Create dedoppler plan where step size doubles after N_time.

    The first N_time trials step by one channel, the next N_time by two, and so on,
    mirrored for negative shifts. The end points are always included.

    Args:
        N_time (int): Number of time samples (trials per stage).
        N_dopp_lower (int): Shift (channels) of the first trial.
        N_dopp_upper (int): Shift (channels) of the last trial. If below
            ``N_dopp_lower``, the plan is returned in descending order.

    Returns:
        np.ndarray: int32 total channel shifts, one per drift trial.
    """
    reverse = N_dopp_lower > N_dopp_upper
    lo, hi = (N_dopp_upper, N_dopp_lower) if reverse else (N_dopp_lower, N_dopp_upper)

    n_max = max(abs(lo), abs(hi))
    stages, step, curval = [], 1, 0
    while curval <= n_max:
        stages.append(np.arange(N_time, dtype='int64') * step + curval)
        curval += N_time * step
        step *= 2
    pos = np.concatenate(stages)
    grid = np.concatenate([-pos, pos])

    steps = grid[(grid >= lo) & (grid <= hi)]
    steps = np.unique(np.concatenate([steps, [lo, hi]])).astype('int32')
    if reverse:
        steps = steps[::-1]
    return steps


def plan_optimal(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.ndarray:
    """Basic dedoppler plan to check every possible integer drift trial.

    Args:
        N_time (int): Number of time samples (unused; kept for the plan interface).
        N_dopp_lower (int): Shift (channels) of the first trial.
        N_dopp_upper (int): Shift (channels) of the last trial. If below
            ``N_dopp_lower``, the plan is returned in descending order.

    Returns:
        np.ndarray: int32 total channel shifts, one per drift trial (inclusive range).
    """
    if N_dopp_upper >= N_dopp_lower:
        return np.arange(N_dopp_lower, N_dopp_upper + 1, dtype='int32')
    return np.arange(N_dopp_upper, N_dopp_lower + 1, dtype='int32')[::-1]


def plan_hybrid(N_time: int, N_dopp_lower: int, N_dopp_upper: int) -> np.ndarray:
    """Create dedoppler plan where step size doubles whenever the drift rate does.

    Trials step by one channel up to a drift of 4 channels per time sample, by two channels up
    to 8, by four up to 16, and so on. The step is therefore at most half of the smearing width.
    With the ``jetsum`` kernel and ``exact`` smearing, trials above 2 channels per time sample
    share most of their sums, so the plan is faster than ``plan_stepped`` although it has about
    twice as many trials. The end points are always included.

    Args:
        N_time (int): Number of time samples.
        N_dopp_lower (int): Shift (channels) of the first trial.
        N_dopp_upper (int): Shift (channels) of the last trial. If below
            ``N_dopp_lower``, the plan is returned in descending order.

    Returns:
        np.ndarray: int32 total channel shifts, one per drift trial.
    """
    shifts = plan_optimal(N_time, N_dopp_lower, N_dopp_upper)
    size, n_int = np.abs(shifts.astype('int64')), drift_denominator(N_time)
    step = np.ones_like(size)
    while (coarser := size >= 4 * step * n_int).any():      # 2, 4, 8, ... at 4, 8, 16, ... channels per sample
        step[coarser] *= 2
    keep = size % step == 0
    keep[[0, -1]] = True
    return shifts[keep]


PLANS = {'optimal': plan_optimal, 'stepped': plan_stepped, 'hybrid': plan_hybrid}


def _drift_trials(data_array: DataArray, max_dd: u.Quantity | float, min_dd: u.Quantity | float | str | None,
                  plan: str) -> np.ndarray:
    """Total channel shifts of the drift trials between min_dd and max_dd (see ``dedoppler``).

    Raises:
        ValueError: If ``plan`` is unknown, ``max_dd`` is negative with no ``min_dd``,
            ``min_dd > max_dd``, or no drift trials lie in the range.
    """
    if plan not in PLANS:
        raise ValueError(f"Unknown dedoppler plan '{plan}': expected one of {tuple(PLANS)}")

    max_dd = float(max_dd.to('Hz/s').value) if isinstance(max_dd, u.Quantity) else float(max_dd)
    if min_dd is None or (isinstance(min_dd, str) and min_dd == 'auto'):
        if max_dd < 0:
            raise ValueError(
                f"dedoppler: max_dd ({max_dd}) must be non-negative when min_dd is None "
                "(pass min_dd explicitly for asymmetric negative ranges)"
            )
        min_dd = -max_dd
    else:
        min_dd = float(min_dd.to('Hz/s').value) if isinstance(min_dd, u.Quantity) else float(min_dd)
    if min_dd > max_dd:
        raise ValueError(f"dedoppler: min_dd ({min_dd}) > max_dd ({max_dd})")

    # Whole numbers of steps inside the range; the small margin keeps end points that
    # fall short of a whole step only through rounding
    _, delta_dd = calc_delta_dd(data_array)
    last = int(np.floor(max_dd / abs(delta_dd) + 1e-9))
    first = int(np.ceil(min_dd / abs(delta_dd) - 1e-9))
    if first > last:
        raise ValueError(
            f"dedoppler: no drift trials lie inside [{min_dd}, {max_dd}] Hz/s "
            f"(|delta_dd|={abs(delta_dd):.6g} Hz/s)"
        )
    sign = 1 if delta_dd >= 0 else -1
    return PLANS[plan](data_array.shape[0], sign * first, sign * last)
