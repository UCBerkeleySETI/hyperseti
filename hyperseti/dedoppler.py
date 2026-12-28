from __future__ import annotations

from copy import deepcopy
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u

from .data_array import DataArray
from .dimension_scale import ArrayBasedDimensionScale
from .filter import apply_boxcar
from .gpu import array_module, cp, require_cupy, to_numpy
from .log import get_logger

logger = get_logger('hyperseti.dedoppler')

if TYPE_CHECKING:
    from .kernels.dedoppler import DedopplerMan
    from .kernels.smear_corr import SmearCorrMan


def drift_denominator(n_time: int) -> int:
    """Number of sample intervals a drift path spans: max(n_time - 1, 1).

    hyperseti defines a drift path by its total channel shift between the centres of the
    first and last time samples, which are (n_time - 1) * tsamp apart. The drift-rate grid
    step is therefore foff / ((n_time - 1) * tsamp), as in bliss and the Taylor-tree codes
    (which use their padded length). Every integer shift then ends on a distinct channel,
    and the reported drift rate is the slope of the path that was summed.

    Args:
        n_time (int): Number of time samples.

    Returns:
        int: Number of sample intervals, at least 1.
    """
    return max(int(n_time) - 1, 1)


def drift_offsets(shift: int | np.ndarray | cp.ndarray, t: int | np.ndarray | cp.ndarray,
                  n_time: int, xp: ModuleType = np) -> np.ndarray | cp.ndarray:
    """Channel offset of a drift path at timestep(s) t: round(shift * t / (n_time - 1)).

    Rounded half away from zero, so paths are symmetric in the sign of the shift. This is
    the single definition used by the dedoppler, blanking and hit-feature kernels.

    Args:
        shift (int or array): Total channel shift between first and last time samples.
        t (int or array): Timestep index(es); broadcast against ``shift``.
        n_time (int): Number of timesteps.
        xp (module): Array module (numpy or cupy).

    Returns:
        np.ndarray | cp.ndarray: int64 channel offset(s), from module ``xp``.
    """
    den = drift_denominator(n_time)
    shift = xp.asarray(shift, dtype='int64')
    t = xp.asarray(t, dtype='int64')
    return xp.sign(shift) * ((xp.abs(shift) * t + den // 2) // den)


def drift_to_shift(drift_rate: float | np.ndarray, n_time: int, tsamp_s: float,
                   foff_hz: float) -> np.ndarray:
    """Convert drift rate(s) in Hz/s to total channel shift(s) over the drift path.

    Args:
        drift_rate (float or array): Drift rate(s) in Hz/s.
        n_time (int): Number of time samples.
        tsamp_s (float): Time sample length in s.
        foff_hz (float): Channel width in Hz (signed).

    Returns:
        np.ndarray: int64 shift(s) in channels between the first and last time samples,
        rounded to the nearest integer (0-d for scalar input).
    """
    return np.round(np.asarray(drift_rate, dtype='float64') * drift_denominator(n_time) * tsamp_s / foff_hz
                    ).astype('int64')


def calc_delta_dd(data_array: DataArray) -> tuple[float, float]:
    """Compute minimum dedoppler drift delta (step size) for a given array.

    Args:
        data_array (DataArray): Data array with (time, beam_id, frequency) axes

    Returns:
        (float, float): ``(path_len, delta_dd)``. ``path_len`` is the time between the
        first and last sample centres, (N - 1) * tsamp, in s; ``delta_dd`` is the minimum
        step size in dedoppler space, foff / path_len, in Hz/s (signed like foff).
    """
    n_time = data_array.shape[data_array.dims.index('time')] if 'time' in data_array.dims else data_array.shape[0]
    path_len = drift_denominator(n_time) * data_array.time.step.to('s').value
    delta_dd = data_array.frequency.step.to('Hz').value / path_len
    return path_len, delta_dd


def calc_ndrift(data_array: DataArray, max_dd: u.Quantity | float) -> int:
    """Calculate the number of channels a drifting signal will cross.

    Args:
        data_array (DataArray): Data array with 'frequency' and 'time' dimensions
        max_dd (astropy.units.Quantity or float): Maximum drift rate (Hz/s)

    Returns:
        int: Number of frequency channels spanned at drift rate max_dd (rounded up)
        between the first and last time samples.
    """
    deltaf = data_array.frequency.step.to('Hz').value
    deltat = data_array.time.step.to('s').value
    max_dd = max_dd.to('Hz/s').value if isinstance(max_dd, u.Quantity) else max_dd
    n_int = drift_denominator(data_array.shape[0])
    return int(np.ceil(np.abs(deltat * n_int * max_dd / deltaf)))


def apply_boxcar_drift(data_array: DataArray) -> DataArray:
    """Apply boxcar filter to compensate for doppler smearing (reference implementation).

    The pipeline uses the SmearCorrMan kernel via apply_matched_filter(); this slower
    version is kept for tests and for comparison. Each drift row is filtered with a
    boxcar of its smearing width (channels drifted per time sample, truncated).

    Args:
        data_array (DataArray): Dedoppler array (drift_rate, beam_id, frequency) on the
            GPU, with ``integration_time`` and ``n_integration`` attrs. Modified in place.

    Returns:
        DataArray: ``data_array``, filtered.
    """
    cupy = require_cupy("apply_boxcar_drift")

    logger.debug("apply_boxcar_drift: Applying moving average based on drift rate.")
    attrs = data_array.attrs
    drates = cupy.asarray(np.asarray(data_array.drift_rate))
    df = float(data_array.frequency.step.to('Hz').value)
    dt = float(attrs['integration_time'].to('s').value) / attrs['n_integration']

    smearing_nchan = cupy.floor(cupy.abs(dt * drates / df) + 1e-9).astype('int32')
    boxcars = map(int, list(cupy.asnumpy(cupy.unique(smearing_nchan))))
    for boxcar_size in boxcars:
        idxs = cupy.where(smearing_nchan == boxcar_size)
        logger.debug(f"boxcar_size: {boxcar_size}, dedopp idxs: {idxs}")
        if boxcar_size > 1:
            data_array.data[idxs] = apply_boxcar(
                data_array.data[idxs], boxcar_size=boxcar_size, axis=2, mode='gaussian'
            )
    return data_array


def apply_matched_filter(dedopp_array: DataArray, boxcar_size: int = 1, smear: bool = False,
                         mm_sc: SmearCorrMan | None = None) -> DataArray:
    """Filter a dedoppler plane along frequency for signal width and doppler smearing.

    Boxcar filtering along frequency commutes with the dedoppler shift-and-sum, so a
    signal-width boxcar applied to the dedoppler output gives the same result as one
    applied to the input, without rerunning the dedoppler for every width. The width
    boxcar (B channels) and the per-drift smearing boxcar (S channels) are applied as
    one filter, their convolution, normalised by sqrt(sum of squared weights) so that
    noise stays at unit variance and S/N stays calibrated (see boxcar_smear_sumsq).

    Args:
        dedopp_array (DataArray): Unfiltered dedoppler output (drift_rate, beam_id, frequency).
                                  It is not modified.
        boxcar_size (int): Signal-width boxcar in channels (1 = none).
        smear (bool): Apply the smearing correction.
        mm_sc (SmearCorrMan): Optional kernel manager (its workspace holds the output).

    Returns:
        DataArray: Filtered array. When boxcar_size <= 1 and smear is False this is
        dedopp_array itself.
    """
    boxcar_size = int(boxcar_size or 1)
    if boxcar_size <= 1 and not smear:
        return dedopp_array

    require_cupy("apply_matched_filter")
    from .kernels.smear_corr import SmearCorrMan

    attrs = dict(dedopp_array.attrs)
    attrs['boxcar_size'] = boxcar_size
    attrs['smearing_corr'] = bool(smear)
    out = DataArray(
        dedopp_array.data, dedopp_array.dims, dedopp_array.scales, attrs,
        units=dedopp_array.units, slice_info=dedopp_array.slice_info,
        parent_shape=dedopp_array.parent_shape,
    )
    scman = mm_sc if isinstance(mm_sc, SmearCorrMan) else SmearCorrMan()
    scman.init(*dedopp_array.shape)
    return scman.execute(out, boxcar_size=boxcar_size, smear=smear)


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


def _wrap_dedopp(data: np.ndarray | cp.ndarray, data_array: DataArray, dd_shifts: np.ndarray,
                 boxcar_size: int = 1) -> DataArray:
    """DataArray (drift_rate, beam_id, frequency) for a dedoppler plane computed from ``data_array``."""
    _, delta_dd = calc_delta_dd(data_array)
    scales = {
        # Adding 0.0 turns a drift rate of -0.0 into 0.0
        'drift_rate': ArrayBasedDimensionScale('drift_rate', dd_shifts * delta_dd + 0.0, 'Hz/s'),
        'beam_id': data_array.beam_id,
        'frequency': data_array.frequency,
    }
    # Exclude large GPU preprocess arrays when copying metadata to dedoppler output
    attrs = {k: deepcopy(v) for k, v in data_array.attrs.items() if k != 'preprocess'}
    attrs.update(
        boxcar_size=boxcar_size,
        smearing_corr=False,
        n_integration=data_array.shape[0],
        integration_time=data_array.time.elapsed,
        time_start=data_array.time.time_start,
    )
    return DataArray(
        data, ('drift_rate', 'beam_id', 'frequency'), scales, attrs,
        units=data_array.units, slice_info=data_array.slice_info, parent_shape=data_array.parent_shape,
    )


def drift_grid(data_array: DataArray, max_dd: u.Quantity | float, min_dd: u.Quantity | float | None = None,
               plan: str = 'stepped') -> DataArray:
    """Axes and metadata of the dedoppler plane of ``data_array``, without the plane.

    For searches that report the best trials without storing the plane (``dedoppler.kernel: jetsum``).

    Args:
        data_array (DataArray): Data on the GPU, shape (time, beam_id, frequency).
        max_dd (Quantity or float): Maximum drift rate in Hz/s.
        min_dd (Quantity, float or None): Minimum drift rate in Hz/s (default ``-|max_dd|``).
        plan (str): ``'hybrid'``, ``'stepped'`` or ``'optimal'``.

    Returns:
        DataArray: As returned by ``dedoppler``, but its data are a read-only view of a single
        NaN, which takes no memory.
    """
    dd_shifts = _drift_trials(data_array, max_dd, min_dd, plan)
    cupy = require_cupy("drift_grid")
    empty = cupy.broadcast_to(cupy.full(1, cupy.nan, dtype='float32'), (len(dd_shifts), *data_array.shape[1:]))
    return _wrap_dedopp(empty, data_array, dd_shifts)


def dedoppler(data_array: DataArray, max_dd: u.Quantity | float, min_dd: u.Quantity | float | None = None,
              boxcar_size: int = 1, kernel: str = 'dedoppler',
              apply_smearing_corr: bool = False, plan: str = 'stepped',
              mm: DedopplerMan | None = None, mm_sc: SmearCorrMan | None = None,
              blank_mask: cp.ndarray | None = None,
              min_valid: int | None = None,
              trials: np.ndarray | None = None) -> DataArray | tuple[DataArray, DataArray]:
    """Apply brute-force dedoppler kernel to data.

    Args:
        data_array (DataArray): DataArray with shape (N_timestep, N_beam, N_channel)
        max_dd (astropy.Quantity or float): Maximum doppler drift in Hz/s to search out to.
        min_dd (astropy.Quantity, float or None): Minimum doppler drift to search, in Hz/s
            (``None`` or ``'auto'``, the default, means ``-|max_dd|``).
        boxcar_size (int): Signal-width boxcar (channels), applied to the dedoppler output
                           together with any smearing correction (see apply_matched_filter).
                           The DDSK / kurtosis output is always unfiltered.
        kernel (str): 'dedoppler' (path sum), 'ddsk' (path sum and spectral kurtosis, returned
                      as a tuple) or 'kurtosis' (spectral kurtosis only). The pipeline config
                      (``dedoppler.kernel``) accepts 'dedoppler', 'ddsk' and 'jetsum'; 'jetsum'
                      searches without this function (see ``GulpPipeline``).
        apply_smearing_corr (bool): Apply smearing boxcar correction after dedoppler.
        plan (str): Dedoppler plan to use. One of 'optimal', 'stepped' or 'hybrid'.
        mm (DedopplerMan): Optional dedoppler kernel manager to reuse; a new one is
            created if ``None``.
        mm_sc (SmearCorrMan): Optional smearing-correction kernel manager to reuse.
        blank_mask (cp.ndarray): Optional boolean mask (time, beam, freq) of blanked samples to skip.
        min_valid (int): Minimum valid samples along a path before normalizing S/N (default max(1, (T+1)//2)).
        trials (np.ndarray): Indices of the drift trials to compute, to save memory when only some rows of
            the plane are needed. Default: all of them.

    Returns:
        DataArray | tuple[DataArray, DataArray]: Dedoppler array with dims
        (drift_rate, beam_id, frequency), drift rates in Hz/s. Its ``integration_time``
        attr is the elapsed time of the input and ``n_integration`` the number of time
        samples. For ``kernel='ddsk'``, a tuple ``(dedoppler, spectral_kurtosis)``.
        The data may be a kernel-manager workspace buffer, reused by the next call.

    Raises:
        ValueError: If ``plan`` is unknown, ``max_dd`` is negative with no ``min_dd``,
            ``min_dd > max_dd``, or no drift trials lie in the range.
    """
    cupy = require_cupy("dedoppler")
    from .kernels.dedoppler import DedopplerMan

    N_time, N_beam, N_chan = data_array.data.shape
    dd_shifts = _drift_trials(data_array, max_dd, min_dd, plan)
    if trials is not None:
        dd_shifts = dd_shifts[trials]
    logger.debug(f"dedoppler: dd_shifts={dd_shifts}")

    dd_shifts_gpu = cupy.asarray(dd_shifts)
    N_dopp = len(dd_shifts)

    ddman = mm if isinstance(mm, DedopplerMan) else DedopplerMan()
    ddman.init(N_time, N_beam, N_chan, N_dopp, kernel=kernel)

    if kernel == 'ddsk':
        dedopp_gpu, dedopp_sk_gpu = ddman.execute(
            data_array, dd_shifts_gpu, 1, blank_mask=blank_mask, min_valid=min_valid
        )
    else:
        dedopp_gpu = ddman.execute(
            data_array, dd_shifts_gpu, 1, blank_mask=blank_mask, min_valid=min_valid
        )

    dedopp_array = _wrap_dedopp(dedopp_gpu, data_array, dd_shifts)

    if kernel == 'kurtosis' and (boxcar_size > 1 or apply_smearing_corr):
        logger.warning("dedoppler: boxcar / smearing filters do not apply to the 'kurtosis' kernel output; skipping")
    elif boxcar_size > 1 or apply_smearing_corr:
        logger.debug(f"dedoppler: Applying matched filter (boxcar={boxcar_size}, smear={apply_smearing_corr})")
        dedopp_array = apply_matched_filter(dedopp_array, boxcar_size, apply_smearing_corr, mm_sc=mm_sc)

    if kernel == 'ddsk':
        return dedopp_array, _wrap_dedopp(dedopp_sk_gpu, data_array, dd_shifts)
    return dedopp_array


def dedoppler_cpu(data_array: DataArray, max_dd: u.Quantity | float,
                  min_dd: u.Quantity | float | None = None, boxcar_size: int = 1,
                  kernel: str = 'dedoppler', plan: str = 'optimal') -> DataArray | tuple[DataArray, DataArray]:
    """Pure-NumPy brute-force dedoppler transform for CPU-only machines and small cutouts.

    Matches the GPU ``dedoppler()`` grid and rounding convention (``drift_offsets``):
    computes the unfiltered dedoppler plane (and unfiltered DDSK plane when
    ``kernel='ddsk'``), then applies ``apply_boxcar`` along frequency to the dedoppler
    plane only when ``boxcar_size > 1``.

    Args:
        data_array (DataArray): Input data, shape ``(time, beam_id, frequency)``.
        max_dd (Quantity or float): Maximum drift rate in Hz/s.
        min_dd (Quantity or float or None): Minimum drift rate in Hz/s (default ``-|max_dd|``).
        boxcar_size (int): Signal-width boxcar applied to the dedoppler plane (1 = none).
        kernel (str): ``'dedoppler'`` or ``'ddsk'``.
        plan (str): ``'optimal'`` (default) or ``'stepped'``.

    Returns:
        DataArray | tuple[DataArray, DataArray]: Dedoppler array (or ``(dedoppler, ddsk)``).
    """
    from .rfi import n_accumulations, sk_offset

    if kernel not in ('dedoppler', 'ddsk'):
        raise ValueError(f"dedoppler_cpu supports kernel='dedoppler' or 'ddsk', got {kernel!r}")

    n_time, n_beam, n_chan = data_array.shape
    dd_shifts = _drift_trials(data_array, max_dd, min_dd, plan)

    data_np = to_numpy(data_array.data).astype('float32', copy=False)
    n_dopp = len(dd_shifts)
    dedopp = np.empty((n_dopp, n_beam, n_chan), dtype='float32')
    compute_sk = (kernel == 'ddsk')
    dedopp_sk = np.empty((n_dopp, n_beam, n_chan), dtype='float32') if compute_sk else None
    n_acc = n_accumulations(data_array) if compute_sk else 1
    min_valid = max(1, (n_time + 1) // 2)
    sk_off = sk_offset(data_array, xp=np) if compute_sk else None
    pp = data_array.attrs.get('preprocess', None)
    t_off_raw = pp.get('time_offset') if (compute_sk and isinstance(pp, dict)) else None
    t_off = np.asarray(t_off_raw, dtype='float64') if (
        t_off_raw is not None and np.asarray(t_off_raw).shape == (n_beam, n_time)
    ) else None

    t = np.arange(n_time, dtype='int64')[:, None]
    f = np.arange(n_chan, dtype='int64')[None, :]

    for d_idx, shift in enumerate(dd_shifts):
        chan = f + drift_offsets(int(shift), t, n_time)
        valid = (chan >= 0) & (chan < n_chan)
        chan_c = np.clip(chan, 0, n_chan - 1)
        n_valid = valid.sum(axis=0, dtype='float64')
        denom_sn = np.sqrt(np.maximum(n_valid, 1.0))
        for b in range(n_beam):
            vals = np.where(valid, data_np[:, b, :][t, chan_c], 0.0)
            s1 = vals.sum(axis=0, dtype='float64')
            dedopp[d_idx, b] = np.where(n_valid >= min_valid, s1 / denom_sn, 0.0).astype('float32')
            if compute_sk:
                if sk_off is not None or t_off is not None:
                    base_sk = data_np[:, b, :][t, chan_c].astype('float64')
                    if sk_off is not None:
                        base_sk = base_sk + sk_off[b, :][chan_c]
                    if t_off is not None:
                        base_sk = base_sk + t_off[b, :, None]
                    vals_sk = np.where(valid, base_sk, 0.0)
                    s1_sk = vals_sk.sum(axis=0, dtype='float64')
                    s2 = (vals_sk * vals_sk).sum(axis=0, dtype='float64')
                else:
                    s1_sk = s1
                    s2 = (vals * vals).sum(axis=0, dtype='float64')
                with np.errstate(divide='ignore', invalid='ignore'):
                    sk_scale = np.where(n_valid > 1.0, (n_acc * n_valid + 1.0) / (n_valid - 1.0), np.nan)
                    sk = sk_scale * (n_valid * (s2 / (s1_sk * s1_sk)) - 1.0)
                dedopp_sk[d_idx, b] = np.where((n_valid > 1.0) & (s1_sk != 0), sk, np.nan).astype('float32')

    boxcar_val = max(1, int(boxcar_size or 1))
    if boxcar_val > 1:
        dedopp = apply_boxcar(dedopp, boxcar_size=boxcar_val, axis=2, mode='gaussian')

    dd_arr = _wrap_dedopp(dedopp, data_array, dd_shifts, boxcar_size=boxcar_val)
    if compute_sk:
        return dd_arr, _wrap_dedopp(dedopp_sk, data_array, dd_shifts)
    return dd_arr


def dedoppler_simple(data_array: DataArray, drift_rate: u.Quantity | float) -> DataArray:
    """Simple dedoppler algorithm for removing a given drift rate via zero-padded integer shifts.

    Each time step is shifted by its own rounded drift offset, so the drifting signal
    lines up near the centre of its drift path. Channels shifted in from outside the
    band are zero.

    Args:
        data_array (DataArray): Data, shape (time, beam, frequency); NumPy or CuPy.
            Its ``.data`` is replaced.
        drift_rate (u.Quantity): Drift rate to remove; a float is taken to be in Hz/s.

    Returns:
        DataArray: ``data_array`` with the shifted data.
    """
    deltaf = float(data_array.frequency.step.to('Hz').value)
    deltat = float(data_array.time.step.to('s').value)
    dr_val = float(drift_rate.to('Hz/s').value) if isinstance(drift_rate, u.Quantity) else float(drift_rate)
    n_t, _, n_f = data_array.data.shape
    n_drift = int(drift_to_shift(dr_val, n_t, deltat, deltaf))

    xp = array_module(data_array.data)
    out = xp.zeros_like(data_array.data)
    for ii in range(n_t):
        # Exact physical offset at this timestep (not snapped to the drift grid)
        n_roll = int(np.round(dr_val * ii * deltat / deltaf))
        shift = -(n_roll - n_drift // 2)
        if shift == 0:
            out[ii] = data_array.data[ii]
        elif abs(shift) < n_f:
            if shift > 0:
                out[ii, :, shift:] = data_array.data[ii, :, :n_f - shift]
            else:
                out[ii, :, :n_f + shift] = data_array.data[ii, :, -shift:]
    data_array.data = out
    return data_array
