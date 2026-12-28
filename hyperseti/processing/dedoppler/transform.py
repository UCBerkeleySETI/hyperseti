"""Dedoppler transform: summing the data along the drift path of every trial."""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u

from ...core.data_array import DataArray
from ...core.dimension_scale import ArrayBasedDimensionScale
from ...utils.drift import calc_delta_dd, drift_offsets, drift_to_shift
from ...utils.filter import apply_boxcar
from ...utils.gpu import array_module, require_cupy, to_numpy
from ...utils.log import get_logger
from ...utils.stats import n_accumulations, sk_offset
from .plans import _drift_trials
from .smearing import apply_matched_filter

logger = get_logger('hyperseti.dedoppler')

if TYPE_CHECKING:
    import cupy as cp

    from ...kernels.dedoppler import DedopplerMan
    from ...kernels.smear_corr import SmearCorrMan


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
    from ...kernels.dedoppler import DedopplerMan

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
