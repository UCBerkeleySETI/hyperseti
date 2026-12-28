"""Signal injection, injection-recovery tests and sensitivity estimates.

This module answers two questions about a hyperseti search:

1. *What does the pipeline recover?* :func:`inject_signals` adds synthetic, linearly
   drifting narrowband signals of known S/N to a (time, beam_id, frequency) DataArray,
   and :func:`injection_recovery` injects a grid of such signals, runs
   :func:`hyperseti.pipeline.find_et` and matches the hits back to the injections.
   :func:`recovery_summary` and :func:`plot_recovery` reduce the result to completeness
   per parameter cell.
2. *What flux density / transmitter power does a given S/N threshold correspond to?*
   :func:`min_flux_density`, :func:`min_eirp` and :func:`sensitivity` implement the
   narrowband sensitivity formulae of Enriquez et al. (2017, ApJ 849, 104).

S/N convention
--------------
hyperseti's S/N is the dedoppler path sum of per-pixel normalised data divided by
sqrt(N_time). A signal that adds amplitude ``A`` (in units of the per-pixel noise
standard deviation sigma) to a single channel in every timestep therefore has
S/N = A * sqrt(N_time). :func:`inject_signals` uses this definition: the *total* power
the signal adds per timestep, summed over channels, is ``snr * sigma / sqrt(N_time)``.
For a signal that falls in one channel per timestep (``width=0``) the injected S/N is
what the dedoppler kernel measures on the matching drift trial. A signal spread over
``w`` channels is recovered at roughly ``snr / sqrt(w)`` by a boxcar of matching width
(``hitsearch.boxcar_search``), and at about ``snr / w`` without boxcar trials.

Drift convention
----------------
A drift path's channel offset at timestep t is ``round(shift * t / (N_time - 1))``,
rounded half away from zero, where ``shift = drift_rate * (N_time - 1) * tsamp / foff``
(see :func:`hyperseti.utils.drift.drift_offsets`). Injected signals follow the same
straight line; with ``width=0`` and an integer ``shift`` they occupy exactly the
channels the dedoppler kernel sums. Off-grid drift rates and sub-channel start
frequencies lose some S/N, as real signals do.
"""
from __future__ import annotations

import itertools
from copy import deepcopy
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd
from astropy import units as u
from scipy.special import ndtr

from .config import is_auto, max_search_width, resolve_config
from .core.data_array import DataArray
from .core.dimension_scale import DimensionScale, TimeScale
from .utils.drift import calc_delta_dd, calc_ndrift, drift_denominator
from .utils.gpu import array_module, cp, is_cupy_array, require_cupy
from .utils.log import get_logger
from .utils.stats import MAD_TO_STD

logger = get_logger('hyperseti.injection')

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Gaussian FWHM / sigma
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

# GBT / Breakthrough Listen high spectral resolution (HSR) product defaults
GBT_HSR_DEFAULTS = {
    'fch1': 1500.0 * u.MHz,
    'foff': -2.7939677238464355 * u.Hz,
    'tsamp': 18.253611008 * u.s,
    'n_time': 16,
}


##########################
# Backgrounds and noise
##########################

def make_background(n_chan: int = 2**16, n_time: int = GBT_HSR_DEFAULTS['n_time'], n_beam: int = 1,
                    fch1: u.Quantity = GBT_HSR_DEFAULTS['fch1'],
                    foff: u.Quantity = GBT_HSR_DEFAULTS['foff'],
                    tsamp: u.Quantity = GBT_HSR_DEFAULTS['tsamp'],
                    noise: str = 'chi2', mean: float = 1.0, std: float = 0.1, dof: int | None = None,
                    n_pol: int = 2, t_start_mjd: float = 60000.0,
                    seed: int | np.random.Generator | None = None,
                    space: str = 'cpu') -> DataArray:
    """Build a pure-noise (time, beam_id, frequency) DataArray.

    Defaults mimic a GBT / Breakthrough Listen high-resolution product: 2.79 Hz
    channels, 18.25 s integrations, 16 timesteps.

    Args:
        n_chan (int): Number of frequency channels.
        n_time (int): Number of timesteps.
        n_beam (int): Number of beams.
        fch1 (Quantity): Frequency of channel 0.
        foff (Quantity): Channel width (negative for descending frequency, as at GBT).
        tsamp (Quantity): Integration time per timestep.
        noise (str): 'chi2' or 'gaussian' (or its alias 'normal').
            'chi2': ``mean * X / dof`` with X ~ chi-squared(dof). The pixel standard
            deviation is ``mean * sqrt(2 / dof)``. If dof is None it is the number of
            real degrees of freedom of a power spectrum summed over n_pol
            polarisations: ``2 * n_pol * round(|foff| * tsamp)`` (204 at the defaults).
            'gaussian': normal with the given mean and std.
        mean (float): Noise mean.
        std (float): Noise standard deviation ('gaussian' only).
        dof (int): Chi-squared degrees of freedom ('chi2' only).
        n_pol (int): Polarisations summed, used for the default dof.
        t_start_mjd (float): Start time (MJD).
        seed (int or np.random.Generator): Seed or numpy Generator. None: unseeded.
        space (str): 'cpu' (NumPy) or 'gpu' (CuPy).

    Returns:
        DataArray: float32 data with units 'counts'.

    Raises:
        ValueError: If ``noise`` is not a known noise model.
        ImportError: If ``space='gpu'`` and CuPy is not available.
    """
    rng = np.random.default_rng(seed)
    foff_hz = float(u.Quantity(foff, u.Hz).value)
    tsamp_s = float(u.Quantity(tsamp, u.s).value)
    fch1_hz = float(u.Quantity(fch1, u.Hz).value)
    shape = (int(n_time), int(n_beam), int(n_chan))

    if noise == 'chi2':
        if dof is None:
            dof = 2 * n_pol * max(int(round(abs(foff_hz) * tsamp_s)), 1)
        # chi2(k) = 2 * Gamma(k / 2); Gamma supports float32 directly, which is faster
        data = rng.standard_gamma(dof / 2.0, size=shape, dtype=np.float32)
        data *= np.float32(2.0 * mean / dof)
    elif noise in ('gaussian', 'normal'):
        data = rng.standard_normal(size=shape, dtype=np.float32)
        data *= np.float32(std)
        data += np.float32(mean)
    else:
        raise ValueError(f"make_background: unknown noise '{noise}', use 'chi2' or 'gaussian'")

    if space == 'gpu':
        cupy = require_cupy("make_background(space='gpu')")
        data = cupy.asarray(data)

    dims = ('time', 'beam_id', 'frequency')
    scales = {
        'time': TimeScale('time', t_start_mjd, tsamp_s, shape[0], time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, shape[1], units=''),
        'frequency': DimensionScale('frequency', fch1_hz, foff_hz, shape[2], units='Hz'),
    }
    attrs = {'name': 'synthetic_background', 'source': 'hyperseti.injection.make_background',
             'noise': noise, 'noise_dof': dof, 'noise_mean': mean}
    return DataArray(data, dims, scales, attrs, units='counts')


def estimate_noise(data_array: DataArray, max_samples: int = 2**22) -> np.ndarray:
    """Robust per-beam estimate of the per-pixel noise standard deviation.

    Uses the median absolute deviation (MAD) of first differences along time,
    ``sigma = 1.4826 * MAD(d[t+1] - d[t]) / sqrt(2)``. Differencing in time removes the
    bandpass and any stationary narrowband tone; the median ignores sparse RFI and
    drifting signals. For Gaussian noise (and chi-squared noise with many degrees of
    freedom) this is an unbiased estimate of the per-pixel std. With a single timestep
    it falls back to first differences along frequency, which assumes the bandpass is
    smooth on the scale of one channel.

    Note: ``normalize(noise='std')`` divides by the RMS of all pixels in the gulp, which
    includes signal power. A signal of S/N ``s`` adds about ``s**2 / N_time`` to the summed
    pixel variance, so many bright injections in one gulp inflate the pipeline's noise
    estimate and lower the recovered S/N. :func:`injection_recovery` limits this with
    ``max_noise_bias``; ``noise='mad'`` is insensitive to it.

    Args:
        data_array (DataArray): (time, beam_id, frequency) data, NumPy or CuPy.
        max_samples (int): Channels are subsampled with a stride so that at most about
            this many differences per beam enter the median.

    Returns:
        np.ndarray: float64 array of shape (n_beam,).
    """
    data = data_array.data
    xp = array_module(data)
    n_time, n_beam, n_chan = data.shape
    stride = max(1, int(np.ceil(max(n_time - 1, 1) * n_chan / max_samples)))
    sigma = np.zeros(n_beam, dtype='float64')
    for b in range(n_beam):
        d = xp.asarray(data[:, b, ::stride], dtype=xp.float64)
        diff = d[1:] - d[:-1] if n_time > 1 else d[:, 1:] - d[:, :-1]
        diff = diff.ravel()
        med = xp.median(diff)
        sigma[b] = float(MAD_TO_STD * xp.median(xp.abs(diff - med)) / np.sqrt(2.0))
    return sigma


def _copy_data_array(data_array: DataArray) -> DataArray:
    """Copy a DataArray's data and attrs (scales are shared, they are not mutated).

    Integer data (e.g. from 8-bit files) are copied to float32, so that fractional signal
    power can be added.
    """
    data = data_array.data
    if not is_cupy_array(data):
        data = np.asarray(data)
    dtype = data.dtype if data.dtype.kind == 'f' else np.float32
    data = data.astype(dtype, copy=True)
    out = DataArray(data, data_array.dims, dict(data_array.scales), deepcopy(data_array.attrs),
                    units=data_array.units, slice_info=data_array.slice_info,
                    parent_shape=data_array.parent_shape)
    return out


##########################
# Signal injection
##########################

def _profile_weights(x: np.ndarray, k: np.ndarray, width_chans: float, profile: str,
                     smear_chans: float = 0.0) -> np.ndarray:
    """Fraction of a signal's power falling in each channel.

    Args:
        x: (n_time,) continuous channel position of the signal centre per timestep.
        k: (n_k,) integer channel indexes of the patch.
        width_chans: signal width in channels (FWHM for 'gaussian', full width for 'box').
        profile: 'box' or 'gaussian'. Ignored when width_chans == 0.
        smear_chans: channels the centre sweeps during one integration. The profile is
            averaged over that sweep (a box convolution), centred on x.

    Returns:
        (n_time, n_k) weights; each row sums to ~1 when the profile lies inside the patch.
    """
    if smear_chans > 0:
        if width_chans <= 0:
            # A smeared delta function is a box as wide as the sweep
            return _profile_weights(x, k, smear_chans, 'box')
        # Average the profile over sub-positions spanning the sweep
        n_sub = int(np.ceil(4 * smear_chans)) + 1
        subs = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) * smear_chans
        return sum(_profile_weights(x + o, k, width_chans, profile) for o in subs) / n_sub
    xx = x[:, None]
    kk = k[None, :].astype('float64')
    if width_chans <= 0:
        # Delta function: all power in the nearest channel. Round the offset from the
        # (rounded) start channel half away from zero, exactly as drift_offsets() does.
        base = np.floor(x[0] + 0.5)
        off = x - base
        ch = base + np.sign(off) * np.floor(np.abs(off) + 0.5)
        return (kk == ch[:, None]).astype('float64')
    if profile == 'box':
        lo = np.maximum(kk - 0.5, xx - width_chans / 2.0)
        hi = np.minimum(kk + 0.5, xx + width_chans / 2.0)
        return np.clip(hi - lo, 0.0, None) / width_chans
    if profile == 'gaussian':
        sig = width_chans * _FWHM_TO_SIGMA
        return ndtr((kk + 0.5 - xx) / sig) - ndtr((kk - 0.5 - xx) / sig)
    raise ValueError(f"Unknown profile '{profile}': use 'box' or 'gaussian'")


def _normalise_signals(signals: dict | list[dict] | pd.DataFrame, data_array: DataArray) -> pd.DataFrame:
    """Turn the user's signal specification into a DataFrame with channel units filled in."""
    if isinstance(signals, dict):
        signals = [signals]
    sig = pd.DataFrame(signals).copy() if not isinstance(signals, pd.DataFrame) else signals.copy()
    sig = sig.reset_index(drop=True)
    if 'snr' not in sig:
        raise ValueError("inject_signals: each signal needs an 'snr'")

    f0_hz = float(data_array.frequency.start.to('Hz').value)
    foff_hz = float(data_array.frequency.step.to('Hz').value)

    def _as_float(col, unit):
        """Column values as float64 in unit (Quantities converted, plain numbers taken as is).

        Missing entries (None/NaN, e.g. a key only some signals carry) become NaN.
        """
        return np.array([np.nan if v is None or (np.isscalar(v) and pd.isna(v))
                         else float(u.Quantity(v, unit).value) if isinstance(v, u.Quantity) else float(v)
                         for v in col], dtype='float64')

    def _column(name, unit=None):
        """Column `name` as float64 (NaN where a signal omits it or the column is absent)."""
        if name not in sig:
            return np.full(len(sig), np.nan)
        return _as_float(sig[name], unit or u.dimensionless_unscaled)

    # Signals may mix keys (some give 'channel', others 'f_start'; some 'width', others
    # not), so choose the source per row: a row's own 'channel' wins over its 'f_start'.
    channel = _column('channel')
    from_f = np.isnan(channel)
    channel[from_f] = (_column('f_start', u.MHz)[from_f] * 1e6 - f0_hz) / foff_hz
    if np.isnan(channel).any():
        bad = np.flatnonzero(np.isnan(channel)).tolist()
        raise ValueError(f"inject_signals: each signal needs 'f_start' (MHz) or 'channel' (rows {bad} have neither)")
    sig['channel'] = channel
    sig['f_start'] = (f0_hz + channel * foff_hz) / 1e6

    drift = _column('drift_rate', u.Hz / u.s)
    sig['drift_rate'] = np.where(np.isnan(drift), 0.0, drift)
    snr = _column('snr')
    if np.isnan(snr).any():
        bad = np.flatnonzero(np.isnan(snr)).tolist()
        raise ValueError(f"inject_signals: each signal needs an 'snr' (rows {bad} have none)")
    sig['snr'] = snr

    # Width per row: 'width_chans', else 'width' (Hz), else 0
    width_chans = _column('width_chans')
    from_hz = np.isnan(width_chans)
    width_chans[from_hz] = _column('width', u.Hz)[from_hz] / abs(foff_hz)
    width_chans = np.where(np.isnan(width_chans), 0.0, width_chans)
    sig['width_chans'] = width_chans
    sig['width'] = width_chans * abs(foff_hz)
    if 'profile' not in sig:
        sig['profile'] = 'box'
    sig['profile'] = sig['profile'].fillna('box')
    sig['beam'] = sig['beam'].fillna(0).astype('int64') if 'beam' in sig else 0
    return sig


def inject_signals(data_array: DataArray, signals: dict | list[dict] | pd.DataFrame,
                   noise_std: float | np.ndarray | None = None, smear: bool = True,
                   inplace: bool = False,
                   return_table: bool = False) -> DataArray | tuple[DataArray, pd.DataFrame]:
    """Add linearly drifting narrowband signals to a (time, beam_id, frequency) DataArray.

    Each signal is a dict (or a DataFrame row) with:

    * ``f_start`` (MHz, float or Quantity) **or** ``channel`` (float): frequency of the
      signal centre at the centre of the first timestep. Fractional channels are allowed.
    * ``drift_rate`` (Hz/s, default 0).
    * ``snr``: target S/N in hyperseti's definition (see module docstring). The power
      added per timestep, summed over channels, is ``snr * sigma / sqrt(N_time)``, where
      sigma is the per-pixel noise std of the beam.
    * ``width`` (Hz) **or** ``width_chans`` (channels), default 0. 0 puts all power in
      the nearest channel each timestep. Otherwise ``profile`` sets the shape.
    * ``profile``: 'box' (full width ``width``) or 'gaussian' (FWHM ``width``); the
      profile is integrated over each channel, so sub-channel offsets scallop correctly.
    * ``beam`` (default 0).

    The centre moves along ``channel + drift_rate * t * tsamp / foff`` (t in timesteps,
    at the centre of each integration). With ``smear=True`` the profile in each timestep
    is averaged over the ``|drift_rate| * tsamp / |foff|`` channels the signal sweeps
    during the integration, as for a real drifting tone; the total power is unchanged,
    so a fast-drifting signal is recovered at lower S/N than its injected value
    (Doppler smearing loss). Power that falls outside the band is lost.

    Args:
        data_array (DataArray): Input data, NumPy or CuPy, (time, beam_id, frequency).
        signals (dict, list of dict, or DataFrame): Signals to inject.
        noise_std (float or array, optional): Per-pixel noise std per beam. Default:
            :func:`estimate_noise` on the input data.
        smear (bool): Spread each timestep's power over the channels swept during the
            integration. Set False to put it at the integration centre only, which makes
            ``width=0`` signals follow the dedoppler drift paths exactly.
        inplace (bool): Modify data_array (which must hold floats) instead of returning a
            copy. A copy of integer data is float32.
        return_table (bool): Also return a DataFrame describing what was injected.

    Returns:
        DataArray or (DataArray, pd.DataFrame): the data, plus the table if return_table.
        The table has one row per signal: f_start (MHz), channel, drift_rate (Hz/s), snr, width (Hz), width_chans,
        profile, beam, shift (channels between first and last timestep), f_end (MHz at
        the last timestep), noise_std, amp_per_step (total power added per timestep) and
        peak_amp (largest per-pixel amplitude), in data units.

    Raises:
        ValueError: If data_array does not have dims (time, beam_id, frequency), a
            signal's beam is out of range, a signal lacks 'snr' or both 'f_start' and
            'channel', a profile is unknown, or ``inplace`` is set for integer data.
    """
    if data_array.dims != ('time', 'beam_id', 'frequency'):
        raise ValueError(f"inject_signals: expected dims (time, beam_id, frequency), got {data_array.dims}")
    if inplace and np.dtype(data_array.data.dtype).kind != 'f':
        raise ValueError(f"inject_signals: cannot add signals to {data_array.data.dtype} data in place; "
                         "use inplace=False, which returns float32 data")
    out = data_array if inplace else _copy_data_array(data_array)
    data = out.data
    n_time, n_beam, n_chan = data.shape
    gpu = is_cupy_array(data)

    sig = _normalise_signals(signals, data_array)
    if len(sig) and (sig['beam'].min() < 0 or sig['beam'].max() >= n_beam):
        raise ValueError(f"inject_signals: beam index out of range for {n_beam} beam(s)")

    if noise_std is None:
        noise = estimate_noise(data_array)
    else:
        noise = np.broadcast_to(np.asarray(noise_std, dtype='float64'), (n_beam,))

    foff_hz = float(data_array.frequency.step.to('Hz').value)
    tsamp_s = float(data_array.time.step.to('s').value)
    t = np.arange(n_time, dtype='float64')
    den = drift_denominator(n_time)

    shifts, amps, peaks, sigmas = [], [], [], []
    for row in sig.itertuples(index=False):
        chans_per_step = row.drift_rate * tsamp_s / foff_hz
        x = row.channel + chans_per_step * t
        sigma_b = float(noise[row.beam])
        amp = row.snr * sigma_b / np.sqrt(n_time)

        # Channel patch that holds the whole profile at every timestep
        smear_chans = abs(chans_per_step) if smear else 0.0
        half = 0.5 if row.width_chans <= 0 else (
            row.width_chans / 2.0 if row.profile == 'box' else 5.0 * row.width_chans * _FWHM_TO_SIGMA)
        half += smear_chans / 2.0
        k0 = int(np.floor(x.min() - half)) - 1
        k1 = int(np.ceil(x.max() + half)) + 2
        k = np.arange(k0, k1)
        w = _profile_weights(x, k, row.width_chans, row.profile, smear_chans) * amp
        inside = (k >= 0) & (k < n_chan)
        if inside.any():
            ks = slice(int(k[inside][0]), int(k[inside][-1]) + 1)
            patch = w[:, inside].astype('float32')
            if gpu:
                data[:, row.beam, ks] += cp.asarray(patch)
            else:
                data[:, row.beam, ks] += patch
        if not inside.all() and w[:, ~inside].sum() > 0:
            logger.warning(f"inject_signals: signal at channel {row.channel:.1f} runs off the band edge")

        shifts.append(chans_per_step * den)
        amps.append(amp)
        peaks.append(float(w.max()) if w.size else 0.0)
        sigmas.append(sigma_b)

    if not return_table:
        return out
    sig['shift'] = np.asarray(shifts, dtype='float64')
    sig['f_end'] = sig['f_start'] + sig['drift_rate'] * den * tsamp_s / 1e6
    sig['noise_std'] = sigmas
    sig['amp_per_step'] = amps
    sig['peak_amp'] = peaks
    return out, sig


##########################
# Injection-recovery
##########################

_DEFAULT_MATCH_TOL = {'freq_chans': 2.0, 'drift_steps': 2.0, 'drift_frac': 0.1}

# Smallest mean interval between signal slots, in units of the minimum interval. At 1, a full
# band would hold signals at regular intervals, as a frequency comb does.
_SLOT_FILL = 1.5
# Injected drift rates this close may be found within one drift trial of each other
_SAME_DRIFT = {'steps': 4.0, 'frac': 0.1}


def match_hits(injected: pd.DataFrame, hits: pd.DataFrame, foff_hz: float, path_len_s: float,
               delta_dd: float, match_tol: dict | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Match hits to injected signals.

    An injection and a hit in the same beam match when

    * their drift paths agree at mid-path, ``|f_mid_hit - f_mid_inj| <= freq_chans * |foff| + width / 2``,
      where ``f_mid = f_start + drift_rate * path_len / 2``. Comparing at mid-path
      rather than at the start keeps a hit with a slightly wrong drift rate (e.g. from
      the coarse 'stepped' plan) inside the tolerance; and
    * ``|drift_hit - drift_inj| <= max(drift_steps * delta_dd, drift_frac * |drift_inj|)``.

    Injections are taken in descending S/N order and each takes the highest-S/N hit
    that matches and has not been taken already.

    Args:
        injected (DataFrame): Table from :func:`inject_signals` (return_table=True).
        hits (DataFrame): hyperseti hit table.
        foff_hz (float): Channel width (Hz).
        path_len_s (float): Time between first and last sample centres, (N_time - 1) * tsamp.
        delta_dd (float): Drift-rate grid step (Hz/s), foff / path_len.
        match_tol (dict): Overrides for 'freq_chans', 'drift_steps', 'drift_frac'.

    Returns:
        (DataFrame, np.ndarray): injected table with recovery columns added, and a
        boolean array over hits marking those matched to an injection.
    """
    tol = dict(_DEFAULT_MATCH_TOL)
    tol.update(match_tol or {})
    inj = injected.copy().reset_index(drop=True)
    n_inj, n_hit = len(inj), len(hits)
    hit_used = np.zeros(n_hit, dtype=bool)
    rec_idx = np.full(n_inj, -1, dtype='int64')

    if n_inj and n_hit:
        hf = hits['f_start'].to_numpy(dtype='float64')
        hd = hits['drift_rate'].to_numpy(dtype='float64')
        hb = hits['beam_idx'].to_numpy(dtype='int64') if 'beam_idx' in hits else np.zeros(n_hit, dtype='int64')
        hs = hits['snr'].to_numpy(dtype='float64')
        f_tol = tol['freq_chans'] * abs(foff_hz) + inj['width'].to_numpy() / 2.0
        d_tol = np.maximum(tol['drift_steps'] * abs(delta_dd), tol['drift_frac'] * np.abs(inj['drift_rate'].to_numpy()))
        hit_order = np.argsort(-hs)
        for i in np.argsort(-inj['snr'].to_numpy(), kind='stable'):
            row = inj.iloc[i]
            # f_start columns are MHz; compare mid-path frequencies in Hz
            df_mid = (hf - row['f_start']) * 1e6 + (hd - row['drift_rate']) * path_len_s / 2.0
            ok = ((np.abs(df_mid) <= f_tol[i]) & (np.abs(hd - row['drift_rate']) <= d_tol[i])
                  & (hb == row['beam']) & ~hit_used)
            cand = hit_order[ok[hit_order]]
            if len(cand):
                rec_idx[i] = cand[0]
                hit_used[cand[0]] = True

    rec = rec_idx >= 0
    inj['recovered'] = rec
    take = rec_idx[rec]

    def _col(name, dtype='float64', fill=np.nan):
        """Hit column name for each recovered injection; fill for the others."""
        arr = np.full(n_inj, fill, dtype=dtype)
        if name in hits and rec.any():
            arr[rec] = hits[name].to_numpy()[take]
        return arr

    inj['rec_f_start'] = _col('f_start')
    inj['rec_drift_rate'] = _col('drift_rate')
    inj['rec_snr'] = _col('snr')
    inj['rec_channel_idx'] = _col('channel_idx')
    inj['rec_boxcar_size'] = _col('boxcar_size')
    inj['f_err_hz'] = (inj['rec_f_start'] - inj['f_start']) * 1e6
    inj['drift_err'] = inj['rec_drift_rate'] - inj['drift_rate']
    inj['f_mid_err_hz'] = inj['f_err_hz'] + inj['drift_err'] * path_len_s / 2.0
    inj['snr_ratio'] = inj['rec_snr'] / inj['snr']
    return inj, hit_used


def _blank_edge_chans(config: dict) -> int:
    """Channels zeroed at each edge by ``preprocess.preflag.edges`` (config in any accepted layout)."""
    from .config import migrate_config
    preflag = migrate_config(config, warn=False).get('preprocess', {}).get('preflag', {})
    if preflag.get('enabled', True) is False:
        return 0
    return int(preflag.get('edges', {}).get('n_chan', 32))


def _slot_segments(g0: int, gulp: int, spacing: int, edge: int,
                   nfpc: int | None = None) -> list[tuple[float, float]]:
    """Channel ranges of one gulp in which the centre of a signal slot may lie.

    A slot is ``spacing`` channels wide and stays ``edge`` channels inside the gulp, which
    starts at channel ``g0``. When the channelisation (nfpc) is known, slot centres also stay
    ``edge`` channels away from coarse-channel edges and ``spacing / 2 + 4`` from DC bins.
    Centres in different ranges are at least ``spacing`` apart if ``edge >= spacing / 2``.
    """
    lo, hi = g0 + edge + spacing / 2, g0 + gulp - edge - spacing / 2
    # (first, last) channel of each excluded zone that can touch this gulp, in order
    zones = []
    if nfpc:
        half_dc = spacing / 2 + 4
        for c0 in range(int(lo // nfpc) * nfpc, int(hi) + nfpc + 1, nfpc):
            zones += [(c0 - edge, c0 + edge), (c0 + nfpc // 2 - half_dc, c0 + nfpc // 2 + half_dc)]
    segments = []
    for z0, z1 in zones:
        if min(z0, hi) >= lo:
            segments.append((lo, min(z0, hi)))
        lo = max(lo, z1)
    if hi >= lo:
        segments.append((lo, hi))
    return segments


def _slot_capacity(segments: list[tuple[float, float]], spacing: int) -> np.ndarray:
    """Slots that fit in each segment at a mean interval of ``_SLOT_FILL * spacing``."""
    lengths = np.array([hi - lo for lo, hi in segments], dtype='float64')
    return 1 + (lengths // (_SLOT_FILL * spacing)).astype('int64')


def _draw_slots(segments: list[tuple[float, float]], spacing: int, n_slots: int,
                rng: np.random.Generator) -> np.ndarray:
    """Draw ``n_slots`` sorted slot centres at irregular intervals of at least ``spacing`` channels.

    The slots are shared between the segments in proportion to their capacity. In each
    segment, the channels left over after giving every interval its minimum are divided
    between the intervals in random (uniform) proportions, so that no interval recurs.

    Args:
        segments (list of (float, float)): Allowed ranges from :func:`_slot_segments`.
        spacing (int): Minimum distance between slot centres (channels).
        n_slots (int): Slots to draw, at most ``_slot_capacity(segments, spacing).sum()``.
        rng (np.random.Generator): Random number generator.

    Returns:
        np.ndarray: float64 slot centres (channels).
    """
    capacity = _slot_capacity(segments, spacing)
    # Spread the slots evenly over the capacity, then count how many land in each segment
    picks = np.floor((np.arange(n_slots) + 0.5) * capacity.sum() / n_slots)
    per_segment = np.bincount(np.searchsorted(np.cumsum(capacity), picks, side='right'), minlength=len(segments))
    centres = []
    for (lo, hi), n in zip(segments, per_segment):
        if n == 0:
            continue
        spare = (hi - lo) - (n - 1) * spacing
        # n + 1 random shares: before the first slot, between slots, and after the last
        shares = rng.uniform(size=n + 1)
        centres.append(lo + spacing * np.arange(n) + spare * np.cumsum(shares)[:n] / shares.sum())
    return np.concatenate(centres)


def _grid(values, unit: u.UnitBase | None = None) -> list[float]:
    """Accept a scalar, Quantity, or sequence of floats/Quantities and return floats in ``unit``."""
    if isinstance(values, u.Quantity):
        if unit is not None:
            values = values.to_value(unit)
        else:
            values = values.value
        return [float(v) for v in np.atleast_1d(values)]
    if isinstance(values, (str, bytes)) or not np.iterable(values):
        return [float(values)]
    out = []
    for v in values:
        if isinstance(v, u.Quantity):
            out.append(float(v.to_value(unit) if unit is not None else v.value))
        else:
            out.append(float(v))
    return out


def _slot_layout(config: dict, meta: DataArray, drift_rates: list[float], widths: list[float]) -> tuple[int, int]:
    """Slot spacing and gulp-edge margin (channels) that keep injected signals apart.

    Args:
        config (dict): Resolved pipeline config, as find_et will see it.
        meta (DataArray): Background, for its channel width and time axis.
        drift_rates (list of float): Injected drift rates (Hz/s).
        widths (list of float): Injected signal widths (Hz).

    Returns:
        (spacing, edge): drift span, hit-search exclusion zone, width and boxcar plus some
        margin; and the preflagged edge channels plus half a slot.
    """
    max_dd = u.Quantity(config['dedoppler'].get('max_dd', 0.0), u.Hz / u.s).value
    n_drift = calc_ndrift(meta, max(abs(d) for d in [*drift_rates, float(max_dd)]))
    min_fd = config['hitsearch'].get('min_fdistance', 'auto')
    min_fd = int(np.ceil(1.25 * n_drift)) if is_auto(min_fd) else int(min_fd)
    max_width = max(widths) / abs(float(meta.frequency.step.to('Hz').value))
    spacing = int(2 * max(n_drift, min_fd, 1) + np.ceil(4 * max_width) + 2 * max_search_width(config) + 16)
    return spacing, _blank_edge_chans(config) + spacing // 2


def _chans_per_signal(config: dict, snr: np.ndarray, n_time: int, max_noise_bias: float | None) -> float:
    """Channels each signal needs to keep injected power within the noise budget (0: no limit)."""
    if max_noise_bias is None or config['preprocess']['normalize']['method'] == 'mad':
        return 0.0
    return float(np.mean(snr ** 2)) / (n_time * float(max_noise_bias))


def _drift_groups(drift_rates: np.ndarray, delta_dd: float) -> np.ndarray:
    """Group number of each drift rate; rates the comb detector could cluster share a group."""
    rates, inverse = np.unique(drift_rates, return_inverse=True)
    tol = np.maximum(_SAME_DRIFT['steps'] * abs(delta_dd), _SAME_DRIFT['frac'] * np.abs(rates[1:]))
    new_group = np.diff(rates) > tol
    return np.concatenate([[0], np.cumsum(new_group)])[inverse]


def _max_same_drift(config: dict, n_gulps: int) -> int | None:
    """Signals of one drift group allowed in each gulp-sized range (None: no limit).

    Comb blanking looks for combs among ``min_cluster_hits`` or more hits at one drift rate
    in a gulp, so fewer than that are never merged. When there are several gulps, they
    overlap, and each can cover parts of two of the ranges that signals are placed in.
    """
    from .pipeline.gulp_pipeline import _comb_blanking_active
    if not _comb_blanking_active(config):
        return None
    # harvest_comb_teeth takes min_cluster_hits below 2 as 2
    n_max = max(2, int(config['hitsearch']['comb_blanking'].get('min_cluster_hits', 4))) - 1
    return n_max if n_gulps == 1 else max(1, n_max // 2)


def _assign_gulps(groups: np.ndarray, capacity: list[int], max_same: int | None) -> np.ndarray:
    """Place each signal in the first gulp with room for it.

    Args:
        groups (np.ndarray): Drift group of each signal.
        capacity (list of int): Signals that each gulp of a batch can hold.
        max_same (int or None): Signals of one drift group that a gulp can hold.

    Returns:
        np.ndarray: Gulp of each signal, counted through the batches: gulp ``j`` of batch
        ``b`` is ``b * len(capacity) + j``.
    """
    out = np.empty(len(groups), dtype='int64')
    totals: list[int] = []
    first: dict[int, int] = {}      # first gulp that may still have room for a group ...
    n_there: dict[int, int] = {}    # ... and the group's signals already in it
    for i, g in enumerate(groups.tolist()):
        k, n = first.get(g, 0), n_there.get(g, 0)
        while True:
            if k == len(totals):
                totals.append(0)
            if totals[k] < capacity[k % len(capacity)] and (max_same is None or n < max_same):
                break
            k, n = k + 1, 0
        out[i] = k
        totals[k] += 1
        first[g], n_there[g] = k, n + 1
    return out


def _count_lost_to_combs(matched: pd.DataFrame, hits: pd.DataFrame, foff_hz: float, delta_dd: float) -> int:
    """Unrecovered injections that lie on a hit merged from a comb, in frequency and drift rate."""
    if 'comb_n_teeth' not in hits or not len(hits):
        return 0
    lost = matched[~matched['recovered']]
    in_comb = np.zeros(len(lost), dtype=bool)
    f_tol = _DEFAULT_MATCH_TOL['freq_chans'] * abs(foff_hz) / 1e6
    f, d = lost['f_start'].to_numpy(), lost['drift_rate'].to_numpy()
    d_tol = np.maximum(_SAME_DRIFT['steps'] * abs(delta_dd), _SAME_DRIFT['frac'] * np.abs(d))
    for comb in hits[hits['comb_n_teeth'] > 1].itertuples(index=False):
        in_comb |= ((f >= comb.comb_f_min - f_tol) & (f <= comb.comb_f_max + f_tol)
                    & (np.abs(d - comb.drift_rate) <= d_tol)
                    & (lost['beam'].to_numpy() == getattr(comb, 'beam_idx', 0)))
    return int(in_comb.sum())


def _check_same_layout(background: DataArray, meta: DataArray, band_chans: int) -> None:
    """Raise ValueError unless a background has the time and frequency axes the batches were planned for."""
    same = (background.shape[0] == meta.shape[0]
            and background.shape[2] == band_chans
            and background.frequency.step.to('Hz').value == meta.frequency.step.to('Hz').value
            and background.time.step.to('s').value == meta.time.step.to('s').value)
    if not same:
        raise ValueError("injection_recovery: all backgrounds must share n_time, n_chan, tsamp, and channel width")


def injection_recovery(config: dict, snr: Sequence = (10, 20, 50, 100), drift_rate: Sequence = (0.0,),
                       width: Sequence = (0.0,), n_per_cell: int = 10,
                       background: DataArray | list[DataArray] | None = None,
                       seed: int | np.random.Generator | None = None,
                       gulp_size: int | None = None, match_tol: dict | None = None, profile: str = 'box',
                       beam: int = 0, subchannel_offset: bool = True, smear: bool = True,
                       max_noise_bias: float | None = 0.01,
                       n_chan: int | None = None, max_chan: int = 2**20, gpu_id: int = 0,
                       return_hits: bool = False,
                       **find_et_kwargs) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Run an injection-recovery test of the hyperseti pipeline.

    Builds the grid ``snr x drift_rate x width`` with ``n_per_cell`` signals per cell,
    places the signals in slots far enough apart in frequency that their drift paths
    and the hit search's exclusion zone (``hitsearch.min_fdistance``) never overlap,
    injects them into a background, runs :func:`hyperseti.pipeline.find_et` once per
    batch, and matches the hits to injections with :func:`match_hits`.

    The minimum slot spacing is ``2 * max(N_drift, min_fdistance) + 4 * max_width + 2 * max_boxcar + 16``
    channels, where N_drift is the channel span of the larger of ``max(|drift_rate|)``
    and ``dedoppler.max_dd``. Slots stay ``blank_edges + spacing / 2`` channels away
    from gulp edges (and, for a background with known coarse channels, away from
    coarse-channel edges and DC bins); each signal's path is centred in its slot.

    Comb blanking (``hitsearch.comb_blanking``, on by default) merges tones that share a
    drift rate into one hit, and would count almost all of a regular grid of signals as not
    recovered. The config is run as given, so the signals are arranged to avoid this:

    * A gulp holds fewer signals with (nearly) the same drift rate than comb blanking needs
      to look for a comb: at most ``min_cluster_hits - 1``, which is 3 by default, or 1 in
      each gulp when the band has several overlapping gulps. A grid with many signals per
      drift rate therefore needs many batches; with a long ``background``, a shorter stretch
      of it makes each batch faster. Random intervals would not be enough, as comb
      blanking also merges irregularly spaced tones whose power varies along the drift path,
      as it does for bright tones that drift by a few channels. The limit is not applied when
      comb blanking is off.
    * The intervals between slots are random, drawn afresh for each batch, and average about
      1.5 times the minimum spacing or more, so the signals do not form a frequency comb.

    If injections are still lost on a merged hit, for example on a comb in a real
    background, a warning is logged and ``df.attrs['n_lost_to_combs']`` counts them.

    Signal order is shuffled, so position in the band does not correlate with the grid
    parameters.

    Injected power also limits how many signals share a gulp. With
    ``preprocess.normalize.method: std``, the pipeline's noise estimate is the RMS of
    all pixels, signals included, and a signal of S/N s adds s**2 / N_time to the summed
    variance. A gulp therefore holds at most
    ``max_noise_bias * N_time * gulp_size / mean(snr**2)`` signals, which keeps the
    variance inflation below max_noise_bias (1 % by default, about 0.5 % in S/N).
    With ``method: mad`` (the default) this limit is not applied.

    Args:
        config (dict): Pipeline config for find_et. Pass a complete config: the test
            measures what that config recovers.
        snr (float or sequence): Grid of injected S/N values.
        drift_rate (float, sequence or Quantity): Grid of drift rates (Hz/s).
        width (float, sequence or Quantity): Grid of signal widths (Hz).
        n_per_cell (int): Injections per grid cell.
        background (DataArray or list of DataArray, optional): Data to inject into. If
            more signals are requested than fit, the backgrounds are reused (cycled) for
            further batches. Default: fresh GBT-like chi-squared noise per batch from
            :func:`make_background`.
        seed (int or np.random.Generator): Seed for the noise, the shuffle, the slot
            positions and sub-channel offsets. None: unseeded.
        gulp_size (int): find_et gulp size. Default: the whole band in one gulp.
        match_tol (dict): See :func:`match_hits`.
        profile (str): 'box' or 'gaussian' signal profile for width > 0.
        beam (int): Beam to inject into.
        subchannel_offset (bool): Give each signal a random start offset within its
            channel (uniform in [-0.5, 0.5)). With False, signals start on channel
            centres, so on-grid drift rates are recovered at the full injected S/N (if
            ``smear`` and ``dedoppler.apply_smearing_corr`` are also off).
        smear (bool): Model Doppler smearing within each integration (see :func:`inject_signals`).
        max_noise_bias (float or None): Maximum fractional inflation of the pipeline's
            'std' noise variance from injected power (see above). None disables the limit.
        n_chan (int): Channels in a generated background. Default: enough for all
            signals, rounded up to a power of two and capped at max_chan.
        max_chan (int): Cap on generated background size.
        gpu_id (int): GPU to run on.
        return_hits (bool): Also return the concatenated hit table, with 'batch' and
            'matched' columns.
        **find_et_kwargs: Passed to find_et (e.g. n_overlap).

    Returns:
        pd.DataFrame or (pd.DataFrame, pd.DataFrame): one row per injection: injected
        f_start (MHz), channel, snr, drift_rate, width, profile, beam, batch; recovered flag; rec_f_start,
        rec_drift_rate, rec_snr, rec_channel_idx, rec_boxcar_size; errors f_err_hz,
        f_mid_err_hz, drift_err and snr_ratio (NaN when not recovered).
        ``df.attrs`` holds n_batches, n_hits, n_unmatched_hits, n_lost_to_combs, delta_dd,
        foff_hz, path_len_s, spacing_chans (minimum slot spacing), per_batch (signals in the
        largest batch) and band_chans. With return_hits=True, (df, hits).

    Raises:
        ValueError: If the grid is empty, no signal slot fits in the band, or the
            backgrounds differ in n_time or channel width.
    """
    from .pipeline import find_et  # local import: pipeline needs CuPy

    rng = np.random.default_rng(seed)
    snr_g = _grid(snr)
    drift_g = _grid(drift_rate, u.Hz / u.s)
    width_g = _grid(width, u.Hz)

    if background is None:
        backgrounds = None
        bg_meta = make_background(n_chan=16, seed=0)
    else:
        backgrounds = list(background) if isinstance(background, (list, tuple)) else [background]
        bg_meta = backgrounds[0]
    n_time = bg_meta.shape[0]
    foff_hz = float(bg_meta.frequency.step.to('Hz').value)
    tsamp_s = float(bg_meta.time.step.to('s').value)
    path_len_s, delta_dd = calc_delta_dd(bg_meta)

    full_cfg = resolve_config(config)      # with defaults filled in, as find_et will see it
    spacing, edge = _slot_layout(full_cfg, bg_meta, drift_g, width_g)

    # Grid of injections, shuffled
    cells = list(itertools.product(snr_g, drift_g, width_g))
    params = np.array([c for c in cells for _ in range(int(n_per_cell))], dtype='float64').reshape(-1, 3)
    params = params[rng.permutation(len(params))]
    n_inj = len(params)
    if n_inj == 0:
        raise ValueError("injection_recovery: empty grid")

    groups = _drift_groups(params[:, 1], delta_dd)
    chans_per_signal = _chans_per_signal(full_cfg, params[:, 0], n_time, max_noise_bias)

    # Band and gulp layout
    if backgrounds is None:
        if n_chan is None:
            # Room for the fullest batch
            max_same = _max_same_drift(full_cfg, n_gulps=1)
            per_group = np.bincount(groups)
            n_batch = int((per_group if max_same is None else np.minimum(per_group, max_same)).sum())
            need = n_batch * max(_SLOT_FILL * spacing, chans_per_signal) + 2 * edge
            n_chan = int(min(max(2 ** int(np.ceil(np.log2(max(need, 2)))), 2 * spacing + 2 * edge), max_chan))
        band_chans = int(n_chan)
    else:
        band_chans = int(bg_meta.shape[2])
    gulp = band_chans if gulp_size is None else min(int(gulp_size), band_chans)
    nfpc = None
    if backgrounds is not None:
        from .observation.coarse_channel import get_nfpc
        nfpc = get_nfpc(bg_meta)
    segments = [_slot_segments(g0, gulp, spacing, edge, nfpc) for g0 in range(0, band_chans - gulp + 1, gulp)]
    segments = [seg for seg in segments if seg]
    if len(segments) == 0:
        raise ValueError(
            f"injection_recovery: no signal slots fit (band {band_chans}, gulp {gulp} channels, "
            f"slot spacing {spacing}, edge margin {edge}); use a larger gulp/background or smaller max_dd"
        )
    capacity = [int(_slot_capacity(seg, spacing).sum()) for seg in segments]
    if chans_per_signal > 0:        # the pipeline measures the noise of each gulp
        capacity = [max(1, min(n, int(gulp // chans_per_signal))) for n in capacity]
    n_gulps = len(segments)
    gulp_idx = _assign_gulps(groups, capacity, _max_same_drift(full_cfg, 1 if gulp == band_chans else 2))
    n_batches = int(gulp_idx.max()) // n_gulps + 1
    per_batch = int(np.bincount(gulp_idx // n_gulps).max())
    logger.info(f"injection_recovery: {n_inj} injections, at most {per_batch} per batch, "
                f"{n_batches} batch(es), minimum slot spacing {spacing} channels, band {band_chans} channels")

    results, all_hits = [], []
    n_hits = n_unmatched = n_lost_to_combs = 0
    for b in range(n_batches):
        # Shuffle again: signals placed last in a gulp come from the less common drift rates
        p, slots = [], []
        for j, seg in enumerate(segments):
            members = rng.permutation(np.flatnonzero(gulp_idx == b * n_gulps + j))
            if len(members):
                p.append(params[members])
                slots.append(_draw_slots(seg, spacing, len(members), rng))
        p, slots = np.concatenate(p), np.concatenate(slots)
        if backgrounds is None:
            bg = make_background(n_chan=band_chans, seed=rng.integers(2**63))
        else:
            bg = backgrounds[b % len(backgrounds)]
        _check_same_layout(bg, bg_meta, band_chans)

        shift = p[:, 1] * tsamp_s * drift_denominator(n_time) / foff_hz
        chan = np.round(slots - shift / 2.0)
        if subchannel_offset:
            chan = chan + rng.uniform(-0.5, 0.5, size=len(p))
        signals = pd.DataFrame({'channel': chan, 'snr': p[:, 0], 'drift_rate': p[:, 1],
                                'width': p[:, 2], 'profile': profile, 'beam': beam})
        injected_da, table = inject_signals(bg, signals, smear=smear, return_table=True)

        hb = find_et(injected_da, full_cfg, gulp_size=gulp, gpu_id=gpu_id, **find_et_kwargs)
        try:
            hits = hb.hit_table.reset_index(drop=True)
        finally:
            hb.close()
        matched, used = match_hits(table, hits, foff_hz, path_len_s, delta_dd, match_tol)
        matched['batch'] = b
        results.append(matched)
        n_hits += len(hits)
        n_unmatched += int((~used).sum())
        n_lost_to_combs += _count_lost_to_combs(matched, hits, foff_hz, delta_dd)
        if return_hits:
            hits = hits.copy()
            hits['batch'] = b
            hits['matched'] = used
            all_hits.append(hits)
        del injected_da

    if n_lost_to_combs:
        logger.warning(f"injection_recovery: {n_lost_to_combs} of {n_inj} injections were not recovered and lie on "
                       "hits that comb blanking merged from several tones. Compare with "
                       "hitsearch.comb_blanking.enabled: false")

    df = pd.concat(results, ignore_index=True)
    df.insert(0, 'inj_id', np.arange(len(df)))
    df.attrs.update({'n_batches': n_batches, 'n_hits': n_hits, 'n_unmatched_hits': n_unmatched,
                     'delta_dd': delta_dd, 'foff_hz': foff_hz, 'path_len_s': path_len_s,
                     'n_lost_to_combs': n_lost_to_combs, 'spacing_chans': spacing, 'per_batch': per_batch,
                     'band_chans': band_chans})
    if return_hits:
        return df, pd.concat(all_hits, ignore_index=True) if all_hits else pd.DataFrame()
    return df


def _wilson(k: np.ndarray, n: np.ndarray, z: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion (z=1: ~68 % interval)."""
    k = np.asarray(k, dtype='float64')
    n = np.asarray(n, dtype='float64')
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # At k = 0 or k = n the bound equals p exactly; rounding can put it a hair past p,
    # so keep the interval bracketing p (and inside [0, 1])
    lo = np.clip(centre - half, 0.0, p)
    hi = np.clip(centre + half, p, 1.0)
    return lo, hi


def recovery_summary(df: pd.DataFrame, by: Sequence[str] = ('snr',), z: float = 1.0) -> pd.DataFrame:
    """Completeness per parameter cell.

    Args:
        df (DataFrame): Output of :func:`injection_recovery`.
        by (list of str): Columns to group by, e.g. ['snr', 'drift_rate'].
        z (float): Width of the Wilson interval in standard deviations (1 -> ~68 %).

    Returns:
        pd.DataFrame: indexed by ``by``, with n_injected, n_recovered, completeness,
        completeness_lo/hi (Wilson interval), median_snr_ratio, median_abs_drift_err
        and median_abs_f_mid_err_hz (medians over recovered signals).
    """
    by = [by] if isinstance(by, str) else list(by)
    g = df.groupby(by)
    out = pd.DataFrame({
        'n_injected': g.size(),
        'n_recovered': g['recovered'].sum().astype('int64'),
    })
    out['completeness'] = out['n_recovered'] / out['n_injected']
    lo, hi = _wilson(out['n_recovered'].to_numpy(), out['n_injected'].to_numpy(), z)
    out['completeness_lo'] = lo
    out['completeness_hi'] = hi
    rec = df[df['recovered']]
    gr = rec.groupby(by)
    out['median_snr_ratio'] = gr['snr_ratio'].median()
    out['median_abs_drift_err'] = gr['drift_err'].apply(lambda s: s.abs().median())
    out['median_abs_f_mid_err_hz'] = gr['f_mid_err_hz'].apply(lambda s: s.abs().median())
    return out


def plot_recovery(df: pd.DataFrame, x: str = 'snr', by: str | None = None, ax: Axes | None = None,
                  logx: bool | None = None, z: float = 1.0, **plot_kwargs) -> tuple[Figure, Axes]:
    """Plot completeness against one grid parameter.

    Args:
        df (DataFrame): Output of :func:`injection_recovery`.
        x (str): Column for the x axis ('snr', 'drift_rate' or 'width').
        by (str): Optional column; one line per value.
        ax (Axes): Matplotlib axes to draw on (default: new figure).
        logx (bool): Log x axis. Default: True for x='snr' with all values > 0.
        z (float): Error bar half-width in standard deviations (Wilson interval).
        **plot_kwargs: Passed to ax.errorbar.

    Returns:
        (Figure, Axes): the figure and the axes drawn on.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure
    groups = [(None, df)] if by is None else list(df.groupby(by))
    for key, sub in groups:
        s = recovery_summary(sub, by=[x], z=z).reset_index()
        # matplotlib rejects negative error bars; clip in case lo/hi round past completeness
        yerr = np.clip(np.vstack([s['completeness'] - s['completeness_lo'],
                                  s['completeness_hi'] - s['completeness']]), 0.0, None)
        key_str = f"{key:g}" if isinstance(key, (int, float, np.number)) else str(key)
        label = None if by is None else f"{by} = {key_str}"
        ax.errorbar(s[x], s['completeness'], yerr=yerr, marker='o', capsize=3, label=label, **plot_kwargs)
    if logx is None:
        logx = (x == 'snr') and bool((df[x] > 0).all())
    if logx:
        ax.set_xscale('log')
    units = {'snr': 'injected S/N', 'drift_rate': 'drift rate (Hz/s)', 'width': 'width (Hz)'}
    ax.set_xlabel(units.get(x, x))
    ax.set_ylabel('completeness')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    if by is not None:
        ax.legend(fontsize='small')
    return fig, ax


##########################
# Sensitivity
##########################

def min_flux_density(snr_min: float, sefd: u.Quantity, chan_bw: u.Quantity, t_obs: u.Quantity,
                     n_pol: int = 2, signal_bw: u.Quantity = 1 * u.Hz) -> u.Quantity:
    """Minimum detectable flux density of a narrowband signal (Enriquez et al. 2017, eq. 4).

    ``S_min = snr_min * (SEFD / signal_bw) * sqrt(chan_bw / (n_pol * t_obs))``

    Assumptions: the transmitted signal is no wider than one channel
    (signal_bw <= chan_bw) and stays in one channel for t_obs (no drift smearing);
    the radiometer equation holds; the S/N is that of the channel's power integrated
    over t_obs, which matches hyperseti's S/N for a signal on a drift trial.
    The signal's integrated flux is ``S_min * signal_bw = snr_min * SEFD * sqrt(chan_bw / (n_pol * t_obs))``,
    independent of signal_bw.

    The default ``signal_bw = 1 Hz`` reproduces the form
    ``S_min = snr_min * SEFD * sqrt(chan_bw / (n_pol * t_obs))`` used by Enriquez et al.
    and later Breakthrough Listen papers (e.g. 25 * 10 Jy * sqrt(2.79 Hz / (2 * 300 s)) = 17 Jy).
    Set signal_bw = chan_bw for the flux density of a signal that fills one channel.

    Args:
        snr_min (float): Detection threshold (hyperseti S/N).
        sefd (Quantity): System equivalent flux density (Jy), 2 k T_sys / A_eff.
        chan_bw (Quantity): Channel width delta-nu (Hz); sign is ignored.
        t_obs (Quantity): Integration time (s).
        n_pol (int): Number of polarisations summed.
        signal_bw (Quantity): Transmitted signal bandwidth delta-nu_t (Hz).

    Returns:
        u.Quantity: minimum flux density in Jy.
    """
    sefd = u.Quantity(sefd, u.Jy)
    chan_bw = abs(u.Quantity(chan_bw, u.Hz))
    t_obs = u.Quantity(t_obs, u.s)
    signal_bw = u.Quantity(signal_bw, u.Hz)
    s = snr_min * (sefd / signal_bw) * np.sqrt(chan_bw / (n_pol * t_obs))
    return s.to(u.Jy)


def min_eirp(distance: u.Quantity, s_min: u.Quantity, signal_bw: u.Quantity = 1 * u.Hz) -> u.Quantity:
    """Minimum detectable EIRP: ``EIRP_min = 4 pi d^2 * signal_bw * S_min`` (Enriquez et al. 2017).

    Pass the same signal_bw used for :func:`min_flux_density`; the product
    ``signal_bw * S_min`` (and so EIRP_min) does not depend on it.

    Args:
        distance (Quantity): Distance to the transmitter (e.g. pc, lyr).
        s_min (Quantity): Minimum flux density (Jy).
        signal_bw (Quantity): Transmitted signal bandwidth (Hz).

    Returns:
        u.Quantity: minimum EIRP in W.
    """
    d = u.Quantity(distance).to(u.m)
    return (4 * np.pi * d**2 * u.Quantity(signal_bw, u.Hz) * u.Quantity(s_min, u.Jy)).to(u.W)


def sensitivity(data_array: DataArray, snr_min: float, sefd: u.Quantity, n_pol: int = 2,
                distance: u.Quantity | None = None, signal_bw: u.Quantity = 1 * u.Hz) -> dict:
    """Sensitivity of an observation, taking delta-nu and t_obs from a DataArray.

    ``chan_bw = |frequency step|`` and ``t_obs = N_time * tsamp``.

    Args:
        data_array (DataArray): Observation (time, beam_id, frequency).
        snr_min (float): Detection threshold, e.g. the hitsearch threshold.
        sefd (Quantity): System equivalent flux density (Jy).
        n_pol (int): Polarisations summed.
        distance (Quantity, optional): Distance for EIRP_min.
        signal_bw (Quantity): Transmitted bandwidth, see :func:`min_flux_density`.

    Returns:
        dict: chan_bw (Hz), t_obs (s), s_min (Jy), flux_min (W/m^2, = s_min * signal_bw),
        and eirp_min (W) if distance is given.
    """
    chan_bw = abs(data_array.frequency.step.to(u.Hz))
    n_time = data_array.shape[data_array.dims.index('time')]
    t_obs = (n_time * data_array.time.step).to(u.s)
    s_min = min_flux_density(snr_min, sefd, chan_bw, t_obs, n_pol=n_pol, signal_bw=signal_bw)
    out = {'chan_bw': chan_bw, 't_obs': t_obs, 's_min': s_min,
           'flux_min': (s_min * u.Quantity(signal_bw, u.Hz)).to(u.W / u.m**2)}
    if distance is not None:
        out['eirp_min'] = min_eirp(distance, s_min, signal_bw=signal_bw)
    return out
