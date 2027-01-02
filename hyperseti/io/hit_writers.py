""" Write hit tables as turboSETI .dat files or seticore-compatible Cap'n Proto .hits files

Both formats need observation metadata as well as the hit table. This comes from the
input data file (or its DataArray), which is also used to cut out the filterbank
"stamp" stored with each hit in .hits files.

What each format holds that a hyperseti hit table does not:
    .dat:  SEFD and SEFD_freq (always written as 0, as turboSETI/seticore/bliss do),
           Corrected_Frequency (barycentric, computed from the source position, telescope
           and observation midpoint by hyperseti.observation.barycentric; equal to the uncorrected
           value if those are unknown), Full_number_of_hits (hits per coarse channel).
    .hits: the raw filterbank data around each hit (Filterbank.data), copied from the
           input file; incoherentPower (sum over beams of the power along the hit's
           drift path, see incoherent_power(); equal to power for single-beam data).
Everything else is derived from hit columns or file metadata.

freq_start / freq_end (.dat) span the channels the signal occupies (see
signal_channel_range()): the drift path from its first to its last time step, widened
by the signal's extent (extent_lower / extent_upper) where the hit table has it.
"""
from __future__ import annotations

import os
from types import ModuleType
from typing import IO
import numpy as np
import pandas as pd

from astropy import units as u

from ..core.data_array import DataArray
from ..observation.coarse_channel import get_nfpc
from ..utils.drift import drift_offsets, drift_to_shift
from ..utils.gpu import to_numpy
from ..utils.log import get_logger
from ._atomic import atomic_write

logger = get_logger('hyperseti.io.hit_writers')

CAPNP_SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hit.capnp')


def _as_data_array(data: DataArray | str | os.PathLike) -> tuple[DataArray, bool]:
    """ Accept a DataArray or a filename, returning (DataArray, owned) """
    if isinstance(data, DataArray):
        return data, False
    from .load_data import load_data
    return load_data(data), True


def _obs_metadata(ds: DataArray) -> dict:
    """ Observation metadata needed by both writers """
    if ds.dims != ('time', 'beam_id', 'frequency'):
        raise ValueError(f"Expected dims ('time', 'beam_id', 'frequency'), got {ds.dims}")
    sc = ds.attrs.get('sky_coord', None)
    return {
        'filename': os.path.basename(ds._filename) if ds._filename else ds.attrs.get('name', 'unknown'),
        'source_name': ds.attrs.get('source', ''),
        'tstart': ds.time.time_start.mjd,
        'tsamp': ds.time.step.to('s').value,
        'n_time': ds.shape[0],
        'fch1': ds.frequency.start.to('MHz').value,
        'foff': ds.frequency.step.to('MHz').value,
        'n_chan': ds.shape[2],
        'ra_hours': sc.ra.to('hourangle').value if sc is not None else 0.0,
        'dec_deg': sc.dec.to('deg').value if sc is not None else 0.0,
        'sky_coord': sc,
        'telescope_id': int(ds.attrs.get('telescope_id', 0)),
        'nfpc': get_nfpc(ds),
    }


def drift_steps(drift_rate: np.ndarray, n_time: int, tsamp: float, foff_mhz: float) -> np.ndarray:
    """ seticore driftSteps: channels drifted over the power-of-two-rounded time range

    seticore counts drift over (N_pow2 - 1) timesteps, where N_pow2 is N_time rounded up
    to a power of two. Channel index increases along the frequency axis, so the sign
    follows foff.

    Args:
        drift_rate (np.ndarray): drift rates, in Hz/s.
        n_time (int): number of time steps in the data.
        tsamp (float): time step, in s.
        foff_mhz (float): channel width, in MHz (signed).

    Returns:
        np.ndarray: drift in channels (int32), rounded to the nearest channel.
    """
    n_pow2 = 1 << int(np.ceil(np.log2(max(n_time, 1))))
    return np.round(np.asarray(drift_rate) * (n_pow2 - 1) * tsamp / (foff_mhz * 1e6)).astype('int32')


def _coarse_index(hits: pd.DataFrame, data_nfpc: int | None,
                  nfpc: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """ (coarse channel, index within coarse channel) for each hit

    From nfpc if it is given, else from the hit table's own columns, else from data_nfpc
    (the value for the input data). With none of these, the band is one coarse channel.
    """
    if nfpc is not None:
        data_nfpc = nfpc
    elif (
        'coarse_channel' in hits.columns
        and 'coarse_channel_idx' in hits.columns
        and (hits['coarse_channel'] >= 0).all()
    ):
        return hits['coarse_channel'].to_numpy(), hits['coarse_channel_idx'].to_numpy()
    ch = hits['channel_idx'].to_numpy()
    if data_nfpc is None:
        return np.zeros_like(ch), ch
    return ch // data_nfpc, ch % data_nfpc


def _col_or(hits: pd.DataFrame, name: str, default: float, dtype: str = 'float64') -> np.ndarray:
    """ Column as a numpy array, or a constant if the column is missing; NaN -> default """
    if name in hits.columns:
        v = pd.to_numeric(hits[name], errors='coerce').to_numpy(dtype='float64')
        return np.where(np.isnan(v), default, v).astype(dtype)
    return np.full(len(hits), default, dtype=dtype)


def path_shift(hits: pd.DataFrame, n_time: int, tsamp: float, foff_mhz: float) -> np.ndarray:
    """ Total channel shift of each hit's drift path between its first and last time steps

    Taken from f_end - f_start when the table has f_end (the frequency on the path at the
    last time step), else from drift_rate with utils.drift.drift_to_shift(). Positive shifts
    move to higher channel index (in the direction of foff).

    Args:
        hits (pd.DataFrame): hit table (f_start, drift_rate; f_end if present).
        n_time (int): number of time steps in the data.
        tsamp (float): time step, in s.
        foff_mhz (float): channel width, in MHz (signed).

    Returns:
        np.ndarray: channel shift per hit (int64).
    """
    if len(hits) == 0:
        return np.zeros(0, dtype='int64')
    if 'f_end' in hits.columns:
        df = hits['f_end'].to_numpy(dtype='float64') - hits['f_start'].to_numpy(dtype='float64')
        shift = np.round(df / foff_mhz)
        ok = np.isfinite(shift)
        if ok.all():
            return shift.astype('int64')
    else:
        ok = np.zeros(len(hits), dtype=bool)
        shift = np.zeros(len(hits))
    from_drift = drift_to_shift(hits['drift_rate'].to_numpy(dtype='float64'), n_time, tsamp, foff_mhz * 1e6)
    return np.where(ok, shift, from_drift).astype('int64')


def signal_channel_range(hits: pd.DataFrame, n_time: int, tsamp: float, foff_mhz: float,
                         padding: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """ Channel offsets, relative to channel_idx, of the lowest and highest channel a signal occupies

    The range covers the drift path from the first to the last time step (offsets 0 and
    path_shift()), widened by the signal's extent in the dedoppler plane (extent_lower <= 0
    <= extent_upper, taken as 0 if absent) and by padding channels either side.

    Args:
        hits (pd.DataFrame): hit table (f_start, drift_rate; f_end, extent_lower and
            extent_upper if present).
        n_time (int): number of time steps in the data.
        tsamp (float): time step, in s.
        foff_mhz (float): channel width, in MHz (signed).
        padding (int): extra channels either side.

    Returns:
        lo, hi (np.ndarray of int64): inclusive offsets, lo <= 0 <= hi
    """
    shift = path_shift(hits, n_time, tsamp, foff_mhz)
    ex_l = np.minimum(_col_or(hits, 'extent_lower', 0, 'int64'), 0)
    ex_u = np.maximum(_col_or(hits, 'extent_upper', 0, 'int64'), 0)
    lo = np.minimum(shift, 0) + ex_l - int(padding)
    hi = np.maximum(shift, 0) + ex_u + int(padding)
    return lo, hi


def signal_frequency_range(hits: pd.DataFrame, n_time: int, tsamp: float,
                           foff_mhz: float) -> tuple[np.ndarray, np.ndarray]:
    """ Lowest and highest frequency (MHz, channel centres) a signal occupies

    The frequencies of the outermost channels from signal_channel_range(), relative to
    f_start (the frequency of channel_idx), so the result is the same for either sign of
    foff.

    Args:
        hits (pd.DataFrame): hit table (f_start, drift_rate; f_end, extent_lower and
            extent_upper if present).
        n_time (int): number of time steps in the data.
        tsamp (float): time step, in s.
        foff_mhz (float): channel width, in MHz (signed).

    Returns:
        (f_lo, f_hi): np.ndarray (float64) of the lowest and highest frequency per hit, in MHz.
    """
    lo, hi = signal_channel_range(hits, n_time, tsamp, foff_mhz)
    f0 = hits['f_start'].to_numpy(dtype='float64')
    fa, fb = f0 + lo * foff_mhz, f0 + hi * foff_mhz
    return np.minimum(fa, fb), np.maximum(fa, fb)


def _resolve_rest_frame(rest_frame: str | None, barycentric: bool) -> str:
    """``rest_frame`` if given, else the frame the legacy ``barycentric`` flag selects."""
    from ..observation.barycentric import check_rest_frame
    return check_rest_frame(rest_frame if rest_frame is not None
                            else ('barycentric' if barycentric else 'topocentric'))


def add_rest_frame_args(parser) -> None:
    """Add ``--rest-frame`` (alias ``--restframe``) and the legacy ``--no-barycentric`` to a CLI.

    Both set ``args.rest_frame``; ``--no-barycentric`` means ``--rest-frame topocentric``.

    Args:
        parser (argparse.ArgumentParser): parser to extend.
    """
    from ..observation.barycentric import REST_FRAMES
    parser.add_argument('--rest-frame', '--restframe', dest='rest_frame', choices=REST_FRAMES,
                        default='barycentric',
                        help=".dat: frame of Corrected_Frequency (default: barycentric; "
                             "topocentric writes the uncorrected frequency)")
    parser.add_argument('--no-barycentric', dest='rest_frame', action='store_const', const='topocentric',
                        help="Same as --rest-frame topocentric (kept for older scripts)")


def dat_corrected_frequency(f_topo: np.ndarray, ds: DataArray, barycentric: bool = True,
                            telescope: str | int | None = None,
                            rest_frame: str | None = None) -> tuple[np.ndarray, bool]:
    """ Corrected_Frequency for .dat files: the frequency in the chosen rest frame

    Args:
        f_topo (np.ndarray): topocentric frequencies, in MHz.
        ds (DataArray): input data, for the source position, telescope and observation
            midpoint (see hyperseti.observation.barycentric.barycentric_velocity).
        barycentric (bool): legacy switch, used when ``rest_frame`` is None: True means
            'barycentric', False 'topocentric'.
        telescope (str, int or None): telescope name or sigproc ID, overriding the file's
            telescope_id (None: use the file's).
        rest_frame (str or None): 'barycentric', 'lsrk' or 'topocentric' (overrides ``barycentric``).

    Returns:
        (f_corr, corrected): f_corr equals f_topo, with one warning, when the source
        position or telescope is unknown (or the frame is 'topocentric', without a warning).

    Raises:
        ValueError: unknown rest frame.
    """
    frame = _resolve_rest_frame(rest_frame, barycentric)
    if frame == 'topocentric':
        return np.asarray(f_topo, dtype='float64'), False
    from ..observation.barycentric import rest_frame_velocity, rest_frame_frequency, BarycentricUnavailable
    try:
        v = rest_frame_velocity(ds, frame, telescope=telescope)
    except BarycentricUnavailable as e:
        logger.warning(f"Corrected_Frequency written equal to Uncorrected_Frequency: "
                       f"no {frame} correction ({e})")
        return np.asarray(f_topo, dtype='float64'), False
    logger.info(f"{frame.capitalize()} correction: v_corr = {v.to('m/s').value:.3f} m/s")
    return rest_frame_frequency(np.asarray(f_topo, dtype='float64'), v), True


DAT_COLUMNS = ["Top_Hit_#", "Drift_Rate", "SNR", "Uncorrected_Frequency", "Corrected_Frequency",
               "Index", "freq_start", "freq_end", "SEFD", "SEFD_freq", "Coarse_Channel_Number",
               "Full_number_of_hits"]


def write_dat_header(fh: IO[str], file_id: str, source_name: str, tstart: float, ra_str: str, dec_str: str,
                     tsamp: float, foff_mhz: float, max_drift_rate: float, obs_length: float,
                     extra_columns: bool = False) -> None:
    """ Write the turboSETI .dat header (shared with hyperseti.cli.tsdat)

    Args:
        fh (IO[str]): open text file to write to.
        file_id (str): file name for the 'File ID' line.
        source_name (str): source name.
        tstart (float): observation start, MJD.
        ra_str (str): right ascension, formatted (e.g. 'hms').
        dec_str (str): declination, formatted (e.g. 'dms').
        tsamp (float): time step, in s.
        foff_mhz (float): channel width, in MHz (written in Hz).
        max_drift_rate (float): max drift rate searched, in Hz/s.
        obs_length (float): observation length, in s.
        extra_columns (bool): add the BlkSK and SK column names.
    """
    fh.write("# -------------------------- o --------------------------\n")
    fh.write(f"# File ID: {file_id} \n")
    fh.write("# -------------------------- o --------------------------\n")
    fh.write(f"# Source:{source_name}\n")
    fh.write(f"# MJD: {tstart:18.12f}\tRA: {ra_str}\tDEC: {dec_str}\n")
    fh.write(f"# DELTAT: {tsamp:10.6f}\tDELTAF(Hz): {foff_mhz * 1e6:10.6f}\t"
             f"max_drift_rate: {max_drift_rate:10.6f}\tobs_length: {obs_length:10.6f}\n")
    cols = DAT_COLUMNS + (["BlkSK", "SK"] if extra_columns else [])
    fh.write("# --------------------------\n# " + " \t".join(cols) + " \t\n# --------------------------\n")


def format_dat_row(tophit_count: int, drift_rate: float, snr: float, f_start: float,
                   f_corr: float, channel_idx: int, f_lo: float, f_hi: float,
                   coarse_channel: int, n_hits: int) -> str:
    """Format one hit row in the 12-column turboSETI .dat layout (without trailing newline)."""
    return (
        f"{tophit_count:06d}\t{drift_rate:10.6f}\t{snr:10.6f}\t{f_start:14.6f}\t"
        f"{f_corr:14.6f}\t{int(channel_idx)}\t{f_lo:14.6f}\t{f_hi:14.6f}\t"
        f"0.0\t0.000000\t{int(coarse_channel)}\t{int(n_hits)}"
    )


def write_dat(hits: pd.DataFrame, filename: str | os.PathLike, data: DataArray | str | os.PathLike,
              max_drift_rate: float | u.Quantity | None=None,
              extra_columns: bool=False, barycentric: bool=True, obs_length: float | None=None,
              telescope: str | int | None=None, rest_frame: str | None=None,
              nfpc: int | None=None) -> None:
    """ Write hits as a turboSETI-format .dat file

    Args:
        hits (pd.DataFrame): hyperseti hit table
        filename (str): output filename (.dat)
        data (DataArray or str): input data (or filename) the hits were found in
        max_drift_rate (float or Quantity): max drift rate searched (Hz/s), for the header.
                                Defaults to the largest ``abs(drift_rate)`` in the table.
        extra_columns (bool): append seticore2-style BlkSK and SK columns
                              (from blk_sk and hit_sk). Off by default, as turboSETI
                              tools expect exactly 12 columns.
        barycentric (bool): legacy switch, used when ``rest_frame`` is None: True writes
                            the barycentric frequency in Corrected_Frequency (needs the
                            source position and a known telescope), False the topocentric
        rest_frame (str): 'barycentric', 'lsrk' or 'topocentric' frame for Corrected_Frequency.
                          A hit table that already has ``f_corrected`` in that frame
                          (``hits.attrs['rest_frame']``, set by find_et) is used as is,
                          unless ``telescope`` is given.
        obs_length (float): observation length (s) for the header. Defaults to
                            N_time * tsamp of the data.
        telescope (str or int): telescope name or sigproc ID, overriding the file's
                                telescope_id for the barycentric correction
        nfpc (int or None): fine channels per coarse channel, for Coarse_Channel_Number and
                            Index. None uses the hit table's coarse_channel columns, else
                            the value from the file header or known channelisations.

    Raises:
        ValueError: if filename is the input data file.

    Notes:
        Uncorrected_Frequency is the frequency at the first timestep (f_start).
        Corrected_Frequency is f_start / (1 + v_corr / c), with v_corr from
        hyperseti.observation.barycentric.rest_frame_velocity at the observation midpoint.
        freq_start / freq_end are the lowest / highest channel-centre frequency the signal
        occupies: the drift path plus extent_lower / extent_upper (signal_frequency_range).
        Index is the channel index within the coarse channel.
    """
    ds, owned = _as_data_array(data)
    try:
        md = _obs_metadata(ds)
        if max_drift_rate is None:
            max_drift_rate = float(np.abs(hits['drift_rate']).max()) if len(hits) else 0.0
        elif isinstance(max_drift_rate, u.Quantity):
            max_drift_rate = float(max_drift_rate.to('Hz/s').value)
        if obs_length is None:
            obs_length = md['n_time'] * md['tsamp']

        sc = md['sky_coord']
        ra_str = sc.ra.to_string(unit=u.hour, sep='hms', precision=4) if sc is not None else '0.0'
        dec_str = sc.dec.to_string(unit=u.deg, sep='dms', precision=4) if sc is not None else '0.0'

        cc, idx = _coarse_index(hits, md['nfpc'], nfpc)
        f_start = hits['f_start'].to_numpy(dtype='float64')
        f_lo, f_hi = signal_frequency_range(hits, md['n_time'], md['tsamp'], md['foff'])
        frame = _resolve_rest_frame(rest_frame, barycentric)
        if telescope is None and 'f_corrected' in hits.columns and hits.attrs.get('rest_frame') == frame:
            f_corr = hits['f_corrected'].to_numpy(dtype='float64')
        elif len(hits) == 0:
            f_corr = f_start
        else:
            f_corr, _ = dat_corrected_frequency(f_start, ds, telescope=telescope, rest_frame=frame)
        n_per_cc = pd.Series(cc).map(pd.Series(cc).value_counts()).to_numpy()

        with atomic_write(filename, input_filename=ds._filename) as tmp, open(tmp, 'w') as fh:
            write_dat_header(fh, md['filename'], md['source_name'], md['tstart'], ra_str, dec_str,
                             md['tsamp'], md['foff'], max_drift_rate, obs_length, extra_columns)
            blk = _col_or(hits, 'blk_sk', 0.0)
            hsk = _col_or(hits, 'hit_sk', 0.0)
            drift = hits['drift_rate'].to_numpy(dtype='float64')
            snr = hits['snr'].to_numpy(dtype='float64')
            for ii in range(len(hits)):
                line = format_dat_row(
                    ii + 1, drift[ii], snr[ii], f_start[ii], f_corr[ii],
                    int(idx[ii]), f_lo[ii], f_hi[ii], int(cc[ii]), int(n_per_cc[ii]),
                )
                if extra_columns:
                    line += f"\t{blk[ii]:10.4f}\t{hsk[ii]:10.4f}"
                fh.write(line + "\n")
    finally:
        if owned:
            ds.close()
    logger.info(f"write_dat: wrote {len(hits)} hits to {filename}")


def _read_channels(ds: DataArray, c_lo: int, c_hi: int) -> np.ndarray:
    """ Raw data (time, beam, c_lo:c_hi) as float64 numpy, for h5py / numpy / cupy backed arrays """
    return to_numpy(ds.data[:, :, c_lo:c_hi]).astype('float64')


def incoherent_power(hits: pd.DataFrame, data: DataArray | str | os.PathLike,
                     baseline_margin: int = 40) -> np.ndarray:
    """ Incoherent sum over beams of the power along each hit's drift path

    For each hit and each beam b of the input data:

        P_b = (1 / (N_t * w)) sum_t sum_{k in W} [ raw[t, b, c(t) + k] - L_b ]

    where c(t) = channel_idx + drift_offsets(shift, t, N_time) is the hit's drift path
    (the dedoppler convention), W the boxcar window {-(w // 2), ..., w - 1 - w // 2} of
    width w = boxcar_size, and L_b the median of beam b's raw data over the time steps and
    channels within baseline_margin of the path, excluding the path +/- extent itself.
    incoherentPower = sum_b P_b.

    This is the same normalisation as the hit table's power column (rfi.hit_features:
    snr * scale / sqrt(N_time * w), i.e. the mean raw power above the bandpass level per
    time-frequency pixel), so for the hit's own beam P_b ~ power;
    only the bandpass level is estimated locally here, because the normalisation applied
    in the pipeline is not stored per channel. Samples off the band edge are skipped.

    Args:
        hits (pd.DataFrame): hit table (channel_idx, f_start, drift_rate; uses f_end,
                             boxcar_size, extent_lower/upper if present)
        data (DataArray or str): raw input data (time, beam, frequency), or filename
        baseline_margin (int): channels either side of the path used for the baseline

    Returns:
        np.ndarray: incoherent power per hit (float64); 0 for hits wholly off the band.
    """
    ds, owned = _as_data_array(data)
    try:
        md = _obs_metadata(ds)
        n_time, n_chan = md['n_time'], md['n_chan']
        out = np.zeros(len(hits), dtype='float64')
        if len(hits) == 0:
            return out
        shift = path_shift(hits, n_time, md['tsamp'], md['foff'])
        lo_off, hi_off = signal_channel_range(hits, n_time, md['tsamp'], md['foff'])
        ex_l = np.minimum(_col_or(hits, 'extent_lower', 0, 'int64'), 0)
        ex_u = np.maximum(_col_or(hits, 'extent_upper', 0, 'int64'), 0)
        box = np.maximum(_col_or(hits, 'boxcar_size', 1, 'int64'), 1)
        chan = hits['channel_idx'].to_numpy(dtype='int64')
        t = np.arange(n_time)
        for ii in range(len(hits)):
            w = int(box[ii])
            k = np.arange(w) - w // 2
            path = chan[ii] + drift_offsets(shift[ii], t, n_time)               # (T,)
            # Region read from the file: signal +/- boxcar +/- baseline margin
            c_lo = max(int(chan[ii] + lo_off[ii] + k[0] - baseline_margin), 0)
            c_hi = min(int(chan[ii] + hi_off[ii] + k[-1] + baseline_margin) + 1, n_chan)
            if c_hi <= c_lo:
                continue
            x = _read_channels(ds, c_lo, c_hi)                                   # (T, B, C)
            cols = np.arange(c_lo, c_hi)

            # Baseline: exclude the channels the signal occupies at each time step
            ex_lo = path + ex_l[ii] + k[0]
            ex_hi = path + ex_u[ii] + k[-1]
            off_sig = (cols[None, :] < ex_lo[:, None]) | (cols[None, :] > ex_hi[:, None])   # (T, C)
            if off_sig.sum() < 2:
                off_sig = np.ones_like(off_sig)
            level = np.median(np.moveaxis(x, 1, 0)[:, off_sig], axis=1)        # (B,)

            # Power along the path (boxcar-weighted), mean over on-band time steps
            pc = path[:, None] + k[None, :]                                      # (T, w)
            on = (pc >= 0) & (pc < n_chan)
            on_t = on.all(axis=1)
            if not on_t.any():
                continue
            vals = x[t[:, None], :, np.clip(pc - c_lo, 0, c_hi - c_lo - 1)]      # (T, w, B)
            excess = (vals - level[None, None, :]).mean(axis=1)                 # (T, B)
            out[ii] = excess[on_t].mean(axis=0).sum()
        return out
    finally:
        if owned:
            ds.close()


def _load_capnp_schema() -> ModuleType:
    """Load the Cap'n Proto hit schema (hit.capnp), raising ImportError without pycapnp."""
    try:
        import capnp
    except ImportError as e:
        raise ImportError("Writing .hits files needs pycapnp: pip install pycapnp") from e
    capnp.remove_import_hook()
    return capnp.load(CAPNP_SCHEMA)


def write_hits_capnp(hits: pd.DataFrame, filename: str | os.PathLike, data: DataArray | str | os.PathLike,
                     stamp_margin: int=40, include_data: bool=True, nfpc: int | None=None) -> None:
    """ Write hits as a seticore-compatible Cap'n Proto .hits file

    Each hit is a Hit message (Signal + Filterbank), written back-to-back as seticore
    does, so the files can be read by seticore/seticore2 tools and bliss.

    Args:
        hits (pd.DataFrame): hyperseti hit table
        filename (str): output filename (.hits)
        data (DataArray or str): input data (or filename) the hits were found in. Its raw
                                 (un-normalized) values are copied into each stamp.
        stamp_margin (int): extra channels either side of the drift path in each stamp
                            (seticore uses 40)
        include_data (bool): include the filterbank stamp (Filterbank.data)
        nfpc (int or None): fine channels per coarse channel. None uses the hit table's
                            coarse_channel columns, else the value from the file header or
                            known channelisations.

    Notes:
        Signal.incoherentPower: for multi-beam data, the sum over beams of the power along
        the hit's drift path (incoherent_power(), or the table's incoherent_power column if
        present), normalised as Signal.power. For single-beam data it equals power.

        Signal.driftSteps follows seticore (drift_steps()), and each stamp covers that
        drift +/- stamp_margin channels, clipped to the hit's coarse channel (to the band
        if the coarse channel width is unknown).

    Raises:
        ValueError: if filename is the input data file.
        ImportError: if pycapnp is not installed.
    """
    hit_capnp = _load_capnp_schema()
    ds, owned = _as_data_array(data)
    try:
        md = _obs_metadata(ds)
        cc, idx = _coarse_index(hits, md['nfpc'], nfpc)
        coarse_start = hits['channel_idx'].to_numpy(dtype='int64') - idx
        coarse_width = nfpc or md['nfpc']
        if coarse_width is None or (idx >= coarse_width).any():
            # Unknown, or the table was made with wider coarse channels than the header says
            coarse_width = md['n_chan']
        dsteps = drift_steps(hits['drift_rate'].to_numpy(), md['n_time'], md['tsamp'], md['foff'])
        beams = _col_or(hits, 'beam_idx', 0, 'int64')
        power = _col_or(hits, 'power', 0.0, 'float64')
        if 'incoherent_power' in hits.columns:
            inc_power = _col_or(hits, 'incoherent_power', 0.0)
        elif ds.shape[1] == 1 and 'power' in hits.columns:
            inc_power = power
        else:
            inc_power = incoherent_power(hits, ds, baseline_margin=stamp_margin)

        with atomic_write(filename, input_filename=ds._filename) as tmp, open(tmp, 'wb') as fh:
            for ii, row in enumerate(hits.itertuples(index=False)):
                msg = hit_capnp.Hit.new_message()
                sig = msg.init('signal')
                sig.frequency = float(row.f_start)
                sig.index = int(idx[ii])
                sig.driftSteps = int(dsteps[ii])
                sig.driftRate = float(row.drift_rate)
                sig.snr = float(row.snr)
                sig.coarseChannel = int(cc[ii])
                sig.beam = int(beams[ii])
                sig.numTimesteps = int(md['n_time'])
                sig.power = float(power[ii])
                sig.incoherentPower = float(inc_power[ii])

                # Stamp: drift path +/- margin, clipped to the coarse channel and total channels
                c0 = int(coarse_start[ii])
                lo = max(min(idx[ii], idx[ii] + dsteps[ii]) - stamp_margin, 0)
                hi = min(max(idx[ii], idx[ii] + dsteps[ii]) + stamp_margin + 1,
                         coarse_width, md['n_chan'] - c0)
                fb = msg.init('filterbank')
                fb.sourceName = str(md['source_name'])
                fb.fch1 = float(md['fch1'] + (c0 + lo) * md['foff'])
                fb.foff = float(md['foff'])
                fb.tstart = float(md['tstart'])
                fb.tsamp = float(md['tsamp'])
                fb.ra = float(md['ra_hours'])
                fb.dec = float(md['dec_deg'])
                fb.telescopeId = md['telescope_id']
                fb.numTimesteps = int(md['n_time'])
                fb.numChannels = int(max(hi - lo, 0))
                fb.coarseChannel = int(cc[ii])
                fb.startChannel = int(lo)
                fb.beam = int(beams[ii])
                if include_data:
                    stamp = to_numpy(ds.data[:, int(beams[ii]), c0 + lo:c0 + hi]).astype('float32', copy=False)
                    fb.data = stamp.ravel().tolist()
                msg.write(fh)
    finally:
        if owned:
            ds.close()
    logger.info(f"write_hits_capnp: wrote {len(hits)} hits to {filename}")


def read_hits_capnp(filename: str | os.PathLike) -> list[dict]:
    """ Read a .hits file into a list of dicts (signal and filterbank fields)

    Args:
        filename (str or PathLike): .hits file, as written by write_hits_capnp or seticore.

    Returns:
        list[dict]: one dict per hit, with 'signal' and 'filterbank' sub-dicts.

    Raises:
        ImportError: if pycapnp is not installed.
    """
    hit_capnp = _load_capnp_schema()
    out = []
    with open(filename, 'rb') as fh:
        for msg in hit_capnp.Hit.read_multiple(fh, traversal_limit_in_words=2**62):
            d = msg.to_dict()
            out.append(d)
    return out
