""" Write hit tables as turboSETI .dat files or seticore-compatible Cap'n Proto .hits files

Both formats need observation metadata as well as the hit table. This comes from the
input data file (or its DataArray), which is also used to cut out the filterbank
"stamp" stored with each hit in .hits files.

What each format holds that a hyperseti hit table does not:
    .dat:  SEFD and SEFD_freq (always written as 0, as turboSETI/seticore/bliss do),
           Corrected_Frequency (barycentric; written equal to the uncorrected value,
           as turboSETI/seticore/bliss do), Full_number_of_hits (hits per coarse channel).
    .hits: the raw filterbank data around each hit (Filterbank.data), copied from the
           input file; incoherentPower (multi-beam beamformer output only, written as 0).
Everything else is derived from hit columns or file metadata.
"""
import os
import numpy as np
import pandas as pd

from astropy import units as u

from ..data_array import DataArray
from ..coarse_channel import get_nfpc
from ..log import get_logger
logger = get_logger('hyperseti.io.hit_writers')

CAPNP_SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hit.capnp')


def _as_data_array(data) -> tuple[DataArray, bool]:
    """ Accept a DataArray or a filename, returning (DataArray, owned) """
    if isinstance(data, DataArray):
        return data, False
    from .load_data import load_data
    return load_data(data), True


def _obs_metadata(ds: DataArray) -> dict:
    """ Observation metadata needed by both writers """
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
    """
    n_pow2 = 1 << int(np.ceil(np.log2(max(n_time, 1))))
    return np.round(np.asarray(drift_rate) * (n_pow2 - 1) * tsamp / (foff_mhz * 1e6)).astype('int32')


def _coarse_index(hits: pd.DataFrame, nfpc: int) -> (np.ndarray, np.ndarray):
    """ (coarse channel, index within coarse channel) for each hit """
    if 'coarse_channel' in hits.columns and (hits['coarse_channel'] >= 0).all():
        return hits['coarse_channel'].to_numpy(), hits['coarse_channel_idx'].to_numpy()
    ch = hits['channel_idx'].to_numpy()
    if nfpc is None:
        return np.zeros_like(ch), ch
    return ch // nfpc, ch % nfpc


def write_dat(hits: pd.DataFrame, filename: str, data, max_drift_rate: float=None,
              extra_columns: bool=False):
    """ Write hits as a turboSETI-format .dat file

    Args:
        hits (pd.DataFrame): hyperseti hit table
        filename (str): output filename (.dat)
        data (DataArray or str): input data (or filename) the hits were found in
        max_drift_rate (float): max drift rate searched (Hz/s), for the header.
                                Defaults to the largest |drift_rate| in the table.
        extra_columns (bool): append seticore2-style BlkSK and SK columns
                              (from blk_sk and hit_sk). Off by default, as turboSETI
                              tools expect exactly 12 columns.

    Notes:
        Uncorrected_Frequency is the frequency at the first timestep (f_start);
        freq_start / freq_end are the lowest / highest frequency on the drift path.
        Index is the channel index within the coarse channel.
    """
    ds, owned = _as_data_array(data)
    try:
        md = _obs_metadata(ds)
        if max_drift_rate is None:
            max_drift_rate = float(np.abs(hits['drift_rate']).max()) if len(hits) else 0.0
        elif isinstance(max_drift_rate, u.Quantity):
            max_drift_rate = float(max_drift_rate.to('Hz/s').value)
        obs_len = md['n_time'] * md['tsamp']

        sc = md['sky_coord']
        ra_str = sc.ra.to_string(unit=u.hour, sep='hms', precision=4) if sc is not None else '0.0'
        dec_str = sc.dec.to_string(unit=u.deg, sep='dms', precision=4) if sc is not None else '0.0'

        cc, idx = _coarse_index(hits, md['nfpc'])
        f_start = hits['f_start'].to_numpy()
        f_end = hits['f_end'].to_numpy() if 'f_end' in hits.columns else \
            f_start + hits['drift_rate'].to_numpy() * obs_len / 1e6
        n_per_cc = pd.Series(cc).map(pd.Series(cc).value_counts()).to_numpy()

        with open(filename, 'w') as fh:
            fh.write("# -------------------------- o --------------------------\n")
            fh.write(f"# File ID: {md['filename']} \n")
            fh.write("# -------------------------- o --------------------------\n")
            fh.write(f"# Source:{md['source_name']}\n")
            fh.write(f"# MJD: {md['tstart']:18.12f}\tRA: {ra_str}\tDEC: {dec_str}\n")
            fh.write(f"# DELTAT: {md['tsamp']:10.6f}\tDELTAF(Hz): {md['foff'] * 1e6:10.6f}\t"
                     f"max_drift_rate: {max_drift_rate:10.6f}\tobs_length: {obs_len:10.6f}\n")
            cols = ["Top_Hit_#", "Drift_Rate", "SNR", "Uncorrected_Frequency", "Corrected_Frequency",
                    "Index", "freq_start", "freq_end", "SEFD", "SEFD_freq", "Coarse_Channel_Number",
                    "Full_number_of_hits"]
            if extra_columns:
                cols += ["BlkSK", "SK"]
            fh.write("# --------------------------\n# " + " \t".join(cols) + " \t\n# --------------------------\n")

            blk = hits['blk_sk'].to_numpy() if 'blk_sk' in hits.columns else np.zeros(len(hits))
            hsk = hits['hit_sk'].to_numpy() if 'hit_sk' in hits.columns else np.zeros(len(hits))
            for ii, row in enumerate(hits.itertuples(index=False)):
                f0 = f_start[ii]
                line = (f"{ii + 1:06d}\t{row.drift_rate:10.6f}\t{row.snr:10.6f}\t{f0:14.6f}\t{f0:14.6f}\t"
                        f"{int(idx[ii])}\t{min(f0, f_end[ii]):14.6f}\t{max(f0, f_end[ii]):14.6f}\t"
                        f"0.0\t0.000000\t{int(cc[ii])}\t{int(n_per_cc[ii])}")
                if extra_columns:
                    line += f"\t{blk[ii]:10.4f}\t{hsk[ii]:10.4f}"
                fh.write(line + "\n")
    finally:
        if owned:
            ds.close()
    logger.info(f"write_dat: wrote {len(hits)} hits to {filename}")


def _load_capnp_schema():
    try:
        import capnp
    except ImportError as e:
        raise ImportError("Writing .hits files needs pycapnp: pip install pycapnp") from e
    capnp.remove_import_hook()
    return capnp.load(CAPNP_SCHEMA)


def write_hits_capnp(hits: pd.DataFrame, filename: str, data, stamp_margin: int=40,
                     include_data: bool=True):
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
    """
    hit_capnp = _load_capnp_schema()
    ds, owned = _as_data_array(data)
    try:
        md = _obs_metadata(ds)
        nfpc = md['nfpc'] or md['n_chan']
        cc, idx = _coarse_index(hits, md['nfpc'])
        dsteps = drift_steps(hits['drift_rate'].to_numpy(), md['n_time'], md['tsamp'], md['foff'])
        beams = hits['beam_idx'].to_numpy() if 'beam_idx' in hits.columns else np.zeros(len(hits), int)
        power = hits['power'].to_numpy() if 'power' in hits.columns else np.zeros(len(hits))

        with open(filename, 'wb') as fh:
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
                sig.incoherentPower = 0.0

                # Stamp: drift path +/- margin, clipped to the coarse channel and total channels
                c0 = int(cc[ii]) * nfpc
                lo = max(min(idx[ii], idx[ii] + dsteps[ii]) - stamp_margin, 0)
                hi = min(max(idx[ii], idx[ii] + dsteps[ii]) + stamp_margin + 1, nfpc, md['n_chan'] - c0)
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
                    stamp = ds.data[:, int(beams[ii]), c0 + lo:c0 + hi]
                    if hasattr(stamp, 'get'):          # cupy array -> numpy
                        stamp = stamp.get()
                    stamp = np.asarray(stamp, dtype='float32')
                    fb.data = stamp.ravel().tolist()
                msg.write(fh)
    finally:
        if owned:
            ds.close()
    logger.info(f"write_hits_capnp: wrote {len(hits)} hits to {filename}")


def read_hits_capnp(filename: str) -> list:
    """ Read a .hits file into a list of dicts (signal and filterbank fields) """
    hit_capnp = _load_capnp_schema()
    out = []
    with open(filename, 'rb') as fh:
        for msg in hit_capnp.Hit.read_multiple(fh, traversal_limit_in_words=2**62):
            d = msg.to_dict()
            out.append(d)
    return out
