""" hyperseti stamps: per-hit cutouts of the dynamic spectrum, saved in one HDF5 file

seticore's .stamps files hold raw complex voltages around each hit, for every antenna,
so that hits can be re-beamformed. hyperseti searches filterbank (power) data, which has
no voltages, so it cannot write that format. Instead a hyperseti stamps file holds, for
each hit, the filterbank cutout (time, beam, frequency) covering its drift path, the
signal's extent and some padding, together with the hit row and the metadata needed to
rebuild the time and frequency axes.

File layout (HDF5, written with h5py):

    /                       attrs: format='hyperseti-stamps', version, n_stamps,
                                   source_file, source_name, telescope_id, tstart (MJD),
                                   tsamp (s), fch1 (MHz, of the source file), foff (MHz),
                                   n_time, n_beam, n_chan (of the source file),
                                   ra_deg / dec_deg (if known), padding, normalized
    /hits/<column>          the hit table, one 1-D dataset per column (row i = stamp i)
    /stamps/<i:06d>         float32 (n_time, n_beam_stamp, n_chan_stamp), gzip + shuffle
                            attrs: hit_row, chan_start (absolute channel of column 0),
                                   fch1 (MHz, frequency of column 0), foff (MHz),
                                   beam_start, n_clip_lower / n_clip_upper (channels lost
                                   at the band edges), normalization ('none',
                                   'gulp', 'stamp', or 'gulp+stamp' if beams differ)

Each cutout spans channel_idx + [min(0, shift) + extent_lower - padding,
max(0, shift) + extent_upper + padding], where shift is the drift path's total channel
shift (hit_writers.signal_channel_range), clipped to the band.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import h5py
from astropy import units as u

from ..core.data_array import DataArray
from ..core.dimension_scale import DimensionScale, TimeScale
from ..processing.preprocess import normalize_cutout
from ..utils.gpu import to_numpy
from ..utils.log import get_logger
from ._atomic import atomic_write
from .hit_writers import _as_data_array, _obs_metadata, signal_channel_range

logger = get_logger('hyperseti.io.stamps')

STAMPS_FORMAT = 'hyperseti-stamps'
STAMPS_VERSION = 1


def _hit_beam(hit: pd.Series) -> int:
    """ Beam index of a hit row (0 if beam_idx is missing or NaN) """
    b = hit.get('beam_idx', 0)
    return 0 if (b is None or pd.isna(b)) else int(b)


def _normalize_stamp(x: np.ndarray, hit: pd.Series, chan0: int, chanX: int,
                     gulp_chan0: int, beam_start: int,
                     full_data_array: DataArray | None = None) -> tuple[np.ndarray, str]:
    """ Normalise a stamp (time, beam, chan) as the pipeline did, else by robust stamp stats

    Uses the hit's moving-average bandpass parameters (``bandpass_window``,
    ``b{beam}_bp_centre`` / ``_spread``) or ``b{beam}_gulp_mean`` / ``_std`` (and
    ``b{beam}_gulp_poly_c*`` if ``n_poly >= 1``), as ``HitBrowser.extract_hit`` does.
    Beams without those columns use the median and ``1.4826 * MAD`` of the stamp itself.
    """
    out, _, method = normalize_cutout(
        x, hit, chan0=chan0, chanX=chanX, gulp_chan0=gulp_chan0,
        beam_start=beam_start, full_data_array=full_data_array, fallback_stamp_stats=True,
    )
    return out, method


def _write_hit_table(grp: h5py.Group, hits: pd.DataFrame) -> None:
    """ Store a DataFrame as one dataset per column (strings as UTF-8) """
    for col in hits.columns:
        v = hits[col]
        if pd.api.types.is_bool_dtype(v) or pd.api.types.is_numeric_dtype(v):
            if pd.api.types.is_extension_array_dtype(v.dtype):
                if v.isna().any():
                    arr = v.to_numpy(dtype='float64', na_value=np.nan)
                else:
                    arr = v.to_numpy(dtype=v.dtype.numpy_dtype)
            else:
                arr = v.to_numpy()
            grp.create_dataset(str(col), data=arr)
        else:
            grp.create_dataset(
                str(col),
                data=v.fillna('').astype(str).to_numpy(dtype=object),
                dtype=h5py.string_dtype('utf-8'),
            )
    grp.attrs['columns'] = [str(c) for c in hits.columns]


def _read_hit_table(grp: h5py.Group) -> pd.DataFrame:
    """ Read a DataFrame written by _write_hit_table, keeping the column order """
    cols = list(grp.attrs.get('columns', list(grp.keys())))
    out = {}
    for c in cols:
        d = grp[c]
        out[c] = d.asstr()[()] if h5py.check_string_dtype(d.dtype) else d[()]
    return pd.DataFrame(out, columns=cols)


def write_stamps(hits: pd.DataFrame, data: DataArray | str | os.PathLike, filename: str | os.PathLike,
                 padding: int = 40, normalized: bool = False, all_beams: bool = True,
                 compression: str | None = 'gzip', compression_opts: int = 4) -> str | os.PathLike:
    """ Write a hyperseti stamps file: one filterbank cutout per hit, with its hit row

    Args:
        hits (pd.DataFrame): hit table (channel_idx, f_start, drift_rate; uses f_end,
                             extent_lower/upper, beam_idx, gulp_channel_idx and the
                             b{beam}_gulp_* normalisation columns if present)
        data (DataArray or str): raw input data (or its filename) the hits were found in
        filename (str): output HDF5 filename (e.g. obs.stamps.h5)
        padding (int): extra channels either side of the drift path + extent
        normalized (bool): store normalised data (the pipeline's per-gulp normalisation from
                           the hit table if available, else per-stamp median / MAD)
                           instead of raw values
        all_beams (bool): cut out every beam (True), or only the hit's beam
        compression (str): h5py compression filter ('gzip', 'lzf' or None)
        compression_opts (int): gzip level (ignored for other filters)

    Returns:
        str or PathLike: filename, as passed in.
    """
    ds, owned = _as_data_array(data)
    try:
        md = _obs_metadata(ds)
        n_beam = ds.shape[1]
        hits = hits.reset_index(drop=True)
        lo_off, hi_off = signal_channel_range(hits, md['n_time'], md['tsamp'], md['foff'], padding=padding)
        chan = hits['channel_idx'].to_numpy(dtype='int64')
        gchan = hits['gulp_channel_idx'].to_numpy(dtype='int64') if 'gulp_channel_idx' in hits.columns else chan
        copts = compression_opts if compression == 'gzip' else None

        with atomic_write(filename, input_filename=ds._filename) as tmp, h5py.File(tmp, 'w') as h5:
            a = h5.attrs
            a['format'] = STAMPS_FORMAT
            a['version'] = STAMPS_VERSION
            a['n_stamps'] = len(hits)
            a['source_file'] = md['filename']
            a['source_name'] = str(md['source_name'])
            a['telescope_id'] = md['telescope_id']
            a['tstart'] = md['tstart']
            a['tsamp'] = md['tsamp']
            a['fch1'] = md['fch1']
            a['foff'] = md['foff']
            a['n_time'] = md['n_time']
            a['n_beam'] = n_beam
            a['n_chan'] = md['n_chan']
            a['padding'] = int(padding)
            a['normalized'] = bool(normalized)
            if md['sky_coord'] is not None:
                a['ra_deg'] = float(md['sky_coord'].ra.deg)
                a['dec_deg'] = float(md['sky_coord'].dec.deg)

            _write_hit_table(h5.create_group('hits'), hits)
            sgrp = h5.create_group('stamps')
            for ii in range(len(hits)):
                hit = hits.iloc[ii]
                raw_lo, raw_hi = int(chan[ii] + lo_off[ii]), int(chan[ii] + hi_off[ii]) + 1
                c_lo, c_hi = max(raw_lo, 0), min(raw_hi, md['n_chan'])
                if c_hi <= c_lo:                       # hit entirely off the band: keep 1 channel
                    c_lo = min(max(int(chan[ii]), 0), md['n_chan'] - 1)
                    c_hi = c_lo + 1
                b0, b1 = (0, n_beam) if all_beams else (_hit_beam(hit), _hit_beam(hit) + 1)
                x = to_numpy(ds.data[:, b0:b1, c_lo:c_hi]).astype('float32')
                norm = 'none'
                if normalized:
                    x, norm = _normalize_stamp(
                        x, hit, c_lo, c_hi, int(gchan[ii] + (c_lo - chan[ii])), b0, full_data_array=ds,
                    )

                dset = sgrp.create_dataset(
                    f'{ii:06d}', data=x, compression=compression, compression_opts=copts,
                    shuffle=compression is not None, chunks=True if compression else None)
                da = dset.attrs
                da['hit_row'] = ii
                da['chan_start'] = c_lo
                da['fch1'] = md['fch1'] + c_lo * md['foff']
                da['foff'] = md['foff']
                da['beam_start'] = b0
                da['n_clip_lower'] = c_lo - raw_lo
                da['n_clip_upper'] = raw_hi - c_hi
                da['normalization'] = norm
    finally:
        if owned:
            ds.close()
    logger.info(f"write_stamps: wrote {len(hits)} stamps to {filename}")
    return filename


def _stamp_data_array(x: np.ndarray, root_attrs: h5py.AttributeManager,
                      stamp_attrs: h5py.AttributeManager) -> DataArray:
    """ DataArray for one stamp, with time, beam and frequency axes restored """
    n_time, n_beam, n_chan = x.shape
    scales = {
        'time': TimeScale('time', float(root_attrs['tstart']), float(root_attrs['tsamp']), n_time,
                          time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', int(stamp_attrs['beam_start']), 1, n_beam, units=''),
        'frequency': DimensionScale('frequency', float(stamp_attrs['fch1']), float(stamp_attrs['foff']),
                                    n_chan, units='MHz'),
    }
    attrs = {'name': str(root_attrs['source_file']), 'source': str(root_attrs['source_name']),
             'telescope_id': int(root_attrs['telescope_id']),
             'chan_start': int(stamp_attrs['chan_start']),
             'normalization': str(stamp_attrs['normalization'])}
    if 'ra_deg' in root_attrs:
        from astropy.coordinates import SkyCoord
        attrs['sky_coord'] = SkyCoord(float(root_attrs['ra_deg']) * u.deg, float(root_attrs['dec_deg']) * u.deg)
    units = 'normalized' if str(stamp_attrs['normalization']) != 'none' else 'counts'
    return DataArray(x, ('time', 'beam_id', 'frequency'), scales, attrs, units=units)


def read_stamps(filename: str | os.PathLike, hit_rows: list[int] | None = None) -> list[tuple[DataArray, pd.Series]]:
    """ Read a hyperseti stamps file

    Args:
        filename (str or PathLike): stamps file written by write_stamps
        hit_rows (list of int): read only these stamps (default: all)

    Returns:
        list of (DataArray, pd.Series): the cutout (time, beam_id, frequency; numpy-backed,
        with frequency in MHz from the cutout's first channel) and its hit row

    Raises:
        ValueError: if the file is not a hyperseti stamps file.
    """
    out = []
    with h5py.File(filename, 'r') as h5:
        if h5.attrs.get('format', '') != STAMPS_FORMAT:
            raise ValueError(f"{filename} is not a hyperseti stamps file")
        hits = _read_hit_table(h5['hits'])
        rows = range(int(h5.attrs['n_stamps'])) if hit_rows is None else hit_rows
        for ii in rows:
            dset = h5['stamps'][f'{int(ii):06d}']
            d = _stamp_data_array(dset[()], h5.attrs, dset.attrs)
            out.append((d, hits.iloc[int(dset.attrs['hit_row'])]))
    return out
