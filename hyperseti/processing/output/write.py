"""Writing the hits of a search to a file."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

from ...config import none_if_auto
from ...io.hit_db import HitDatabase
from ...io.hit_writers import write_dat, write_hits_capnp
from ...observation.barycentric import check_rest_frame
from ...utils.log import get_stage_logger

log_out = get_stage_logger('find_et', 'output')

if TYPE_CHECKING:
    import pandas as pd

    from ...core.data_array import DataArray


def _beside_output(filename_out: str | os.PathLike, suffix: str) -> str:
    """Path of a companion to an output file: its name with the extension replaced by ``suffix``."""
    base = os.fspath(filename_out).rstrip(os.sep)       # a Parquet hit database is a directory
    return os.path.splitext(base)[0] + suffix


def stamps_filename(filename_out: str | os.PathLike) -> str:
    """``<stem>.stamps.h5`` next to an output file (``hits.hitdb`` -> ``hits.stamps.h5``)."""
    return _beside_output(filename_out, '.stamps.h5')


HIT_DATABASE_TYPES = ('hitdb', 'h5', 'hdf5', 'db')


def _output_type(filename_out: str | os.PathLike, filetype_out: str | None = None) -> str:
    """Output type for ``write_hit_output``: 'csv', 'dat', 'hits', 'stamps' or 'hitdb'.

    Raises:
        ValueError: If ``filetype_out`` is unknown.
    """
    if filetype_out is None:
        lower = os.fspath(filename_out).lower()
        ext = os.path.splitext(lower)[1].lstrip('.')
        if lower.endswith('.stamps.h5') or ext == 'stamps':
            return 'stamps'
        return ext if ext in ('csv', 'dat', 'hits') else 'hitdb'
    ftype = filetype_out.lower()
    if ftype not in ('csv', 'dat', 'hits', 'stamps', *HIT_DATABASE_TYPES):
        raise ValueError(f"Unknown filetype_out '{filetype_out}'")
    return ftype


def _observation_name(ds: DataArray, obs_id: str | None, input_filename: str | None) -> str:
    """Name of an observation in a hit database: ``obs_id``, else the input file's basename."""
    name = input_filename if input_filename is not None else (ds._filename or ds.attrs.get('name', 'obs'))
    return obs_id or os.path.basename(str(name))


def _check_new_observation(filename_out: str | os.PathLike, obs_id: str) -> None:
    """Raise FileExistsError if the hit database exists and already holds ``obs_id``."""
    if not os.path.exists(filename_out):
        return
    with HitDatabase(filename_out, mode='r') as db:
        if obs_id in db.list_obs():
            raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")


def write_hit_output(dframe: pd.DataFrame, filename_out: str | os.PathLike, ds: DataArray, config: dict,
                     filetype_out: str | None = None, obs_id: str | None = None,
                     input_filename: str | None = None, overwrite_obs: bool = True) -> str:
    """Write a hit table as csv, dat, hits (capnp) or a hit database.

    Hit databases are opened in append mode: the hits are stored under obs_id (default:
    the input file's basename) and other observations in the file are kept. An existing
    entry for the same obs_id is replaced (with a warning) when overwrite_obs is True,
    and raises FileExistsError otherwise.

    Args:
        dframe (pd.DataFrame): Hit table.
        filename_out (str or PathLike): Output file.
        ds (DataArray): The searched observation (for header metadata and stamps).
        config (dict): Pipeline config; ``output.rest_frame``, ``output.stamps`` and
            ``observation.telescope`` set dat and stamp options, and ``dedoppler.max_dd``
            is written to dat headers.
        filetype_out (str): 'csv', 'dat', 'hits', 'stamps', or 'h5' / 'db' / 'hitdb' /
            'hdf5' for a hit database. ``None`` means inferred from the extension of
            ``filename_out`` (anything unrecognised is a hit database).
        obs_id (str): Observation name in a hit database. ``None`` means the basename
            of ``input_filename`` (or of the data's file name).
        input_filename (str): Input file name stored in a hit database.
        overwrite_obs (bool): Replace an existing ``obs_id`` in a hit database.

    Returns:
        str: the output type written.

    Raises:
        FileExistsError: If ``obs_id`` is already in the hit database and
            ``overwrite_obs`` is False.
        ValueError: If ``filetype_out`` is unknown.
    """
    out_conf = config.get('output', {}) or {}
    ftype = _output_type(filename_out, filetype_out)
    nfpc = none_if_auto((config.get('observation') or {}).get('nfpc'))
    if ftype == 'csv':
        dframe.to_csv(filename_out, index=False)
    elif ftype in HIT_DATABASE_TYPES:
        name = input_filename if input_filename is not None else (ds._filename or ds.attrs.get('name', 'obs'))
        obs_id = _observation_name(ds, obs_id, input_filename)
        with HitDatabase(filename_out, mode='a') as db:
            if obs_id in db.list_obs():
                if not overwrite_obs:
                    raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")
                log_out.warning(f"Replacing observation '{obs_id}' in {filename_out}")
            db.add_obs(obs_id, dframe, input_filename=str(name), config=config, overwrite=overwrite_obs)
    elif ftype == 'dat':
        write_dat(dframe, filename_out, ds, max_drift_rate=config.get('dedoppler', {}).get('max_dd'),
                  rest_frame=check_rest_frame(out_conf.get('rest_frame', 'barycentric')),
                  telescope=none_if_auto((config.get('observation') or {}).get('telescope')), nfpc=nfpc)
    elif ftype == 'stamps':
        from ...io.stamps import write_stamps
        stamp_conf = out_conf.get('stamps', {}) or {}
        write_stamps(dframe, ds, filename_out, padding=stamp_conf.get('padding', 40),
                     normalized=stamp_conf.get('normalized', False))
    elif ftype == 'hits':
        write_hits_capnp(dframe, filename_out, ds, nfpc=nfpc)
    return ftype
