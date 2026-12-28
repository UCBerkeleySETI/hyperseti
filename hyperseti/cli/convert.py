""" hsconvert: convert hyperseti hit tables to turboSETI .dat, seticore .hits, or stamps files

Usage:
    hsconvert hits.csv  --input obs.h5 --to dat
    hsconvert hits.hitdb --input obs.h5 --to hits --obs-id obs.h5 -o out.hits
    hsconvert hits.csv  --input obs.h5 --to stamps --padding 64 --normalized
"""
import os
from argparse import ArgumentParser

import pandas as pd

from ..io.hit_db import HitDatabase
from ..io.hit_writers import add_rest_frame_args, write_dat, write_hits_capnp
from ..io.stamps import write_stamps
from ..utils.log import get_logger

logger = get_logger('hyperseti.convert')


def load_hit_table(filename: str | os.PathLike, obs_id: str | None = None) -> pd.DataFrame:
    """ Load a hit table from a CSV file or a HitDatabase (.hitdb / .h5)

    Args:
        filename (str or PathLike): Hit table file. Names ending in ``.csv`` (case-insensitive)
            are read as CSV; anything else is opened as a HitDatabase.
        obs_id (str): Observation to read from a hit database. None is allowed only if
            the database holds exactly one observation. Ignored for CSV files.

    Returns:
        pd.DataFrame: Hit table.

    Raises:
        ValueError: If ``obs_id`` is None and the database does not hold exactly one
            observation.
    """
    path = os.fspath(filename)
    if path.lower().endswith('.csv'):
        return pd.read_csv(path)
    with HitDatabase(path, mode='r') as db:
        obs_list = db.list_obs()
        if obs_id is None:
            if len(obs_list) != 1:
                raise ValueError(f"{path} holds {len(obs_list)} observations; pick one with --obs-id: {obs_list}")
            obs_id = obs_list[0]
        return db.get_obs(obs_id)


def convert(hits_file: str, input_file: str, to: str, output: str | None = None,
            obs_id: str | None = None, max_drift_rate: float | None = None,
            extra_columns: bool = False, stamp_margin: int = 40, no_data: bool = False,
            padding: int = 40, normalized: bool = False, barycentric: bool = True,
            rest_frame: str | None = None) -> str:
    """ Convert a hit table file; returns the output filename

    Args:
        hits_file (str): hyperseti hit table (.csv, or a .hitdb / .h5 hit database).
        input_file (str): Input data file (.h5 / .fil) the hits were found in.
        to (str): Output format: ``'dat'`` (turboSETI), ``'hits'`` (seticore Cap'n Proto)
            or ``'stamps'`` (hyperseti stamps HDF5).
        output (str): Output filename. None means ``<input stem>.<to>`` (``.stamps.h5``
            for stamps) in the current directory.
        obs_id (str): Observation to read from a hit database (see load_hit_table).
        max_drift_rate (float): .dat header max drift rate (Hz/s). None means the largest
            ``|drift_rate|`` in the table.
        extra_columns (bool): .dat only: add the seticore2 BlkSK and SK columns.
        stamp_margin (int): .hits only: channels either side of the drift path in each stamp.
        no_data (bool): .hits only: omit the filterbank stamps.
        padding (int): stamps only: channels either side of the signal.
        normalized (bool): stamps only: store S/N-normalised cutouts instead of raw data.
        barycentric (bool): .dat only, legacy switch used when ``rest_frame`` is None:
            False means ``rest_frame='topocentric'``.
        rest_frame (str): .dat only: 'barycentric' (default), 'lsrk' or 'topocentric' frame
            for Corrected_Frequency.

    Returns:
        str: Output filename.

    Raises:
        ValueError: If ``to`` is not a known format, or from load_hit_table.
    """
    if to not in ('dat', 'hits', 'stamps'):
        raise ValueError(f"Unknown output type '{to}': use 'dat', 'hits' or 'stamps'")
    hits = load_hit_table(hits_file, obs_id)
    if output is None:
        ext = 'stamps.h5' if to == 'stamps' else to
        output = os.path.splitext(os.path.basename(os.fspath(input_file)))[0] + '.' + ext
    if to == 'dat':
        write_dat(hits, output, input_file, max_drift_rate=max_drift_rate, extra_columns=extra_columns,
                  barycentric=barycentric, rest_frame=rest_frame)
    elif to == 'stamps':
        write_stamps(hits, input_file, output, padding=padding, normalized=normalized)
    else:
        write_hits_capnp(hits, output, input_file, stamp_margin=stamp_margin, include_data=not no_data)
    return output


def cmd_tool(args: list[str] | None = None) -> None:
    """ Command-line entry point (hsconvert)

    Args:
        args (list of str): Command-line arguments; None means ``sys.argv[1:]``.
    """
    p = ArgumentParser(description="Convert a hyperseti hit table (CSV or hit database) to a "
                                   "turboSETI .dat, seticore-compatible .hits, or hyperseti .stamps.h5 file")
    p.add_argument('hits_file', help="hyperseti hit table (.csv, or .hitdb/.h5 hit database)")
    p.add_argument('--input', '-i', required=True, help="Input data file the hits were found in (.h5/.fil)")
    p.add_argument('--to', '-t', required=True, choices=('dat', 'hits', 'stamps'), help="Output format")
    p.add_argument('--output', '-o', default=None, help="Output filename (default: <input>.<to>)")
    p.add_argument('--obs-id', default=None, help="Observation ID, for hit databases with several")
    p.add_argument('--max-drift-rate', type=float, default=None, help=".dat header max drift rate (Hz/s)")
    p.add_argument('--extra-columns', action='store_true', help=".dat: add seticore2 BlkSK and SK columns")
    p.add_argument('--stamp-margin', type=int, default=40, help=".hits: channels either side of drift path")
    p.add_argument('--no-data', action='store_true', help=".hits: omit filterbank stamps")
    p.add_argument('--padding', type=int, default=40, help="stamps: channels either side of the signal")
    p.add_argument('--normalized', action='store_true', help="stamps: store S/N-normalised cutouts")
    add_rest_frame_args(p)
    a = p.parse_args(args)
    out = convert(a.hits_file, a.input, a.to, a.output, a.obs_id, a.max_drift_rate,
                  a.extra_columns, a.stamp_margin, a.no_data, a.padding, a.normalized,
                  rest_frame=a.rest_frame)
    prev_level = logger.level
    try:
        logger.level = min(logger.level, get_logger('find_et').level)
        logger.info(f"Wrote {out}")
    finally:
        logger.level = prev_level


if __name__ == '__main__':
    cmd_tool()
