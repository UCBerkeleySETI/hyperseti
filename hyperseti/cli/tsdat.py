""" tsdat - Create a turbo_seti .dat file from a hyperseti CSV hit table and its data file

This is the original command-line converter; ``hsconvert`` does the same and more. Both
write through hyperseti.io.hit_writers.write_dat, so the .dat columns are filled the
same way:

    Uncorrected_Frequency   f_start (MHz, first time step)
    Corrected_Frequency     frequency in --rest-frame: barycentric (the default;
                            hyperseti.observation.barycentric), if the file has the source position
                            and a known telescope_id, otherwise equal to
                            Uncorrected_Frequency with a warning; or topocentric
                            (equal to Uncorrected_Frequency)
    freq_start / freq_end   lowest / highest frequency the signal occupies: its drift
                            path plus extent_lower / extent_upper if the CSV has them
    Index                   channel index within the coarse channel
    Coarse_Channel_Number   coarse channel (needs nfpc in the header or a known
                            channelisation; otherwise 0)
    Full_number_of_hits     number of hits in the same coarse channel
"""
from __future__ import annotations

import sys
import os
from os.path import exists
from argparse import ArgumentParser
from typing import IO
import pandas as pd

from ..io.hit_writers import add_rest_frame_args, format_dat_row, write_dat, write_dat_header
from ..utils.log import get_logger

logger = get_logger('hyperseti.tsdat')

DFCOLS = ["drift_rate", "f_start", "snr", "channel_idx"]


def write_header_lines(fd: IO[str], h5_file: str, header: dict, max_drift_rate: float,
                       obs_length: float) -> None:
    r"""
    Write formatted header lines (as write_dat does).

    Args:
        fd (file): Text file handle open for writing.
        h5_file (str): Input file name (its basename is written as the File ID).
        header (dict): Observation header with keys ``source_name`` (str),
            ``tstart`` (float, MJD of the first sample), ``src_raj`` (right ascension,
            J2000, hhmmss.s), ``src_dej`` (declination, J2000, ddmmss.s), ``tsamp``
            (float, time between samples, s) and ``foff`` (float, signed fine channel
            width, MHz).
        max_drift_rate (float): Maximum drift rate (Hz/s) for the entire observation.
        obs_length (float): Total observation time (s).
    """
    write_dat_header(fd, os.path.basename(h5_file), header['source_name'], header['tstart'],
                     str(header['src_raj']), str(header['src_dej']), header['tsamp'], header['foff'],
                     max_drift_rate, obs_length)


def write_tophit_line(fd: IO[str], tophit_count: int, channel_idx: int, hit_freq: float,
                      drift_rate: float, snr: float, corr_freq: float | None = None,
                      freq_start: float | None = None, freq_end: float | None = None,
                      coarse_channel: int = 0, n_hits: int = 0) -> None:
    r"""
    Write one hit line in the 12-column turboSETI layout.

    SEFD and SEFD_freq are always written as 0.

    Args:
        fd (file): Text file handle open for writing.
        tophit_count (int): Hit number (from 1).
        channel_idx (int): Channel index within the coarse channel.
        hit_freq (float): Uncorrected (topocentric) frequency at the first time step (MHz).
        drift_rate (float): Drift rate (Hz/s).
        snr (float): Signal-to-noise ratio.
        corr_freq (float): Barycentric frequency (MHz); None means hit_freq.
        freq_start (float): Lowest frequency the signal occupies (MHz); None means hit_freq.
        freq_end (float): Highest frequency the signal occupies (MHz); None means hit_freq.
        coarse_channel (int): Coarse channel number.
        n_hits (int): Number of hits in the coarse channel.
    """
    corr_freq = hit_freq if corr_freq is None else corr_freq
    freq_start = hit_freq if freq_start is None else freq_start
    freq_end = hit_freq if freq_end is None else freq_end
    fd.write(format_dat_row(
        tophit_count, drift_rate, snr, hit_freq, corr_freq,
        channel_idx, freq_start, freq_end, coarse_channel, n_hits,
    ) + "\n")


def cmd_tool(args: list[str] | None = None) -> None:
    r"""Command line parser and entry point for tsdat.

    Writes ``<h5 stem>.dat`` in --outdir. Exits the process with status 1 if either input
    file is missing or the CSV lacks the columns in DFCOLS.

    Args:
        args (list of str): Command-line arguments; None means ``sys.argv[1:]``.
    """
    parser = ArgumentParser(description="Create a turbo_seti .dat file from the hyperseti output CSV and the HDF5 file.")
    parser.add_argument("csv_file", type=str, help="Input CSV file from hyperseti")
    parser.add_argument("h5_file", type=str, help="Input HDF5 (or filterbank) file")
    parser.add_argument("--max_drift_rate", "-M", type=float, default=None,
                        help="Maximum drift rate (Hz/s), for the header.  Default: largest |drift_rate| in the CSV.")
    parser.add_argument("--obs_len", "-l", type=float, default=None,
                        help="Observation length (s), for the header.  Default: from the data file.")
    parser.add_argument("--outdir", "-o", type=str, default="./", help="Output DAT directory.  Default: ./")
    add_rest_frame_args(parser)

    args = parser.parse_args(args)

    path_csv_file = os.path.abspath(args.csv_file)
    if not exists(path_csv_file):
        logger.error(f"CSV file {args.csv_file} does not exist")
        parser.print_help(sys.stderr)
        sys.exit(1)

    path_h5_file = os.path.abspath(args.h5_file)
    if not exists(path_h5_file):
        logger.error(f"HDF5 file {args.h5_file} does not exist")
        parser.print_help(sys.stderr)
        sys.exit(1)

    path_dat_dir = os.path.abspath(args.outdir)
    os.makedirs(path_dat_dir, exist_ok=True)
    h5_filename = os.path.basename(path_h5_file)
    dat_filename = os.path.splitext(h5_filename)[0] + ".dat"
    path_dat_file = os.path.join(path_dat_dir, dat_filename)

    df = pd.read_csv(path_csv_file, encoding="utf-8")
    missing = [c for c in DFCOLS if c not in df.columns]
    if missing:
        logger.error(f"CSV file {args.csv_file} is missing columns {missing}")
        sys.exit(1)
    write_dat(df, path_dat_file, path_h5_file, max_drift_rate=args.max_drift_rate,
              obs_length=args.obs_len, rest_frame=args.rest_frame)
    if len(df) < 1:
        logger.warning("Empty .dat file written")


if __name__ == '__main__':
    cmd_tool()
