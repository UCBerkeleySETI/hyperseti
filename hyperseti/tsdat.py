""" tsdat - Create a turbo_seti .dat file from a hyperseti CSV hit table and its data file

This is the original command-line converter; ``hsconvert`` does the same and more. Both
write through hyperseti.io.hit_writers.write_dat, so the .dat columns are filled the
same way:

    Uncorrected_Frequency   f_start (MHz, first time step)
    Corrected_Frequency     barycentric frequency (hyperseti.barycentric), if the file
                            has the source position and a known telescope_id; otherwise
                            equal to Uncorrected_Frequency, with a warning
    freq_start / freq_end   lowest / highest frequency the signal occupies: its drift
                            path plus extent_lower / extent_upper if the CSV has them
    Index                   channel index within the coarse channel
    Coarse_Channel_Number   coarse channel (needs nfpc in the header or a known
                            channelisation; otherwise 0)
    Full_number_of_hits     number of hits in the same coarse channel
"""

import sys
import os
from os.path import exists
from argparse import ArgumentParser
import pandas as pd

from .io.hit_writers import write_dat, write_dat_header

DFCOLS = ["drift_rate", "f_start", "snr", "channel_idx"]


def write_header_lines(fd, h5_file, header, max_drift_rate, obs_length):
    r"""
    Write formatted header lines (as write_dat does).

    Parameters
    ----------
    fd : File Descriptor Object
        File writer handle.
    h5_file : str
        Input file name (its basename is written as the File ID).
    header : dict
        source_name : str
            Name of the source being observed.
        tstart (MJD) : float
            Time stamp (MJD) of first sample.
        src_raj : str
            Right ascension (J2000) of source (hhmmss.s).
        src_dej : str
            Declination (J2000) of source (ddmmss.s).
        tsamp : float (> 0.0)
            Time interval between samples (s).
        foff : float (signed)
            Fine channel bandwidth (MHz).
    max_drift_rate : float
        Maximum drift rate (Hz/s) for the entire observation.
    obs_length : float
        Total observation time (seconds).
    """
    write_dat_header(fd, os.path.basename(h5_file), header['source_name'], header['tstart'],
                     str(header['src_raj']), str(header['src_dej']), header['tsamp'], header['foff'],
                     max_drift_rate, obs_length)


def write_tophit_line(fd, tophit_count, channel_idx, hit_freq, drift_rate, snr,
                      corr_freq=None, freq_start=None, freq_end=None,
                      coarse_channel=0, n_hits=0):
    r"""
    Write one hit line in the 12-column turboSETI layout.

    Parameters
    ----------
    fd : File Descriptor Object
        File writer handle.
    tophit_count : int
        Hit number (from 1).
    channel_idx : int
        Channel index within the coarse channel.
    hit_freq : float
        Uncorrected (topocentric) frequency at the first time step (MHz).
    drift_rate : float
    snr : float
    corr_freq : float
        Barycentric frequency (MHz); defaults to hit_freq.
    freq_start, freq_end : float
        Lowest / highest frequency the signal occupies (MHz); default to hit_freq.
    coarse_channel, n_hits : int
        Coarse channel number and number of hits in it.
    """
    corr_freq = hit_freq if corr_freq is None else corr_freq
    freq_start = hit_freq if freq_start is None else freq_start
    freq_end = hit_freq if freq_end is None else freq_end
    fd.write(f"{tophit_count:06d}\t{drift_rate:10.6f}\t{snr:10.6f}\t{hit_freq:14.6f}\t{corr_freq:14.6f}"
             f"\t{int(channel_idx)}\t{freq_start:14.6f}\t{freq_end:14.6f}"
             f"\t0.0\t0.000000\t{int(coarse_channel)}\t{int(n_hits)}\n")


def cmd_tool(args=None):
    r"""Command line parser"""
    parser = ArgumentParser(description="Create a turbo_seti .dat file from the hyperseti output CSV and the HDF5 file.")
    parser.add_argument("csv_file", type=str, default=None, help="Input CSV file from hyperseti")
    parser.add_argument("h5_file", type=str, default=None, help="Input HDF5 (or filterbank) file")
    parser.add_argument("--max_drift_rate", "-M", type=float, default=None,
                        help="Maximum drift rate (Hz/s), for the header.  Default: largest |drift_rate| in the CSV.")
    parser.add_argument("--obs_len", "-l", type=float, default=None,
                        help="Observation length (s), for the header.  Default: from the data file.")
    parser.add_argument("--outdir", "-o", type=str, default="./", help="Output DAT directory.  Default: ./")
    parser.add_argument("--no-barycentric", action="store_true",
                        help="Write Corrected_Frequency equal to Uncorrected_Frequency.")

    if args is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(args)

    path_csv_file = os.path.abspath(args.csv_file)
    if not exists(path_csv_file):
        print(f"*** CSV file {args.csv_file} does not exist !")
        parser.print_help()
        sys.exit(1)

    path_h5_file = os.path.abspath(args.h5_file)
    if not exists(path_h5_file):
        print(f"*** HDF5 file {args.h5_file} does not exist !")
        parser.print_help()
        sys.exit(1)

    path_dat_dir = os.path.abspath(args.outdir)
    h5_filename = os.path.basename(path_h5_file)
    dat_filename = os.path.splitext(h5_filename)[0] + ".dat"
    path_dat_file = os.path.join(path_dat_dir, dat_filename)

    df = pd.read_csv(path_csv_file, encoding="utf-8", engine="python")
    missing = [c for c in DFCOLS if c not in df.columns]
    if missing:
        print(f"*** CSV file {args.csv_file} is missing columns {missing} !")
        sys.exit(1)
    write_dat(df, path_dat_file, path_h5_file, max_drift_rate=args.max_drift_rate,
              obs_length=args.obs_len, barycentric=not args.no_barycentric)
    if len(df) < 1:
        print("*** Empty .dat file written !")
