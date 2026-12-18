"""Command-line utility for hyperseti find_et."""

import sys
from argparse import ArgumentParser, RawDescriptionHelpFormatter
import logbook
from .log import update_levels
from .gpu import require_cupy
from .io import CONFIG_PRESETS, resolve_config
from hyperseti.version import HYPERSETI_VERSION


HELP_EPILOGUE = \
"""
Examples
--------
Run with the built-in 'standard' preset (no YAML file required):
  findET single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5

Use a preset and override max drift / SNR / output format:
  findET obs.h5 --preset wideband --max-dd 5.0 --threshold 15 -o hits.hitdb

Use a custom YAML config and debug logging (specify -d at the end):
  findET obs.h5 -c config.yaml -g 0 -d hyperseti.hits hyperseti.normalize
"""

brief_desc = f"Hyperseti findET command-line utility, version {HYPERSETI_VERSION}."


def cmd_tool(args=None):
    """Command line parser."""
    parser = ArgumentParser(
        description=brief_desc,
        formatter_class=RawDescriptionHelpFormatter,
        epilog=HELP_EPILOGUE,
    )
    parser.add_argument("input_path", type=str, help="Path of input file (.h5 or .fil).", nargs="?", default=None)
    parser.add_argument(
        "--config", "-c", type=str, default=None,
        help="YAML configuration file to load (or preset name). Defaults to --preset.",
    )
    parser.add_argument(
        "--preset", type=str, default="standard", choices=sorted(CONFIG_PRESETS),
        help="Built-in pipeline preset used when --config is omitted. Default: standard.",
    )
    parser.add_argument(
        "--max-dd", type=float, default=None,
        help="Override maximum Doppler drift rate (Hz/s).",
    )
    parser.add_argument(
        "--threshold", "--snr", dest="threshold", type=float, default=None,
        help="Override S/N detection threshold.",
    )
    parser.add_argument(
        "--plan", type=str, default=None, choices=["stepped", "optimal"],
        help="Override dedoppler drift trial plan.",
    )
    parser.add_argument(
        "--n-boxcar", type=int, default=None,
        help="Override number of boxcar width trials (2^0 .. 2^(n-1)).",
    )
    parser.add_argument(
        "--screening", type=str, default=None,
        help="Apply a screening rule set (e.g. gbt_seticore2 or path to YAML).",
    )
    parser.add_argument(
        "--gulp_exponent", "-z", type=int, default=None,
        help="Power of 2 for gulp size (e.g. 18 -> 2^18=262144). Default: auto.",
    )
    parser.add_argument(
        "--output", "-o", "--output_csv_path", dest="output_path", type=str, default="./hits.csv",
        help="Output path (.csv, .dat, .hits, or .hitdb). Default: ./hits.csv.",
    )
    parser.add_argument(
        "--gpu_id", "-g", type=int, default=0,
        help="ID of GPU device. Default: 0.",
    )
    parser.add_argument(
        "--group_level", "-l", type=str, default="info", choices=["debug", "info", "warning"],
        help="Level for all functions that are not being debugged. Default: info.",
    )
    parser.add_argument(
        "--debug_list", "-d", nargs="+", default=[],
        help="List of logger names to use level=logbook.DEBUG. Default: nil.",
    )
    parser.add_argument(
        "--logfile", "-L", type=str, default=None,
        help="Optional logfile path to write to (default: none).",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress progress output and final hit table printout.",
    )
    parser.add_argument(
        "--version", "-v", default=False, action="store_true",
        help="Display version ID and exit to O/S.",
    )

    if args is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(args)

    if args.version:
        print(brief_desc)
        sys.exit(0)

    if args.input_path is None:
        print("*** An input file path must be supplied !")
        sys.exit(1)

    level_map = {
        "debug": logbook.DEBUG,
        "info": logbook.INFO,
        "warning": logbook.WARNING,
    }
    int_level = logbook.WARNING if args.quiet else level_map[args.group_level]
    update_levels(int_level, args.debug_list)

    require_cupy("findET")
    from .pipeline import find_et

    pipeline_config = resolve_config(
        args.config,
        preset=args.preset,
        max_dd=args.max_dd,
        threshold=args.threshold,
        plan=args.plan,
        n_boxcar=args.n_boxcar,
        screening=args.screening,
    )
    gulp_size = 2**args.gulp_exponent if args.gulp_exponent is not None else "auto"

    with find_et(
        args.input_path,
        pipeline_config,
        filename_out=args.output_path,
        log_output=args.logfile if args.logfile else False,
        gulp_size=gulp_size,
        gpu_id=args.gpu_id,
        verbose=not args.quiet,
    ) as hit_browser:
        if not args.quiet:
            print("findET: Output dataframe:\n", hit_browser.hit_table)


if __name__ == "__main__":
    cmd_tool()
