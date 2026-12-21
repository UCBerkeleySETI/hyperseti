""" Command-line utility for hyperseti searches: single files, surveys and cadences """
from __future__ import annotations

import os
import sys
from argparse import ArgumentParser, BooleanOptionalAction, Namespace, RawDescriptionHelpFormatter
from typing import TYPE_CHECKING

import logbook

from .config import CONFIG_PRESETS, parse_set_values, resolve_config
from .gpu import require_cupy
from .log import get_logger, update_levels
from .version import HYPERSETI_VERSION

logger = get_logger('find_et')

if TYPE_CHECKING:
    import pandas as pd


HELP_EPILOGUE = \
"""
Examples
--------
Search one file with the built-in 'standard' preset, writing obs.hitdb (hit database):
  findET obs.h5

Use a preset, override max drift and S/N threshold, and write a turboSETI .dat file:
  findET obs.h5 --preset wideband --max-dd 5.0 --threshold 15 -o obs.dat

Survey: search many files on two GPUs with a YAML config, appending every file's hits
to one hit database:
  findET data/*.h5 -c config.yaml -g 0,1 -o survey.hitdb

Cadence: search an ABACAD cadence (default preset: cadence) and find events seen only in
the ON scans:
  findET A1.h5 B.h5 A2.h5 C.h5 A3.h5 D.h5 --cadence ABACAD --events-out events.csv

Options left out of a YAML file take the defaults (hyperseti.config.DEFAULT_CONFIG, which is
the 'standard' preset); command-line overrides such as --max-dd win over both.

--debug_list takes several logger names, so put it last on the command line,
e.g. findET obs.h5 -d hyperseti.hits hyperseti.normalize
"""

brief_desc = f"Hyperseti findET command-line utility, version {HYPERSETI_VERSION}."

OUTPUT_TYPES = ('csv', 'dat', 'hits', 'stamps', 'hitdb')


def _overlap(value: str) -> str | int:
    """Parse --n-overlap: the string 'auto' or an integer number of channels."""
    return value if value == 'auto' else int(value)


def build_parser() -> ArgumentParser:
    """Argument parser for findET.

    Returns:
        ArgumentParser: Parser for the findET command line (see HELP_EPILOGUE for examples).
    """
    p = ArgumentParser(description=brief_desc, formatter_class=RawDescriptionHelpFormatter,
                       epilog=HELP_EPILOGUE)
    p.add_argument("input_path", type=str, nargs="*", help="Input file(s) (.h5 or .fil).")
    p.add_argument("--config", "-c", type=str, default=None,
                   help="YAML configuration file, or a preset name. Missing options take the defaults.")
    p.add_argument("--preset", type=str, default=None, choices=sorted(CONFIG_PRESETS),
                   help="Built-in preset used when --config is omitted. "
                        "Default: standard (cadence with --cadence).")

    g = p.add_argument_group("search overrides (applied on top of the config)")
    g.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE",
                   help="Set any config option by dotted key, e.g. --set dedoppler.plan=optimal "
                        "(repeatable; VALUE is parsed as YAML). Applied after the flags below.")
    g.add_argument("--max-dd", type=float, default=None, help="Maximum drift rate (Hz/s).")
    g.add_argument("--min-dd", type=float, default=None, help="Minimum drift rate (Hz/s); default -max-dd.")
    g.add_argument("--threshold", "--snr", dest="threshold", type=float, default=None,
                   help="S/N detection threshold.")
    g.add_argument("--kernel", choices=["dedoppler", "ddsk"], default=None, help="Dedoppler kernel.")
    g.add_argument("--plan", choices=["stepped", "optimal"], default=None, help="Drift-trial plan.")
    g.add_argument("--n-boxcar", type=int, default=None, help="Boxcar trials 2^0 .. 2^(n-1) channels.")
    g.add_argument("--smearing-corr", dest="smearing_corr", action=BooleanOptionalAction, default=None,
                   help="Apply (or with --no-smearing-corr, skip) the doppler smearing correction.")
    g.add_argument("--screening", type=str, default=None,
                   help="Screening rule set: a bundled name (e.g. gbt_seticore2) or a YAML path.")
    g.add_argument("--screening-drop", action="store_true",
                   help="Drop screened hits instead of flagging them.")
    g.add_argument("--rest-frame", "--restframe", dest="rest_frame", default=None,
                   choices=["barycentric", "lsrk", "topocentric"],
                   help="Frame of the f_corrected column and of .dat Corrected_Frequency "
                        "(output.rest_frame; default barycentric).")

    g = p.add_argument_group("gulps and hardware")
    g.add_argument("--gulp_exponent", "-z", type=int, default=None,
                   help="Gulp size is 2^N fine channels. Default: auto (a quarter of a coarse "
                        "channel, at most 2^18).")
    g.add_argument("--n-overlap", type=_overlap, default='auto',
                   help="Channels of overlap between gulps, or 'auto' (default: enough for max-dd).")
    g.add_argument("--gpu_id", "-g", type=str, default="0",
                   help="GPU ID, or a comma-separated list (e.g. 0,1) to run one worker per GPU.")
    g.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                   help="Don't read the next gulp from disk while the GPU searches the current one.")

    g = p.add_argument_group("output")
    g.add_argument("--output", "-o", "--output_csv_path", dest="output_path", type=str, default=None,
                   help="Output file. Type from --output-type or the extension (.csv, .dat, .hits, "
                        ".stamps.h5, else a hit database). Default: <input>.hitdb for one file, hits.hitdb for several.")
    g.add_argument("--output-type", "-t", choices=OUTPUT_TYPES, default=None, help="Output type.")
    g.add_argument("--out-dir", type=str, default=None,
                   help="With several inputs: also write one file per input here (see --per-file-type).")
    g.add_argument("--per-file-type", choices=('csv', 'dat', 'hits'), default='csv',
                   help="Type of the per-input files written to --out-dir. Default: csv.")
    g.add_argument("--no-overwrite-obs", dest="overwrite_obs", action="store_false", default=None,
                   help="Fail instead of replacing an observation already in the hit database "
                        "(sets output.hit_database.overwrite_obs: false).")

    g = p.add_argument_group("cadence search")
    g.add_argument("--cadence", type=str, default=None,
                   help="Cadence pattern for the inputs in time order, e.g. ABACAD (ON = first letter).")
    g.add_argument("--cadence-method", choices=("seticore", "hdbscan"), default="seticore",
                   help="Event search method. Default: seticore.")
    g.add_argument("--off-threshold", type=float, default=None,
                   help="S/N threshold for OFF scans (lower makes the OFF veto stricter).")
    g.add_argument("--events-out", type=str, default=None,
                   help="CSV file for the events table. Default: events.csv.")

    g = p.add_argument_group("logging")
    g.add_argument("--group_level", "-l", type=str, default="info", choices=["debug", "info", "warning"],
                   help="Level for all loggers not in --debug_list. Default: info.")
    g.add_argument("--debug_list", "-d", nargs="+", default=[],
                   help="Logger names to set to DEBUG level.")
    g.add_argument("--logfile", "-L", type=str, default=None,
                   help="Also write the log to this file (single-file searches).")
    g.add_argument("--log-config", action="store_true",
                   help="Write the full resolved config (including defaults) to <output>.yaml "
                        "(single-file searches).")
    g.add_argument("--quiet", "-q", action="store_true", help="Only print warnings and the summary.")
    p.add_argument("--version", "-v", default=False, action="store_true",
                   help="Display version ID and exit to O/S.")
    return p


def build_config(args: Namespace) -> dict:
    """Pipeline config from --config (or --preset) plus command-line overrides.

    With neither --config nor --preset, the preset is ``'cadence'`` if --cadence is given
    and ``'standard'`` otherwise. Search overrides (--max-dd, --min-dd, --kernel, --plan,
    --smearing-corr, --threshold, --n-boxcar, --rest-frame, --screening, --screening-drop) replace the
    config's values when given, and --set KEY=VALUE options are applied after them.

    Args:
        args (Namespace): Parsed arguments from build_parser().

    Returns:
        dict: Complete pipeline config (missing keys filled from DEFAULT_CONFIG).
    """
    preset = args.preset or ('cadence' if getattr(args, 'cadence', None) else 'standard')
    overrides = {}
    for attr, key in (
        ('max_dd', 'max_dd'),
        ('min_dd', 'min_dd'),
        ('kernel', 'kernel'),
        ('plan', 'plan'),
        ('smearing_corr', 'apply_smearing_corr'),
        ('threshold', 'threshold'),
        ('n_boxcar', 'n_boxcar'),
        ('rest_frame', 'rest_frame'),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[key] = val
    set_values = parse_set_values(getattr(args, 'set_values', None))
    config = resolve_config(args.config, preset=preset, set_values=set_values, **overrides)
    if args.screening is not None:
        config['screening'] = {
            **config.get('screening', {}),
            'enabled': True,
            'rules': args.screening,
            'drop': bool(args.screening_drop),
        }
    elif getattr(args, 'screening_drop', False) and isinstance(config.get('screening'), dict):
        config['screening']['drop'] = True
    return config


def _default_output(inputs: list[str], output_type: str | None = None) -> str:
    """Default output name: <input stem>.<type> for one input, hits.<type> for several."""
    ext = 'stamps.h5' if output_type == 'stamps' else (output_type or 'hitdb')
    if len(inputs) == 1:
        stem = os.path.splitext(os.path.basename(inputs[0]))[0]
        return f"{stem}.{ext}"
    return f"hits.{ext}"


def _require_hitdb_output(parser: ArgumentParser, out: str, output_type: str | None, msg: str) -> None:
    """Ensure multi-file / cadence output selects a hit database (not csv/dat/hits/stamps)."""
    if output_type is not None:
        if output_type != 'hitdb':
            parser.error(msg)
        return
    lower = out.lower()
    if lower.endswith('.stamps.h5') or os.path.splitext(lower)[1] in ('.csv', '.dat', '.hits', '.stamps'):
        parser.error(msg)


def cmd_tool(args: list[str] | None = None) -> None:
    """Console entry point (returns None, so the exit status is 0 on success).

    Args:
        args (list of str): Command-line arguments; None means ``sys.argv[1:]``.
    """
    run(args)


def format_hit_summary(hits: pd.DataFrame, max_rows: int = 10, out: str | None = None) -> str:
    """Format a compact, fixed-width terminal summary of the top hits.

    Args:
        hits (pd.DataFrame): Hit table (assumed sorted by descending S/N).
        max_rows (int): Maximum number of hits to display (default 10).
        out (str or None): Optional output path shown in the header line.

    Returns:
        str: Multi-line formatted summary table fitting cleanly in ~80 columns.
    """
    n_total = len(hits)
    dest = f" -> {out}" if out else ""
    if n_total == 0:
        return f"No hits found{dest}"

    n_show = min(n_total, max_rows)
    shown = hits.head(n_show)

    def _fmt_float(val, spec: str) -> str:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return "-"
        return "-" if (f != f) else format(f, spec)

    def _fmt_int(val) -> str:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return "-"
        return "-" if (f != f) else str(int(f))

    # Compact summary statistics block
    cc_note = ""
    if 'coarse_channel' in hits.columns:
        valid_cc = hits['coarse_channel'][hits['coarse_channel'] >= 0]
        if len(valid_cc) > 0:
            n_cc = int(valid_cc.nunique())
            cc_note = f"  ({n_cc:,} coarse {'channel' if n_cc == 1 else 'channels'})"
    summary_lines = [
        f"Hits summary{dest}",
        f"  Total hits : {n_total:,}{cc_note}",
    ]
    if 'snr' in hits.columns:
        snr_vals = hits['snr'].dropna()
        if len(snr_vals) > 0:
            summary_lines.append(
                f"  S/N        : max {float(snr_vals.max()):.1f}, median {float(snr_vals.median()):.1f}"
            )
    if 'f_start' in hits.columns:
        f_vals = hits['f_start'].dropna()
        if len(f_vals) > 0:
            summary_lines.append(
                f"  Frequency  : {float(f_vals.min()):.6f} - {float(f_vals.max()):.6f} MHz"
            )
    if 'drift_rate' in hits.columns:
        d_vals = hits['drift_rate'].dropna()
        if len(d_vals) > 0:
            summary_lines.append(
                f"  Drift rate : {float(d_vals.min()):+.4f} to {float(d_vals.max()):+.4f} Hz/s"
            )
    if 'screen_pass' in hits.columns:
        n_pass = int(hits['screen_pass'].astype(bool).sum())
        pct = 100.0 * n_pass / n_total
        summary_lines.append(f"  Screening  : {n_pass:,} / {n_total:,} passed ({pct:.1f}%)")

    # Build (header, values) columns dynamically from what is present
    cols: list[tuple[str, list[str]]] = [
        ("#", [str(i + 1) for i in range(n_show)]),
    ]
    if 'f_start' in shown.columns:
        cols.append(("f_start (MHz)", [_fmt_float(v, ".6f") for v in shown['f_start']]))
    if 'drift_rate' in shown.columns:
        cols.append(("drift (Hz/s)", [_fmt_float(v, "+.4f") for v in shown['drift_rate']]))
    if 'snr' in shown.columns:
        cols.append(("S/N", [_fmt_float(v, ".1f") for v in shown['snr']]))
    if 'signal_extent' in shown.columns:
        cols.append(("width (Hz)", [_fmt_float(v, ".1f") for v in shown['signal_extent']]))
    sk_col = 'hit_sk' if 'hit_sk' in shown.columns else ('ddsk' if 'ddsk' in shown.columns else None)
    if sk_col is not None:
        cols.append((sk_col, [_fmt_float(v, ".2f") for v in shown[sk_col]]))
    if 'boxcar_size' in shown.columns and (shown['boxcar_size'] > 1).any():
        cols.append(("box", [_fmt_int(v) for v in shown['boxcar_size']]))
    if 'beam_idx' in shown.columns and shown['beam_idx'].nunique() > 1:
        cols.append(("beam", [_fmt_int(v) for v in shown['beam_idx']]))
    if 'coarse_channel' in shown.columns and (shown['coarse_channel'] >= 0).any():
        cols.append(("cc", [_fmt_int(v) for v in shown['coarse_channel']]))
    if 'screen_pass' in shown.columns:
        cols.append(("screen", ["pass" if bool(v) else "FAIL" for v in shown['screen_pass']]))

    widths = [max(len(h), *(len(v) for v in vals)) for h, vals in cols]
    table_title = f"Top {n_show} {'hit' if n_show == 1 else 'hits'} by S/N:"
    lines = [
        *summary_lines,
        "",
        table_title,
        "  ".join(h.rjust(w) for (h, _), w in zip(cols, widths)),
        "  ".join("-" * w for w in widths),
    ]
    for r in range(n_show):
        lines.append("  ".join(vals[r].rjust(w) for (_, vals), w in zip(cols, widths)))
    return "\n".join(lines)


def run(args: list[str] | None = None) -> pd.DataFrame:
    """Parse args and run the search; returns the hit table, survey summary or events table.

    One input runs pipeline.find_et; several run survey.find_et_batch; --cadence runs
    survey.run_cadence. Exits the process for --version (status 0) and when no input
    file is given (status 1).

    Args:
        args (list of str): Command-line arguments; None means ``sys.argv[1:]``.

    Returns:
        pd.DataFrame: Hit table (one input), per-file summary (several inputs) or
        events table (--cadence).
    """
    parser = build_parser()
    args = parser.parse_args(args)

    if args.version:
        print(brief_desc)
        sys.exit(0)

    if not args.input_path:
        logger.error("At least one input file must be supplied")
        sys.exit(1)

    level_map = {"debug": logbook.DEBUG, "info": logbook.INFO, "warning": logbook.WARNING}
    update_levels(logbook.WARNING if args.quiet else level_map[args.group_level], args.debug_list)

    require_cupy("findET")
    config = build_config(args)
    inputs = args.input_path
    gulp_size = 2 ** args.gulp_exponent if args.gulp_exponent is not None else 'auto'
    out = args.output_path or _default_output(inputs, args.output_type)
    find_et_kwargs = dict(
        gulp_size=gulp_size, n_overlap=args.n_overlap,
        prefetch=args.prefetch, verbose=not args.quiet,
    )

    if args.cadence is not None:
        from .survey import run_cadence
        _require_hitdb_output(
            parser, out, args.output_type,
            "--cadence stores scan hits in a hit database; use a .hitdb --output",
        )
        events_out = args.events_out or 'events.csv'
        events, scans = run_cadence(
            inputs, config, pattern=args.cadence, method=args.cadence_method,
            off_threshold=args.off_threshold, gpu_id=args.gpu_id, filename_out=out,
            events_out=events_out, overwrite_obs=args.overwrite_obs, **find_et_kwargs,
        )
        n_events = events['event_id'].nunique() if len(events) else 0
        logger.info(f"{n_events} events in {len(scans)} scans; events -> {events_out}, hits -> {out}")
        return events

    if len(inputs) > 1:
        from .survey import find_et_batch
        _require_hitdb_output(
            parser, out, args.output_type,
            "several inputs are gathered in a hit database; use a .hitdb --output "
            "(and --out-dir for per-file csv/dat/hits files)",
        )
        summary = find_et_batch(
            inputs, config, filename_out=out, gpu_id=args.gpu_id, out_dir=args.out_dir,
            per_file_type=args.per_file_type if args.out_dir else None,
            overwrite_obs=args.overwrite_obs, **find_et_kwargs,
        )
        logger.info(f"Searched {len(summary)} files; hits -> {out}")
        if not args.quiet:
            print(summary[['obs_id', 'n_hits', 'max_snr', 'elapsed', 'gpu']].to_string(index=False))
        return summary

    from .pipeline import find_et
    hit_browser = find_et(
        inputs[0], config, filename_out=out, filetype_out=args.output_type,
        log_config=args.log_config, log_output=args.logfile if args.logfile else False,
        gpu_id=args.gpu_id, overwrite_obs=args.overwrite_obs, **find_et_kwargs,
    )
    try:
        logger.info(f"{len(hit_browser.hit_table)} hits -> {out}")
        if not args.quiet:
            print(format_hit_summary(hit_browser.hit_table, max_rows=10, out=out))
    finally:
        hit_browser.close()
    return hit_browser.hit_table


if __name__ == "__main__":
    cmd_tool()
