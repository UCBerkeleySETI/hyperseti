""" Command-line utility that validates a hyperseti config and prints it with defaults filled in

Usage::

    hyperseti_check_config                      # show the standard preset
    hyperseti_check_config config.yaml          # validate a YAML file, show the full config
    hyperseti_check_config --preset gbt --max-dd 4 --changed-only

Colour is plain ANSI (no extra dependency). It is off when output is not a terminal, when
``NO_COLOR`` is set, or with ``--no-color``; ``FORCE_COLOR`` or ``--color`` turn it on.
The exit status is 0 for a valid config and 1 for an invalid one.
"""
from __future__ import annotations

import os
import sys
import warnings
from argparse import ArgumentParser, BooleanOptionalAction, RawDescriptionHelpFormatter
from typing import IO

import yaml

from .config import (CONFIG_PRESETS, DEFAULT_CONFIG, load_config_schema, resolve_config)
from .version import HYPERSETI_VERSION

HELP_EPILOGUE = """
Examples
--------
Show the standard preset with all defaults:
  hyperseti_check_config

Validate a YAML config (exit status 1 if invalid) and show what it resolves to:
  hyperseti_check_config my_config.yaml

Show only the values that differ from the defaults, after overrides:
  hyperseti_check_config --preset wideband --max-dd 4 --changed-only

Keys that depend on the data (gulp_size, bandpass window_size, min_fdistance, ...) are
resolved by find_et once the input file is known; they appear here as null or 'auto'.
"""


class Style:
    """Minimal ANSI styling; every method returns the text unchanged when disabled."""

    CODES = {'bold': '1', 'dim': '2', 'red': '31', 'green': '32', 'yellow': '33',
             'blue': '34', 'magenta': '35', 'cyan': '36'}

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def __call__(self, text: object, *styles: str) -> str:
        text = str(text)
        if not self.enabled or not styles:
            return text
        codes = ';'.join(self.CODES[s] for s in styles)
        return f"\033[{codes}m{text}\033[0m"


def use_color(stream: IO[str], flag: bool | None) -> bool:
    """Decide whether to colour output: explicit flag, then NO_COLOR / FORCE_COLOR, then isatty."""
    if flag is not None:
        return flag
    if os.environ.get('NO_COLOR'):
        return False
    if os.environ.get('FORCE_COLOR'):
        return True
    return stream.isatty()


def _fmt_value(val: object, c: Style) -> str:
    """Colour a leaf value by type."""
    if val is None:
        return c('null', 'dim')
    if isinstance(val, bool):
        return c('true' if val else 'false', 'green' if val else 'red')
    if isinstance(val, (int, float)):
        return c(val, 'cyan')
    return c(yaml.safe_dump(val, default_flow_style=True).strip().removesuffix('...').strip(), 'magenta')


def _hint(fspec: dict) -> str:
    """Short allowed-values / bounds hint from a schema field."""
    parts = []
    if 'allowed' in fspec:
        parts.append(' | '.join('null' if a is None else str(a).lower() if isinstance(a, bool) else str(a)
                                for a in fspec['allowed']))
    elif 'allowed_str' in fspec:
        parts.append(' | '.join(fspec['allowed_str']) + ' | int')
    if 'min' in fspec:
        parts.append(f">= {fspec['min']}")
    if 'gt' in fspec:
        parts.append(f"> {fspec['gt']}")
    return '; '.join(parts)


def _walk(cfg: dict, default: dict, spec: dict, c: Style, indent: int, changed_only: bool,
          lines: list[str]) -> int:
    """Append coloured lines for one mapping; return the number of non-default leaves."""
    n_changed = 0
    for key, fspec in spec['fields'].items():
        if key not in cfg:
            continue
        val, dflt = cfg[key], default.get(key)
        pad = '  ' * indent
        if 'fields' in fspec:
            sub: list[str] = []
            n = _walk(val, dflt if isinstance(dflt, dict) else {}, fspec, c, indent + 1, changed_only, sub)
            n_changed += n
            if sub or not changed_only:
                lines.append(f"  {pad}{c(key + ':', 'bold', 'blue')}")
                lines.extend(sub)
            continue
        is_changed = val != dflt
        n_changed += is_changed
        if changed_only and not is_changed:
            continue
        mark = c('*', 'bold', 'yellow') if is_changed else ' '
        left = f"{pad}{key}: "
        value = _fmt_value(val, c)
        visible = len(left) + len(_fmt_value(val, Style(False)))
        hint = _hint(fspec)
        tail = ' ' * max(2, 44 - visible) + c('# ' + hint, 'dim') if hint else ''
        lines.append(f"{mark} {left}{value}{tail}")
    return n_changed


def render_config(cfg: dict, c: Style, changed_only: bool = False) -> tuple[str, int]:
    """Render a canonical config as coloured text.

    Returns:
        tuple[str, int]: the text, and the number of values that differ from DEFAULT_CONFIG.
    """
    schema = load_config_schema()['sections']
    lines: list[str] = []
    n_changed = 0
    for sec, sspec in schema.items():
        if sec not in cfg:
            continue
        sub: list[str] = []
        n = _walk(cfg[sec], DEFAULT_CONFIG.get(sec, {}), sspec, c, 1, changed_only, sub)
        n_changed += n
        if sub or not changed_only:
            lines.append(f"  {c(sec + ':', 'bold', 'blue')}  {c(sspec['description'], 'dim')}")
            lines.extend(sub)
            lines.append('')
    return '\n'.join(lines), n_changed


def build_parser() -> ArgumentParser:
    """Argument parser for hyperseti_check_config."""
    p = ArgumentParser(description=f"Validate a hyperseti config and show it with defaults filled in "
                                   f"(hyperseti {HYPERSETI_VERSION}).",
                       formatter_class=RawDescriptionHelpFormatter, epilog=HELP_EPILOGUE)
    p.add_argument("config", nargs="?", default=None,
                   help="YAML file or preset name. Default: the --preset preset.")
    p.add_argument("--preset", default='standard', choices=sorted(CONFIG_PRESETS),
                   help="Preset used when no config is given. Default: standard.")
    g = p.add_argument_group("overrides (as findET)")
    g.add_argument("--max-dd", type=float, default=None, help="Maximum drift rate (Hz/s).")
    g.add_argument("--min-dd", type=float, default=None, help="Minimum drift rate (Hz/s).")
    g.add_argument("--threshold", "--snr", dest="threshold", type=float, default=None, help="S/N threshold.")
    g.add_argument("--kernel", choices=["dedoppler", "ddsk"], default=None, help="Dedoppler kernel.")
    g.add_argument("--plan", choices=["stepped", "optimal"], default=None, help="Drift-trial plan.")
    g.add_argument("--n-boxcar", type=int, default=None, help="Boxcar trials 2^0 .. 2^(n-1) channels.")
    g.add_argument("--smearing-corr", dest="smearing_corr", action=BooleanOptionalAction, default=None,
                   help="Apply (or skip) the Doppler smearing correction.")
    o = p.add_argument_group("output")
    o.add_argument("--changed-only", "-c", action="store_true",
                   help="Show only values that differ from the defaults.")
    o.add_argument("--yaml", action="store_true",
                   help="Print the resolved config as plain YAML (no colour, no hints), for piping.")
    o.add_argument("--color", dest="color", action="store_true", default=None, help="Force colour.")
    o.add_argument("--no-color", dest="color", action="store_false", help="Disable colour.")
    return p


def check(args_ns, out: IO[str], err: IO[str]) -> int:
    """Resolve and report on a config; returns the process exit status (0 valid, 1 invalid)."""
    c_out = Style(use_color(out, args_ns.color))
    c_err = Style(use_color(err, args_ns.color))

    overrides = {}
    for attr, key in (('max_dd', 'max_dd'), ('min_dd', 'min_dd'), ('kernel', 'kernel'), ('plan', 'plan'),
                      ('smearing_corr', 'apply_smearing_corr'), ('threshold', 'threshold'),
                      ('n_boxcar', 'n_boxcar')):
        val = getattr(args_ns, attr, None)
        if val is not None:
            overrides[key] = val

    source = args_ns.config or f"preset '{args_ns.preset}'"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            cfg = resolve_config(args_ns.config, preset=args_ns.preset, **overrides)
        except (ValueError, FileNotFoundError, TypeError, yaml.YAMLError) as exc:
            print(f"{c_err('✗ INVALID', 'bold', 'red')}  {source}", file=err)
            for line in str(exc).splitlines():
                text = line.strip()
                if not text:
                    continue
                if text.startswith('- '):
                    print(f"  {c_err('•', 'red')} {text[2:]}", file=err)
                else:
                    print(f"  {c_err(text, 'red')}", file=err)
            return 1
    deprecations = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]

    if args_ns.yaml:
        yaml.safe_dump(cfg, out, sort_keys=False)
        return 0

    text, n_changed = render_config(cfg, c_out, changed_only=args_ns.changed_only)
    print(f"{c_out('✓ VALID', 'bold', 'green')}  {c_out(source, 'bold')}  "
          f"{c_out(f'(hyperseti {HYPERSETI_VERSION})', 'dim')}", file=out)
    print(file=out)
    print(text, file=out)
    legend = (f"{c_out('*', 'bold', 'yellow')} differs from default "
              f"({n_changed} value{'s' if n_changed != 1 else ''}); "
              f"{c_out('# ...', 'dim')} allowed values. Unset data-dependent keys "
              f"(null / auto) are resolved by find_et.")
    print(legend, file=out)
    for msg in deprecations:
        print(f"{c_out('! deprecated:', 'bold', 'yellow')} {msg}", file=out)
    return 0


def cmd_tool(args: list[str] | None = None) -> None:
    """Console entry point: exits with status 1 if the config is invalid."""
    ns = build_parser().parse_args(args)
    status = check(ns, sys.stdout, sys.stderr)
    if status:
        sys.exit(status)


if __name__ == "__main__":
    cmd_tool()
