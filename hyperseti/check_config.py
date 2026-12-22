""" Command-line utility that validates a hyperseti config and prints it with defaults filled in

Usage::

    hyperseti_check_config                      # show the standard preset
    hyperseti_check_config config.yaml          # validate a YAML file, show the full config
    hyperseti_check_config --preset gbt --max-dd 4 --changed-only
    hyperseti_check_config --set dedoppler.plan=optimal --explain dedoppler.plan
    hyperseti_check_config --template > my_config.yaml

Colour is plain ANSI (no extra dependency). It is off when output is not a terminal, when
``NO_COLOR`` is set, or with ``--no-color``; ``FORCE_COLOR`` or ``--color`` turn it on.
The exit status is 0 for a valid config and 1 for an invalid one (or an unknown --explain key).
"""
from __future__ import annotations

import os
import sys
import textwrap
import warnings
from argparse import ArgumentParser, BooleanOptionalAction, RawDescriptionHelpFormatter
from typing import IO

import yaml

from .config import (CONFIG_PRESETS, DEFAULT_CONFIG, active_methods, config_warnings, field_types,
                     is_auto, is_schema_node, load_config_schema, node_children, parse_set_values,
                     resolve_config, schema_node)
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

Set any option by its dotted key (repeatable), and explain an option or a step:
  hyperseti_check_config --set preprocess.flagging.sk.n_sigma_upper=8 --explain preprocess.flagging

Write a commented starter config for a preset:
  hyperseti_check_config --preset cadence --template > cadence.yaml

Disabled steps and unused method blocks are folded; --all shows every option. Values that
depend on the data ('auto': gulp_size, bandpass window_size, min_fdistance, ...) are
resolved by find_et once the input file is known.
"""

_MISSING = object()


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


def _plain(val: object) -> str:
    """A leaf value as it would be written in YAML (flow style for lists and mappings)."""
    if val is None:
        return 'null'
    if isinstance(val, bool):
        return 'true' if val else 'false'
    return yaml.safe_dump(val, default_flow_style=True).strip().removesuffix('...').strip()


def _fmt_value(val: object, c: Style) -> str:
    """Colour a leaf value by type."""
    if val is None:
        return c('null', 'dim')
    if isinstance(val, bool):
        return c(_plain(val), 'green' if val else 'red')
    if isinstance(val, (int, float)):
        return c(val, 'cyan')
    return c(_plain(val), 'magenta')


def _hint(fspec: dict) -> str:
    """Short allowed-values / bounds hint from a schema field."""
    types = field_types(fspec)
    parts = []
    if 'allowed' in fspec:
        alts = [_plain(a) for a in fspec['allowed']]
        if 'auto' in types:
            alts.append('auto')
        text = ' | '.join(alts)
        if 'list' in types:
            text += ' (or a list)'
        parts.append(text)
    elif 'auto' in types:
        others = [t for t in types if t not in ('auto', 'null')]
        parts.append(' | '.join(['auto'] + (['true', 'false'] if others == ['bool'] else others)))
    if 'min' in fspec:
        parts.append(f">= {fspec['min']}")
    if 'gt' in fspec:
        parts.append(f"> {fspec['gt']}")
    return '; '.join(parts)


def _count_leaves(spec: dict) -> int:
    return sum(_count_leaves(ch) if is_schema_node(ch) else 1 for ch in node_children(spec).values())


def _leaf_line(key: str, val: object, is_changed: bool, fspec: dict, pad: str, c: Style,
               note: str = '') -> str:
    """One ``key: value   # hint`` line, marked with ``*`` when it differs from the default."""
    mark = c('*', 'bold', 'yellow') if is_changed else ' '
    left = f"{pad}{key}: "
    visible = len(left) + len(_plain(val))
    comment = '; '.join(x for x in (_hint(fspec), note) if x)
    tail = ' ' * max(2, 44 - visible) + c('# ' + comment, 'dim') if comment else ''
    return f"{mark} {left}{_fmt_value(val, c)}{tail}"


def _walk(cfg: dict, default: dict, spec: dict, c: Style, indent: int, changed_only: bool,
          show_all: bool, lines: list[str]) -> int:
    """Append lines for one mapping; return the number of leaves that differ from the default.

    Unless ``show_all``, a disabled step shows ``enabled: false`` and its changed options
    only, and an unused method block is folded to one line (or shows its changed options,
    marked as not used).
    """
    n_changed = 0
    pad = '  ' * indent
    methods = spec.get('methods', {})
    active = active_methods(cfg)
    for key, fspec in node_children(spec).items():
        if key not in cfg:
            continue
        val, dflt = cfg[key], default.get(key) if isinstance(default, dict) else None
        if not is_schema_node(fspec):
            is_changed = val != dflt
            n_changed += is_changed
            if not (changed_only and not is_changed):
                lines.append(_leaf_line(key, val, is_changed, fspec, pad, c))
            continue

        dflt = dflt if isinstance(dflt, dict) else {}
        is_method = key in methods
        inactive = is_method and key not in active
        disabled = isinstance(val, dict) and val.get('enabled') is False and 'enabled' in fspec.get('fields', {})
        fold = not show_all and (inactive or disabled)
        header = f"  {pad}{c(key + ':', 'bold', 'blue')}"

        if disabled and fold:
            # Show 'enabled: false', then only the options changed from their defaults
            rest_spec = {**fspec, 'fields': {k: v for k, v in fspec['fields'].items() if k != 'enabled'}}
            sub: list[str] = []
            n_rest = _walk(val, dflt, rest_spec, c, indent + 1, True, show_all, sub)
            en_changed = val.get('enabled') != dflt.get('enabled')
            n_changed += n_rest + en_changed
            if changed_only and not (n_rest or en_changed):
                continue
            n_hidden = _count_leaves(rest_spec) - n_rest
            note = f"{n_hidden} more option{'s' if n_hidden != 1 else ''} hidden (--all)" if n_hidden else ''
            lines.append(header)
            lines.append(_leaf_line('enabled', False, en_changed, fspec['fields']['enabled'],
                                    '  ' * (indent + 1), c, note))
            lines.extend(sub)
            continue

        sub = []
        n = _walk(val, dflt, fspec, c, indent + 1, changed_only or fold, show_all, sub)
        n_changed += n
        tag = ''
        if is_method:
            tag = c('  ◂ active', 'green') if not inactive else c('  (inactive: not used)', 'dim')

        if inactive and fold and not sub:
            if not changed_only:
                n_opts = _count_leaves(fspec)
                lines.append(f"  {pad}{c(key + ':', 'bold', 'blue')} "
                             f"{c(f'(inactive, {n_opts} option' + ('s' if n_opts != 1 else '') + ')', 'dim')}")
        elif sub or not changed_only:
            lines.append(f"{header}{tag}")
            lines.extend(sub)
    return n_changed


def render_config(cfg: dict, c: Style, changed_only: bool = False, show_all: bool = False,
                  schema: dict | None = None, defaults: dict | None = None) -> tuple[str, int]:
    """Render a canonical config as coloured text, in schema (pipeline) order.

    Args:
        cfg (dict): Canonical config.
        c (Style): Styling.
        changed_only (bool): Show only values that differ from ``defaults``.
        show_all (bool): Do not fold disabled steps or unused method blocks.
        schema (dict): Schema. ``None`` means ``load_config_schema()``.
        defaults (dict): Default config. ``None`` means ``DEFAULT_CONFIG``.

    Returns:
        tuple[str, int]: the text, and the number of values that differ from the defaults.
    """
    sections = (schema or load_config_schema())['sections']
    defaults = DEFAULT_CONFIG if defaults is None else defaults
    lines: list[str] = []
    n_changed = 0
    for sec, sspec in sections.items():
        if sec not in cfg:
            continue
        # A section is walked as the single child of a root node, so it folds like a step
        sub: list[str] = []
        n = _walk({sec: cfg[sec]}, {sec: defaults.get(sec, {})}, {'fields': {sec: sspec}}, c, 0,
                  changed_only, show_all, sub)
        n_changed += n
        if sub:
            sub[0] = f"{sub[0]}  {c(sspec['description'], 'dim')}"
            lines.extend(sub)
            lines.append('')
    return '\n'.join(lines), n_changed


def flow_summary(cfg: dict) -> list[str]:
    """The steps a config runs, in order, as short labels (for the 'flow' line)."""
    pl, pp = cfg.get('pipeline', {}), cfg.get('preprocess', {})
    dd, hs = cfg.get('dedoppler', {}), cfg.get('hitsearch', {})
    scr, out = cfg.get('screening', {}), cfg.get('output', {})
    steps = [f"gulps({pl.get('gulp_size', 'auto')})"]
    pf = pp.get('preflag', {})
    edges = pf.get('edges', {})
    if pf.get('enabled'):
        parts = []
        if edges.get('n_chan', 0) > 0:
            parts.append(f"edges {edges['n_chan']}, {edges.get('mode', 'coarse')}")
        files = pf.get('file')
        if files:
            files = files if isinstance(files, list) else [files]
            parts.append('file ' + '+'.join(os.path.basename(str(f)) for f in files))
        if pf.get('ranges'):
            n = len(pf['ranges'])
            parts.append(f"{n} range{'' if n == 1 else 's'}")
        if parts:
            steps.append(f"preflag({'; '.join(parts)})")
    dc = pp.get('dc_spike', {}).get('enabled')
    if dc:
        steps.append(f"dc_spike({'auto' if dc == 'auto' else 'on'})")
    norm = pp.get('normalize', {})
    if norm.get('enabled'):
        fl = pp.get('flagging', {})
        if fl.get('enabled'):
            steps.append(f"flagging({'+'.join(active_methods(fl))})")
        bp = norm.get('bandpass', {})
        steps.append(f"normalize({norm.get('method', 'mad')}, {bp.get('method') if bp.get('enabled') else 'flat'})")
    bx = pp.get('blank_extrema', {})
    if bx.get('enabled'):
        steps.append(f"blank_extrema(> {bx.get('threshold')})")
    if norm.get('enabled') and pp.get('block_sk', {}).get('enabled'):
        steps.append('block_sk')
    max_dd, min_dd = dd.get('max_dd'), dd.get('min_dd')
    rng = f"±{max_dd}" if is_auto(min_dd) else f"{min_dd}..{max_dd}"
    smear = ', smearing corr' if dd.get('apply_smearing_corr') else ''
    steps.append(f"dedoppler({dd.get('kernel')}, {rng} Hz/s, {dd.get('plan')}{smear})")
    hs_parts = [f"S/N ≥ {hs.get('threshold')}"]
    bs = hs.get('boxcar_search', {})
    if bs.get('enabled') and bs.get('n_trials', 1) > 1:
        hs_parts.append(f"boxcar ×{bs['n_trials']}")
    ib = hs.get('iterative_blanking', {})
    if ib.get('enabled'):
        hs_parts.append(f"blanking ×{ib.get('max_iter')}")
        cb = hs.get('comb_blanking', {})
        if cb.get('enabled') and int(ib.get('max_iter', 1)) > 1:
            hs_parts.append('comb blanking')
    steps.append(f"hitsearch({', '.join(hs_parts)})")
    cls = cfg.get('classification', {})
    if cls.get('enabled'):
        cats = cls.get('catalogs')
        steps.append(f"classification({_plain(cats)})" if cats else 'classification(morphology)')
    if scr.get('enabled'):
        steps.append(f"screening({_plain(scr.get('rules'))})")
    extras = ', stamps' if out.get('stamps', {}).get('enabled') else ''
    steps.append(f"output({out.get('rest_frame', 'barycentric')}{extras})")
    return steps


def _wrap_steps(steps: list[str], width: int = 100) -> list[str]:
    """Join flow steps with arrows, breaking lines only between steps."""
    lines, line = [], '  flow: '
    for ii, step in enumerate(steps):
        piece = step if ii == 0 else f" → {step}"
        if len(line) + len(piece) > width and line.strip() != 'flow:':
            lines.append(line)
            line = '        → ' + step
        else:
            line += piece
    lines.append(line)
    return lines


def _get_path(cfg: dict, path: str) -> object:
    node: object = cfg
    for part in path.split('.'):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def explain(path: str, cfg: dict, c: Style) -> str:
    """Describe one option or step: type, allowed values, default, current value, presets.

    Raises:
        KeyError: If ``path`` is not a config key.
    """
    spec = schema_node(path)
    lines = [c(path, 'bold', 'blue')]
    if 'description' in spec:
        lines += ['  ' + ln for ln in textwrap.wrap(spec['description'], 92)]
    if is_schema_node(spec):
        children = node_children(spec)
        methods = spec.get('methods', {})
        lines.append('')
        for key, child in children.items():
            if key in methods:
                continue
            kind = (f"{_count_leaves(child)} options" if is_schema_node(child)
                    else f"default {_plain(child['default'])}" + (f"; {_hint(child)}" if _hint(child) else ''))
            lines.append(f"  {c(key, 'bold')}  {c('(' + kind + ')', 'dim')}")
            if child.get('description'):
                lines += ['      ' + ln for ln in textwrap.wrap(child['description'], 88)]
        if methods:
            current = active_methods(_get_path(cfg, path) or {})
            lines += ['', '  methods (selected by method):']
            for key, child in methods.items():
                state = c('selected', 'green') if key in current else c('not used', 'dim')
                lines.append(f"  {c(key, 'bold')}  ({state}; {_count_leaves(child)} options)")
                if child.get('description'):
                    lines += ['      ' + ln for ln in textwrap.wrap(child['description'], 88)]
        lines += ['', c(f"  Run with --set {path}.<key>=<value> to change an option.", 'dim')]
        return '\n'.join(lines)

    current = _get_path(cfg, path)
    lines += [
        f"  type:     {' | '.join(field_types(spec))}",
        *([f"  allowed:  {_hint(spec)}"] if _hint(spec) else []),
        f"  default:  {_plain(spec['default'])}",
        f"  current:  {_plain(current) if current is not _MISSING else '(not set)'}",
    ]
    default_val = _get_path(DEFAULT_CONFIG, path)
    presets = [f"{name}: {_plain(_get_path(pcfg, path))}" for name, pcfg in CONFIG_PRESETS.items()
               if _get_path(pcfg, path) != default_val]
    lines.append(f"  presets:  {', '.join(presets) if presets else 'no preset changes it'}")
    return '\n'.join(lines)


def _template_node(val: dict, spec: dict, indent: int, lines: list[str]) -> None:
    pad = '  ' * indent
    for key, child in node_children(spec).items():
        if key not in val:
            continue
        if is_schema_node(child):
            if child.get('description'):
                lines.append(f"{pad}# {child['description']}")
            lines.append(f"{pad}{key}:")
            _template_node(val[key], child, indent + 1, lines)
        else:
            left = f"{pad}{key}: {_plain(val[key])}"
            comment = '. '.join(x.rstrip('.') for x in (_hint(child), child.get('description', '')) if x)
            lines.append(f"{left}{' ' * max(2, 34 - len(left))}# {comment}" if comment else left)


def render_template(cfg: dict, source: str) -> str:
    """A commented YAML config holding every option of ``cfg``, ready to edit (round-trips)."""
    schema = load_config_schema()
    lines = [
        f"# hyperseti pipeline config ({source}), written by hyperseti_check_config --template",
        f"# (hyperseti {HYPERSETI_VERSION}). Options you leave out take the defaults, so you can",
        "# delete everything you don't change. Check it with: hyperseti_check_config <file>",
    ]
    for sec, spec in schema['sections'].items():
        if sec not in cfg:
            continue
        lines += ['', f"# {spec['description']}", f"{sec}:"]
        _template_node(cfg[sec], spec, 1, lines)
    return '\n'.join(lines) + '\n'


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
    g.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE",
                   help="Set any option by dotted key, e.g. dedoppler.plan=optimal (repeatable; "
                        "VALUE is parsed as YAML).")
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
    o.add_argument("--all", "-a", dest="show_all", action="store_true",
                   help="Show every option, including disabled steps and unused method blocks.")
    o.add_argument("--explain", "-e", metavar="KEY", default=None,
                   help="Describe one option or step (dotted key, e.g. preprocess.flagging).")
    o.add_argument("--yaml", action="store_true",
                   help="Print the resolved config as plain YAML (no colour, no hints), for piping.")
    o.add_argument("--template", action="store_true",
                   help="Print the resolved config as commented YAML, as a starting point for a config file.")
    o.add_argument("--color", dest="color", action="store_true", default=None, help="Force colour.")
    o.add_argument("--no-color", dest="color", action="store_false", help="Disable colour.")
    return p


def _print_errors(c_err: Style, source: str, exc: Exception, err: IO[str]) -> None:
    print(f"{c_err('✗ INVALID', 'bold', 'red')}  {source}", file=err)
    text = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
    for line in str(text).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('- '):
            print(f"  {c_err('•', 'red')} {line[2:]}", file=err)
        else:
            print(f"  {c_err(line, 'red')}", file=err)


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
            set_values = parse_set_values(getattr(args_ns, 'set_values', None))
            cfg = resolve_config(args_ns.config, preset=args_ns.preset, set_values=set_values, **overrides)
        except (ValueError, FileNotFoundError, TypeError, yaml.YAMLError) as exc:
            _print_errors(c_err, source, exc, err)
            return 1
    deprecations = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    notes = config_warnings(cfg)

    if getattr(args_ns, 'explain', None):
        try:
            print(explain(args_ns.explain, cfg, c_out), file=out)
        except KeyError as exc:
            _print_errors(c_err, f"--explain {args_ns.explain}", exc, err)
            return 1
        return 0

    if args_ns.yaml or getattr(args_ns, 'template', False):
        if args_ns.yaml:
            yaml.safe_dump(cfg, out, sort_keys=False)
        else:
            out.write(render_template(cfg, source))
        for msg in deprecations:
            print(f"deprecated: {msg}", file=err)
        for msg in notes:
            print(f"warning: {msg}", file=err)
        return 0

    text, n_changed = render_config(cfg, c_out, changed_only=args_ns.changed_only,
                                    show_all=getattr(args_ns, 'show_all', False))
    print(f"{c_out('✓ VALID', 'bold', 'green')}  {c_out(source, 'bold')}  "
          f"{c_out(f'(hyperseti {HYPERSETI_VERSION})', 'dim')}", file=out)
    print(file=out)
    print('\n'.join(c_out(ln, 'dim') for ln in _wrap_steps(flow_summary(cfg))), file=out)
    print(file=out)
    print(text, file=out)
    legend = (f"{c_out('*', 'bold', 'yellow')} differs from default "
              f"({n_changed} value{'s' if n_changed != 1 else ''}); "
              f"{c_out('# ...', 'dim')} allowed values. 'auto' values are resolved by find_et; "
              f"--all shows folded options, --explain KEY describes one.")
    print(legend, file=out)
    for msg in deprecations:
        print(f"{c_out('! deprecated:', 'bold', 'yellow')} {msg}", file=out)
    for msg in notes:
        print(f"{c_out('! warning:', 'bold', 'yellow')} {msg}", file=out)
    return 0


def cmd_tool(args: list[str] | None = None) -> None:
    """Console entry point: exits with status 1 if the config is invalid."""
    ns = build_parser().parse_args(args)
    status = check(ns, sys.stdout, sys.stderr)
    if status:
        sys.exit(status)


if __name__ == "__main__":
    cmd_tool()
