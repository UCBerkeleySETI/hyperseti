"""Overrides on top of a config: keyword arguments, command-line options and ``--set KEY=VALUE``."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import yaml

from .defaults import DEFAULT_CONFIG, _deep_merge
from .migration import _expand_method_step, _expand_screening, migrate_config, _parent, v1_bandpass_to_v2


def parse_set_values(items: list[str] | tuple[str, ...] | None) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings (dotted key, YAML value) into ``{key: value}``.

    Example: ``['preprocess.flagging.sk.n_sigma_upper=8', 'dedoppler.plan=optimal']``.

    Raises:
        ValueError: If an item has no ``=`` or an empty key.
    """
    out: dict[str, Any] = {}
    for item in items or ():
        key, sep, raw = item.partition('=')
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--set expects KEY=VALUE with a dotted KEY, got {item!r}")
        out[key] = yaml.safe_load(raw) if raw.strip() else None
    return out


def apply_set_values(cfg: dict, set_values: dict[str, Any] | None) -> dict:
    """Set values by dotted path (e.g. ``{'dedoppler.plan': 'optimal'}``) in ``cfg``, in place.

    Paths are checked when the config is validated; legacy paths are migrated by
    ``merge_config`` like any other legacy key.

    Returns:
        dict: ``cfg``.
    """
    for path, val in (set_values or {}).items():
        parent, leaf = _parent(cfg, path, create=True)
        parent[leaf] = deepcopy(val)
    return cfg


# Command-line options shared by findET and hyperseti_check_config: attribute -> flat override
_OVERRIDE_ARGS: dict[str, str] = {
    'max_dd': 'max_dd', 'min_dd': 'min_dd', 'kernel': 'kernel', 'plan': 'plan',
    'smearing_corr': 'apply_smearing_corr', 'threshold': 'threshold', 'n_boxcar': 'n_boxcar',
}


def add_override_args(parser: Any) -> None:
    """Add the config override options (``--set``, ``--max-dd``, ``--threshold``, ...) to a parser.

    Args:
        parser (argparse.ArgumentParser or argument group): Parser to extend.
    """
    from argparse import BooleanOptionalAction
    parser.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE",
                        help="Set any config option by dotted key, e.g. --set dedoppler.plan=optimal "
                             "(repeatable; VALUE is parsed as YAML). Applied after the other overrides.")
    parser.add_argument("--max-dd", type=float, default=None, help="Maximum drift rate (Hz/s).")
    parser.add_argument("--min-dd", type=float, default=None, help="Minimum drift rate (Hz/s); default -max-dd.")
    parser.add_argument("--threshold", "--snr", dest="threshold", type=float, default=None,
                        help="S/N detection threshold.")
    parser.add_argument("--kernel", choices=["dedoppler", "ddsk", "jetsum"], default=None,
                        help="Dedoppler kernel.")
    parser.add_argument("--plan", choices=["auto", "hybrid", "stepped", "optimal"], default=None,
                        help="Drift-trial plan.")
    parser.add_argument("--n-boxcar", type=int, default=None, help="Boxcar trials 2^0 .. 2^(n-1) channels.")
    parser.add_argument("--smearing-corr", dest="smearing_corr", action=BooleanOptionalAction, default=None,
                        help="Apply (or with --no-smearing-corr, skip) the Doppler smearing correction.")


def overrides_from_args(args: Any) -> dict[str, Any]:
    """Flat config overrides given on the command line (see ``add_override_args``).

    Args:
        args (argparse.Namespace): Parsed arguments.

    Returns:
        dict: ``{override name: value}`` for the options that were given.
    """
    given = {key: getattr(args, attr, None) for attr, key in _OVERRIDE_ARGS.items()}
    return {key: val for key, val in given.items() if val is not None}


# Flat override name -> canonical dotted path (value set as given)
_OVERRIDE_PATHS: dict[str, str] = {
    'max_dd': 'dedoppler.max_dd',
    'min_dd': 'dedoppler.min_dd',
    'plan': 'dedoppler.plan',
    'kernel': 'dedoppler.kernel',
    'apply_smearing_corr': 'dedoppler.apply_smearing_corr',
    'threshold': 'hitsearch.threshold',
    'min_fdistance': 'hitsearch.min_fdistance',
    'merge_duplicates': 'hitsearch.merge_duplicates',
    'merge_boxcar_trials': 'hitsearch.merge_duplicates',
    'gulp_size': 'pipeline.gulp_size',
    'n_overlap': 'pipeline.n_overlap',
    'noise_model': 'preprocess.normalize.method',
    'noise': 'preprocess.normalize.method',
    'rest_frame': 'output.rest_frame',
    'telescope': 'observation.telescope',
    'nfpc': 'observation.nfpc',
}

# Flat override name -> config path whose shorthand forms and migrations apply to the value
# (e.g. ``sk_flag=False``, ``blank_edges=16``, ``n_boxcar=4``, ``n_blank=1``)
_SHORTHAND_OVERRIDES: dict[str, str] = {
    'dc_spike': 'preprocess.dc_spike',
    'sk_flag': 'preprocess.sk_flag',
    'flagging': 'preprocess.flagging',
    'normalize': 'preprocess.normalize',
    'block_sk': 'preprocess.block_sk',
    'blk_sk': 'preprocess.block_sk',
    'blank_edges': 'preprocess.blank_edges',
    'blank_extrema': 'preprocess.blank_extrema',
    'n_boxcar': 'pipeline.n_boxcar',
    'boxcar_search': 'hitsearch.boxcar_search',
    'n_blank': 'pipeline.n_blank',
    'iterative_blanking': 'hitsearch.iterative_blanking',
    'comb_blanking': 'hitsearch.comb_blanking',
    'classification': 'classification',
    'stamps': 'output.stamps',
}

# Overrides for which None is a value (reset to 'auto' or switch off), not "keep"
_NONE_OVERRIDES = ('min_dd', 'min_fdistance', 'bandpass', 'classification', 'screening')


_MISSING_OVERRIDE = object()


def _override_bandpass(cfg: dict, val: Any, poly_order: Any = None) -> None:
    """Apply the ``bandpass`` (and ``poly_fit``) flat overrides to a canonical config.

    ``val`` is a method name, None or a bool (off or on), a v1 or canonical mapping, or
    ``_MISSING_OVERRIDE`` when only ``poly_fit`` is given. Window options in a v1 mapping
    go to the block of the config's current moving method.
    """
    bp = cfg.setdefault('preprocess', {}).setdefault('normalize', {}).setdefault('bandpass', {})
    v1: dict[str, Any] = {} if poly_order is None else {'poly_order': int(poly_order)}
    if isinstance(val, bool):
        new = {**v1_bandpass_to_v2(v1), 'enabled': val}
    elif isinstance(val, dict):
        if {'n_points', 'window_size', 'poly_order', 'n_iter', 'clip_sigma'} & set(val):
            v1.update(val)
            new = v1_bandpass_to_v2(v1, bp.get('method'))
        else:
            new = _deep_merge(v1_bandpass_to_v2(v1), _expand_method_step(deepcopy(val)))
    elif val is _MISSING_OVERRIDE:
        new = v1_bandpass_to_v2(v1)
        if poly_order:        # as v1: poly_fit > 0 alone selects the polynomial
            new.update(enabled=True, method='poly')
    else:
        new = v1_bandpass_to_v2({**v1, 'method': val})
    bp.update(_deep_merge(bp, new))


def _override_screening(cfg: dict, val: Any) -> None:
    """Apply the ``screening`` flat override to a canonical config.

    None or False switches screening off and resets its options; rules (a name or a list)
    or a mapping change only what they give.
    """
    if val is None or val is False:
        cfg['screening'] = deepcopy(DEFAULT_CONFIG['screening'])
        return
    if isinstance(val, tuple):
        val = list(val)
    if not isinstance(val, (str, list, dict)):
        raise ValueError(f"screening override must be a rule name, list of names, dict, or None; "
                         f"got {type(val).__name__}")
    scr = deepcopy(_expand_screening(val))
    telescope = scr.pop('telescope', None)      # schema v1 place of observation.telescope
    if telescope is not None:
        cfg.setdefault('observation', {})['telescope'] = telescope
    cfg.setdefault('screening', {}).update(scr)


def _apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply flat convenience overrides onto a canonical pipeline config dict, in place.

    Raises:
        ValueError: If an override name is unknown or a value has the wrong form.
    """
    if 'bandpass' in overrides or overrides.get('poly_fit') is not None:
        _override_bandpass(cfg, overrides.get('bandpass', _MISSING_OVERRIDE), overrides.get('poly_fit'))
    for key, val in overrides.items():
        if val is None and key not in _NONE_OVERRIDES:
            continue
        if key in ('bandpass', 'poly_fit'):
            continue        # applied above
        if key == 'screening':
            _override_screening(cfg, val)
        elif key in _SHORTHAND_OVERRIDES:
            migrated = migrate_config(apply_set_values({}, {_SHORTHAND_OVERRIDES[key]: deepcopy(val)}), warn=False)
            cfg.update(_deep_merge(cfg, migrated))
        elif key in _OVERRIDE_PATHS:
            parent, leaf = _parent(cfg, _OVERRIDE_PATHS[key], create=True)
            parent[leaf] = deepcopy(val)
        else:
            valid = sorted([*_OVERRIDE_PATHS, *_SHORTHAND_OVERRIDES, 'bandpass', 'poly_fit', 'screening'])
            raise ValueError(f"Unknown config override '{key}'. Valid overrides: {valid}")
    return cfg


# Config overrides that are also arguments of find_et(), which resolves them against the data
_FIND_ET_ARGUMENTS = ('gulp_size', 'n_overlap')


def _split_config_overrides(kwargs: dict) -> tuple[dict, dict]:
    """Split find_et keyword arguments into (config overrides, everything else)."""
    names = {*_OVERRIDE_PATHS, *_SHORTHAND_OVERRIDES, 'bandpass', 'poly_fit', 'screening'}
    names -= set(_FIND_ET_ARGUMENTS)
    overrides = {k: v for k, v in kwargs.items() if k in names}
    return overrides, {k: v for k, v in kwargs.items() if k not in names}
