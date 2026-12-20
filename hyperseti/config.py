""" Pipeline configuration defaults, presets, schema validation, loading, and overrides

Every search option has one default, defined here and described exhaustively in
``hyperseti/config_schema.yml``. A user config only needs the keys it changes:
``merge_config()`` expands shorthands, migrates legacy keys (with ``DeprecationWarning``,
see ``migrate_config``), fills in defaults, and validates the result against the schema.
Values derived from the data or the file header are ``'auto'`` (null is accepted as an
input alias for them).

The defaults aim to give a calibrated, low-false-positive narrowband search on Breakthrough
Listen-style filterbank data without tuning:

* normalisation to S/N is on, with spectral kurtosis flagging of the statistics, MAD noise
  estimation (``noise_model: 'mad'``), and the bandpass is flattened with a robust moving
  median (``bandpass.method: 'moving_median'``). Without flattening, the PFB roll-off at
  coarse-channel edges produces hundreds of false hits per coarse channel (Voyager 1:
  ~450 at S/N >= 10). The moving median can remove broadband signals of similar width to
  its window, which does not matter for a narrowband search.
* the DC spike at the centre of each coarse channel is replaced when the channelisation is
  known (``enabled: 'auto'``), and silently skipped when it is not. 32 channels at each
  coarse-channel edge are blanked.
* the DDSK kernel is used, so every hit carries a drift-path spectral kurtosis for RFI
  screening, with a detection threshold of S/N 20 and up to four passes of iterative
  blanking with 8 channels of padding.
* gulps overlap by enough channels for any signal within ``max_dd`` to lie wholly inside
  one gulp (``n_overlap: 'auto'``), and each hit is kept only by the gulp that owns the
  midpoint of its drift path, so no signal is lost or duplicated at gulp edges.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable
import warnings

import yaml

CONFIG_SCHEMA_PATH = Path(__file__).parent / 'config_schema.yml'
_SCHEMA_CACHE: dict | None = None

DEFAULT_CONFIG: dict = {
    'preprocess': {
        'dc_spike': {
            'enabled': 'auto',           # 'auto' / True / False
            'n_chan': 1,
            'n_avg': 4,
            'nfpc': 'auto',              # 'auto': from the header or BL presets
            'dc_bin': 'auto',            # 'auto': nfpc // 2
        },
        'sk_flag': {
            'enabled': True,             # SK flagging of channels excluded from noise statistics
            'n_sigma': None,             # Overrides both bounds when set
            'n_sigma_upper': 10.0,
            'n_sigma_lower': 10.0,
            'flag_upper': True,
            'flag_lower': True,
            'pad_mask': True,
        },
        'normalize': True,               # Convert to S/N units
        'bandpass': {
            'method': 'moving_median',   # 'moving_median' / 'moving_average' / 'poly' / None
            'n_points': 10000,
            'window_size': 'auto',       # 'auto': ceil(n_points / n_time)
            'poly_order': 0,             # Polynomial degree when method is 'poly'
            'n_iter': 3,                 # Sigma-clipping passes (moving_average)
            'clip_sigma': 5.0,           # Residual clipping sigma (moving_average)
        },
        'noise_model': 'mad',            # 'mad' or 'std'
        'blank_edges': {
            'n_chan': 32,                # Channels to blank at each edge (0 disables)
            'mode': 'coarse',            # 'coarse' or 'gulp'
            'nfpc': 'auto',
        },
        'blank_extrema': {
            'enabled': False,
            'threshold': None,           # S/N threshold (required when enabled: True)
            'do_neg': False,
        },
        'block_sk': {
            'enabled': False,            # Block SK / broadband detection columns
            'n_chan_subband': 8192,
            'n_dilate': 3,
            'z_det': 5.0,
        },
    },
    'dedoppler': {
        'kernel': 'ddsk',                # 'ddsk' or 'dedoppler'
        'max_dd': 10.0,                  # Hz/s
        'min_dd': 'auto',                # Hz/s ('auto': -|max_dd|)
        'apply_smearing_corr': True,     # Recover S/N lost to drift within a time sample
        'plan': 'stepped',               # 'stepped' or 'optimal'
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': 'auto',         # Channels ('auto': channels spanned at max_dd)
    },
    'pipeline': {
        'gulp_size': 'auto',             # Channels per gulp, or 'auto'
        'n_overlap': 'auto',             # Gulp overlap in channels, or 'auto'
        'n_boxcar': 1,                   # Boxcar trials of width 2**0 .. 2**(n_boxcar - 1)
        'merge_boxcar_trials': True,
        'iterative_blanking': {
            'enabled': True,
            'max_iter': 4,
            'padding': 8,
        },
    },
    'screening': {
        'enabled': False,
        'rules': None,                   # Bundled name, YAML path, dict, or list
        'telescope': 'auto',             # 'auto': file header telescope_id
        'drop': False,
        'reject_nan': True,
    },
    'output': {
        'barycentric': True,
        'telescope': 'auto',             # 'auto': file header telescope_id
        'stamps': {
            'padding': 40,
            'normalized': False,
        },
    },
}


AUTO = 'auto'


def is_auto(val: object) -> bool:
    """True for the ``'auto'`` marker, or ``None`` (its input alias): derive the value from the data."""
    return val is None or (isinstance(val, str) and val == AUTO)


def none_if_auto(val: object) -> object:
    """``None`` for ``'auto'`` (or ``None``), else ``val``: for functions that take ``None`` as 'derive it'."""
    return None if is_auto(val) else val


def load_config_schema() -> dict:
    """Load the canonical YAML configuration schema (cached)."""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        with open(CONFIG_SCHEMA_PATH) as fh:
            _SCHEMA_CACHE = yaml.safe_load(fh)
    return deepcopy(_SCHEMA_CACHE)


def is_schema_node(spec: dict) -> bool:
    """True if a schema entry is a nested node (a step with ``fields`` and/or ``methods``)."""
    return 'fields' in spec or 'methods' in spec


def node_children(spec: dict) -> dict:
    """All keys a schema node accepts: its ``fields`` followed by its ``methods`` blocks."""
    return {**spec.get('fields', {}), **spec.get('methods', {})}


def field_types(fspec: dict) -> list[str]:
    """The ``type`` of a schema field as a list."""
    return fspec['type'] if isinstance(fspec['type'], list) else [fspec['type']]


def active_methods(node: dict) -> list[str]:
    """Method blocks selected by a step's ``method`` value (a name or a list of names)."""
    method = node.get('method') if isinstance(node, dict) else None
    if method is None:
        return []
    return list(method) if isinstance(method, (list, tuple)) else [method]


def schema_node(path: str, schema: dict | None = None) -> dict:
    """Schema entry for a dotted config path, e.g. ``'preprocess.sk_flag'`` or ``'dedoppler.max_dd'``.

    Raises:
        KeyError: If the path is not in the schema.
    """
    schema = schema or load_config_schema()
    parts = path.split('.')
    sections = schema['sections']
    if parts[0] not in sections:
        raise KeyError(f"Unknown config section '{parts[0]}' (valid: {list(sections)})")
    spec = sections[parts[0]]
    for ii, part in enumerate(parts[1:], start=1):
        children = node_children(spec) if is_schema_node(spec) else {}
        if part not in children:
            raise KeyError(f"Unknown config key '{'.'.join(parts[:ii + 1])}'")
        spec = children[part]
    return spec


def schema_defaults(schema: dict | None = None) -> dict:
    """The default config described by the schema, including every method block."""
    def _node(spec: dict) -> dict:
        return {key: (_node(child) if is_schema_node(child) else deepcopy(child['default']))
                for key, child in node_children(spec).items()}

    schema = schema or load_config_schema()
    return {sec: _node(spec) for sec, spec in schema['sections'].items()}


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _same_value(val: object, allowed: object) -> bool:
    """Equality that keeps bool and int apart (``True == 1`` in Python)."""
    return type(val) is type(allowed) and val == allowed


def _check_field(val: object, fspec: dict, fpath: str, errors: list[str]) -> None:
    """Validate one leaf value against its field spec, appending messages to ``errors``."""
    types = field_types(fspec)
    if val is None:
        if 'null' not in types:
            errors.append(f"'{fpath}' cannot be null")
        return
    if isinstance(val, str) and val == AUTO and 'auto' in types:
        return

    if 'allowed' in fspec:
        is_list = isinstance(val, list) and 'list' in types
        items = val if is_list else [val]
        if is_list and not items:
            errors.append(f"'{fpath}' must not be an empty list")
            return
        if not all(any(_same_value(v, a) for a in fspec['allowed']) for v in items):
            or_list = " (or a list of them)" if 'list' in types else ""
            errors.append(f"'{fpath}' must be one of {fspec['allowed']}{or_list}, got {val!r}")
            return

    if isinstance(val, str):
        if 'str' not in types:
            errors.append(f"'{fpath}' must be {types}, got str ({val!r})")
    elif isinstance(val, bool):
        if 'bool' not in types:
            errors.append(f"'{fpath}' must be {types}, got bool ({val!r})")
    elif isinstance(val, (int, float)):
        if isinstance(val, int) and 'int' not in types and 'number' not in types:
            errors.append(f"'{fpath}' must be {types}, got int ({val!r})")
            return
        if isinstance(val, float) and 'number' not in types:
            errors.append(f"'{fpath}' must be {types}, got float ({val!r})")
            return
        if 'min' in fspec and val < fspec['min']:
            errors.append(f"'{fpath}' must be >= {fspec['min']}, got {val}")
        if 'gt' in fspec and val <= fspec['gt']:
            errors.append(f"'{fpath}' must be > {fspec['gt']}, got {val}")
    elif isinstance(val, dict):
        if 'dict' not in types:
            errors.append(f"'{fpath}' must be {types}, got dict")
    elif isinstance(val, list):
        if 'list' not in types:
            errors.append(f"'{fpath}' must be {types}, got list")
    else:
        errors.append(f"'{fpath}' has unsupported type {type(val).__name__}")


def _validate_node(node: dict, spec: dict, path: str, errors: list[str]) -> None:
    """Recursively validate a mapping ``node`` against schema ``spec`` (fields and method blocks)."""
    children = node_children(spec)
    for key in node:
        if key not in children:
            errors.append(f"Unknown config key '{path}{key}' (valid: {sorted(children)})")

    for key, fspec in children.items():
        if key not in node:
            continue
        val = node[key]
        fpath = f"{path}{key}"
        if is_schema_node(fspec):
            if not isinstance(val, dict):
                errors.append(f"'{fpath}' must be a mapping, got {type(val).__name__}")
                continue
            _validate_node(val, fspec, f"{fpath}.", errors)
        else:
            _check_field(val, fspec, fpath, errors)


def validate_config(config: dict, strict: bool = True, schema: dict | None = None) -> dict:
    """Validate a canonical pipeline config dict against ``config_schema.yml``.

    Args:
        config (dict): Canonical configuration dictionary (typically from ``merge_config``).
        strict (bool): Unused placeholder retained for API clarity; unknown keys always error.
        schema (dict): Schema to validate against. ``None`` means ``load_config_schema()``.

    Returns:
        dict: The validated config dictionary (unchanged).

    Raises:
        ValueError: If any section, key, type, allowed value, bound, or cross-field
            constraint fails validation.
    """
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping, got {type(config).__name__}")

    schema = schema or load_config_schema()
    sections = schema['sections']
    errors: list[str] = []

    for sec in config:
        if sec not in sections:
            errors.append(f"Unknown config section '{sec}' (valid: {sorted(sections)})")

    for sec, spec in sections.items():
        if sec not in config:
            continue
        val = config[sec]
        if not isinstance(val, dict):
            errors.append(f"Section '{sec}' must be a mapping, got {type(val).__name__}")
            continue
        _validate_node(val, spec, f"{sec}.", errors)

    # Cross-field constraints
    pp = config.get('preprocess', {}) if isinstance(config.get('preprocess'), dict) else {}
    be = pp.get('blank_extrema', {}) if isinstance(pp.get('blank_extrema'), dict) else {}
    if be.get('enabled') is True and be.get('threshold') is None:
        errors.append("'preprocess.blank_extrema.threshold' is required when enabled is True")

    dd = config.get('dedoppler', {}) if isinstance(config.get('dedoppler'), dict) else {}
    max_dd = dd.get('max_dd')
    min_dd = dd.get('min_dd')
    if _is_number(max_dd) and is_auto(min_dd) and float(max_dd) < 0:
        errors.append(
            f"'dedoppler.max_dd' ({max_dd}) must be >= 0 when 'dedoppler.min_dd' is 'auto'"
        )
    if _is_number(max_dd) and _is_number(min_dd) and float(min_dd) > float(max_dd):
        errors.append(f"'dedoppler.min_dd' ({min_dd}) must be <= 'dedoppler.max_dd' ({max_dd})")

    scr = config.get('screening', {}) if isinstance(config.get('screening'), dict) else {}
    if scr.get('enabled') is True and not scr.get('rules'):
        errors.append("'screening.rules' is required when 'screening.enabled' is True")

    if errors:
        raise ValueError("Invalid hyperseti config:\n  - " + "\n  - ".join(errors))
    return config


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a deep copy of base with override merged in, recursing into nested dicts."""
    out = deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


# ------------------------------------------------------------------ migrations
#
# migrate_config() turns any accepted input into the canonical nested layout, in four passes:
#   1. custom migrations that need more than a move (merging, conditional defaults);
#   2. SHORTHANDS: expand compact values (``sk_flag: false``, ``blank_edges: 32``) into mappings;
#   3. LEGACY_MOVES: renamed or relocated keys, each with one DeprecationWarning;
#   4. shorthands again (for moved values), then null -> 'auto' for fields that take 'auto'.
# Every pass is idempotent, so a canonical config passes through unchanged.

def _warn_deprecated(msg: str) -> None:
    warnings.warn(msg, DeprecationWarning, stacklevel=4)


def _no_warn(msg: str) -> None:
    pass


@dataclass(frozen=True)
class Move:
    """A renamed or relocated config key.

    The value at dotted path ``old`` is moved to ``new`` (converted by ``transform`` if
    given), with a DeprecationWarning. A value already present at ``new`` wins.
    """
    old: str
    new: str
    transform: Callable[[Any], Any] | None = None
    hint: str | None = None     # Replacement named in the warning (default: 'new')


LEGACY_MOVES: tuple[Move, ...] = (
    Move('preprocess.bandpass_n_points', 'preprocess.bandpass.n_points'),
    Move('preprocess.bandpass_window', 'preprocess.bandpass.window_size'),
    Move('preprocess.noise', 'preprocess.noise_model'),
    Move('preprocess.blank_edges.coarse_only', 'preprocess.blank_edges.mode',
         transform=lambda co: 'coarse' if co else 'gulp', hint="'preprocess.blank_edges.mode: coarse|gulp'"),
    Move('preprocess.blk_sk', 'preprocess.block_sk'),
    Move('hitsearch.merge_boxcar_trials', 'pipeline.merge_boxcar_trials'),
)


def _expand_enable(coerce: Callable[[Any], Any] = bool) -> Callable[[Any], Any]:
    """Shorthand for a step with ``enabled``: a scalar sets it; a non-empty mapping enables."""
    def expand(val: Any) -> Any:
        if not isinstance(val, dict):
            return {'enabled': coerce(val)}
        if val and 'enabled' not in val:
            return {**val, 'enabled': True}
        return val
    return expand


def _expand_blank_edges(val: Any) -> Any:
    if isinstance(val, dict):
        return val
    return {'n_chan': 0} if (val is False or val is None) else {'n_chan': int(val)}


def _expand_blank_extrema(val: Any) -> Any:
    if not isinstance(val, dict):
        if val is False or val is None:
            return {'enabled': False, 'threshold': None}
        return {'enabled': True, 'threshold': float(val)}
    if val.get('threshold') is not None and 'enabled' not in val:
        return {**val, 'enabled': True}
    return val


def _expand_screening(val: Any) -> Any:
    if val is None or val is False:
        return {'enabled': False, 'rules': None}
    if isinstance(val, (str, list)):
        return {'enabled': True, 'rules': deepcopy(val)}
    if isinstance(val, dict) and val.get('rules') and 'enabled' not in val:
        return {**val, 'enabled': True}
    return val


# Dotted path -> function expanding a shorthand value into its canonical form
SHORTHANDS: dict[str, Callable[[Any], Any]] = {
    'preprocess.dc_spike': _expand_enable(coerce=lambda v: v),     # keeps 'auto'
    'preprocess.sk_flag': _expand_enable(),
    'preprocess.bandpass': lambda v: v if isinstance(v, dict) else {'method': v},
    'preprocess.blank_edges': _expand_blank_edges,
    'preprocess.blank_extrema': _expand_blank_extrema,
    'preprocess.block_sk': _expand_enable(),
    'pipeline.n_boxcar': lambda v: 1 if v is None else v,
    'pipeline.iterative_blanking': _expand_enable(),
    'screening': _expand_screening,
}


def _parent(cfg: dict, path: str, create: bool = False) -> tuple[dict | None, str]:
    """The mapping holding the last key of a dotted path, and that key.

    With ``create``, missing intermediate mappings are added; otherwise ``None`` is
    returned for the mapping when the path does not exist.
    """
    parts = path.split('.')
    node = cfg
    for ii, part in enumerate(parts[:-1]):
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            if not create:
                return None, parts[-1]
            if nxt is not None:
                raise ValueError(f"Config key '{'.'.join(parts[:ii + 1])}' must be a mapping "
                                 f"to set '{path}', got {type(nxt).__name__}")
            nxt = node[part] = {}
        node = nxt
    return node, parts[-1]


def _apply_shorthands(cfg: dict) -> None:
    for path, expand in SHORTHANDS.items():
        parent, leaf = _parent(cfg, path)
        if parent is not None and leaf in parent:
            parent[leaf] = expand(parent[leaf])


def _apply_moves(cfg: dict, moves: tuple[Move, ...], warn: Callable[[str], None]) -> None:
    for move in moves:
        parent, leaf = _parent(cfg, move.old)
        if parent is None or leaf not in parent:
            continue
        val = parent.pop(leaf)
        warn(f"'{move.old}' is deprecated; use {move.hint or repr(move.new)}.")
        if move.transform is not None:
            val = move.transform(val)
        target, tleaf = _parent(cfg, move.new, create=True)
        target.setdefault(tleaf, val)


def _migrate_top_level_sk_flag(cfg: dict, warn: Callable[[str], None]) -> None:
    """Top-level ``sk_flag`` section -> ``preprocess.sk_flag`` (merged with any existing one)."""
    legacy_sk = cfg.pop('sk_flag', None)
    if legacy_sk is None:
        return
    warn("Top-level 'sk_flag' section is deprecated; use 'preprocess.sk_flag'.")
    pp = cfg.setdefault('preprocess', {})
    if not isinstance(pp, dict):
        return
    existing = pp.get('sk_flag')
    if existing is None:
        pp['sk_flag'] = deepcopy(legacy_sk)
    elif existing is True and isinstance(legacy_sk, dict):
        pp['sk_flag'] = {'enabled': True, **deepcopy(legacy_sk)}
    elif isinstance(existing, dict) and isinstance(legacy_sk, dict):
        pp['sk_flag'] = {**deepcopy(legacy_sk), **existing}


def _migrate_poly_fit(cfg: dict, warn: Callable[[str], None]) -> None:
    """``preprocess.poly_fit`` -> ``bandpass.poly_order``, selecting ``method: poly`` if > 0 and unset."""
    pp = cfg.get('preprocess')
    if not isinstance(pp, dict) or 'poly_fit' not in pp:
        return
    warn("'preprocess.poly_fit' is deprecated; use 'preprocess.bandpass.poly_order'.")
    pf = pp.pop('poly_fit')
    bp, _ = _parent(cfg, 'preprocess.bandpass.poly_order', create=True)
    bp.setdefault('poly_order', pf)
    if pf and 'method' not in bp:
        bp['method'] = 'poly'


def _migrate_blank_hits(cfg: dict, warn: Callable[[str], None]) -> None:
    """``pipeline.blank_hits`` / ``pipeline.n_blank`` -> ``pipeline.iterative_blanking``."""
    pl = cfg.get('pipeline')
    if not isinstance(pl, dict):
        return
    has_n_blank = 'n_blank' in pl
    has_blank_hits = 'blank_hits' in pl
    if not (has_n_blank or has_blank_hits):
        return
    if has_blank_hits:
        warn("'pipeline.blank_hits' is deprecated; use 'pipeline.iterative_blanking'.")
    if has_n_blank:
        warn("'pipeline.n_blank' is deprecated; use 'pipeline.iterative_blanking.max_iter' / 'enabled'.")
    ib = pl.get('iterative_blanking')
    ib_dict = dict(ib) if isinstance(ib, dict) else {}
    if has_blank_hits:
        bh = pl.pop('blank_hits')
        if bh is None or bh is False:
            ib_dict.setdefault('enabled', False)
        elif isinstance(bh, dict):
            ib_dict.setdefault('enabled', True)
            if 'n_blank' in bh:
                ib_dict.setdefault('max_iter', int(bh['n_blank']))
            if 'padding' in bh:
                ib_dict.setdefault('padding', int(bh['padding']))
    if has_n_blank:
        nb = pl.pop('n_blank')
        nb_int = 1 if nb is None else int(nb)
        if not has_blank_hits:
            if nb_int <= 1:
                ib_dict.setdefault('enabled', False)
                ib_dict.setdefault('max_iter', 1)
            else:
                ib_dict.setdefault('enabled', True)
                ib_dict.setdefault('max_iter', nb_int)
    pl['iterative_blanking'] = ib_dict


def _nulls_to_auto(node: dict, spec: dict) -> None:
    """Replace null with 'auto' in fields that take 'auto' but not null (the input alias)."""
    for key, child in node_children(spec).items():
        if key not in node:
            continue
        if is_schema_node(child):
            if isinstance(node[key], dict):
                _nulls_to_auto(node[key], child)
        elif node[key] is None and 'auto' in field_types(child) and 'null' not in field_types(child):
            node[key] = AUTO


def migrate_config(raw: dict | None, warn: bool = True) -> dict:
    """Expand shorthands and migrate legacy keys into the canonical nested layout.

    Defaults are not filled in (see ``merge_config``). The input is not modified, and a
    canonical config is returned unchanged.

    Args:
        raw (dict): Partial or full config, in any accepted (current or legacy) form.
        warn (bool): Emit a DeprecationWarning for each legacy key (False for configs
            read back from hit databases, which cannot be edited).

    Returns:
        dict: New config dictionary in the canonical layout.
    """
    cfg = deepcopy(raw) if raw else {}
    warn_fn = _warn_deprecated if warn else _no_warn
    _migrate_top_level_sk_flag(cfg, warn_fn)
    _apply_shorthands(cfg)
    _apply_moves(cfg, LEGACY_MOVES, warn_fn)
    _migrate_poly_fit(cfg, warn_fn)
    _migrate_blank_hits(cfg, warn_fn)
    _apply_shorthands(cfg)
    sections = load_config_schema()['sections']
    for sec, spec in sections.items():
        if isinstance(cfg.get(sec), dict):
            _nulls_to_auto(cfg[sec], spec)
    return cfg


# Former name, kept for code that imported it
_normalize_config_input = migrate_config


def parse_set_values(items: list[str] | tuple[str, ...] | None) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings (dotted key, YAML value) into ``{key: value}``.

    Example: ``['preprocess.sk_flag.n_sigma_upper=8', 'dedoppler.plan=optimal']``.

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


def _find_keys(obj: Any, names: tuple[str, ...]) -> set[str]:
    """Names from ``names`` used with a non-null value anywhere in a nested dict/list."""
    found = set()
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in names and val is not None:
                found.add(key)
            found |= _find_keys(val, names)
    elif isinstance(obj, list):
        for val in obj:
            found |= _find_keys(val, names)
    return found


def _inactive_method_warnings(node: dict, default: dict, spec: dict, path: str, out: list[str]) -> None:
    """Warn about changed method blocks that the step's ``method`` does not select."""
    if not isinstance(node, dict):
        return
    methods = spec.get('methods', {})
    if methods:
        active = active_methods(node)
        for name in methods:
            if name not in active and name in node and node[name] != default.get(name):
                out.append(f"'{path}{name}' is changed but not used: '{path}method' is {node.get('method')!r}")
    for key, child in spec.get('fields', {}).items():
        if is_schema_node(child) and key in node:
            _inactive_method_warnings(node[key], (default or {}).get(key, {}), child, f"{path}{key}.", out)


def config_warnings(config: dict, schema: dict | None = None, defaults: dict | None = None) -> list[str]:
    """Settings in a canonical config that will have no effect (shown by check_config, logged by find_et).

    Args:
        config (dict): Canonical config (from ``merge_config``).
        schema (dict): Schema. ``None`` means ``load_config_schema()``.
        defaults (dict): Default config to compare with. ``None`` means ``DEFAULT_CONFIG``.

    Returns:
        list[str]: One message per ineffective setting (empty if there are none).
    """
    schema = schema or load_config_schema()
    defaults = DEFAULT_CONFIG if defaults is None else defaults
    out: list[str] = []
    for sec, spec in schema['sections'].items():
        _inactive_method_warnings(config.get(sec, {}), defaults.get(sec, {}), spec, f"{sec}.", out)

    pp = config.get('preprocess', {})
    dpp = defaults.get('preprocess', {})
    if 'normalize' in pp and not pp.get('normalize'):
        for key in ('sk_flag', 'bandpass', 'noise_model'):
            if key in pp and pp[key] != dpp.get(key):
                out.append(f"'preprocess.{key}' is set but only used when 'preprocess.normalize' is true")
        if pp.get('block_sk', {}).get('enabled'):
            out.append("'preprocess.block_sk' is enabled but needs 'preprocess.normalize: true'; it will be skipped")

    bp, dbp = pp.get('bandpass', {}), dpp.get('bandpass', {})
    if isinstance(bp, dict) and bp:
        method = bp.get('method')
        used_by = {   # bandpass option -> methods that use it (None: polynomial/constant level)
            'n_points': ('moving_average', 'moving_median'),
            'window_size': ('moving_average', 'moving_median'),
            'n_iter': ('moving_average',),
            'clip_sigma': ('moving_average',),
            'poly_order': ('poly', None),
        }
        for key, methods in used_by.items():
            if key in bp and bp[key] != dbp.get(key) and method not in methods:
                out.append(f"'preprocess.bandpass.{key}' is changed but not used by bandpass method {method!r}")

    be = pp.get('blank_edges', {})
    if isinstance(be, dict) and be.get('mode') == 'gulp' and not is_auto(be.get('nfpc')):
        out.append("'preprocess.blank_edges.nfpc' is not used when 'mode' is 'gulp'")

    scr = config.get('screening', {})
    if isinstance(scr, dict) and scr.get('enabled') and scr.get('rules'):
        rules = scr['rules']
        try:
            from .screening import load_rules
            loaded = [load_rules(r) for r in rules] if isinstance(rules, (list, tuple)) else [load_rules(rules)]
        except Exception:      # Unreadable rules are reported when screening runs
            loaded = []
        limits = _find_keys(loaded, ('blk_sk_limit', 'hit_sk_limit'))
        if 'blk_sk_limit' in limits and not (pp.get('block_sk') or {}).get('enabled'):
            out.append("screening rules use 'blk_sk_limit' but 'preprocess.block_sk' is disabled, "
                       "so that check is skipped")
        if 'hit_sk_limit' in limits and config.get('dedoppler', {}).get('kernel') != 'ddsk':
            out.append("screening rules use 'hit_sk_limit' but 'dedoppler.kernel' is not 'ddsk', "
                       "so that check is skipped")
    return out


# Named presets, as changes to DEFAULT_CONFIG (which is the 'standard' preset)
PRESET_CHANGES: dict[str, dict] = {
    'standard': {},
    # Multi-scan cadences: broadband flagging and the exact drift grid
    'cadence': {
        'preprocess': {'block_sk': {'enabled': True}},
        'dedoppler': {'plan': 'optimal'},
    },
    # GBT cadences: as 'cadence', plus seticore-style RFI screening rules
    'gbt': {
        'preprocess': {'block_sk': {'enabled': True}},
        'dedoppler': {'plan': 'optimal'},
        'screening': {'enabled': True, 'rules': 'gbt_seticore2', 'drop': False},
    },
    # Signals wider than a channel: boxcar trials up to 512 channels
    'wideband': {
        'pipeline': {'n_boxcar': 10},
    },
}


def merge_config(config: dict | None = None, validate: bool = True) -> dict:
    """Return a canonical pipeline config: ``DEFAULT_CONFIG`` overridden by ``config``.

    Expands shorthand forms (e.g. ``sk_flag: False``, ``blank_edges: 32``) and migrates
    legacy keys (emitting ``DeprecationWarning``). The input dict is not modified.

    Args:
        config (dict): Partial or full pipeline config.
        validate (bool): Validate the merged config against ``config_schema.yml``.

    Returns:
        dict: New, fully populated canonical config dictionary.
    """
    normalized = migrate_config(config or {})
    merged = _deep_merge(DEFAULT_CONFIG, normalized)
    if validate:
        validate_config(merged)
    return merged


def max_boxcar(config: dict) -> int:
    """Widest boxcar trial (channels) for a merged config.

    Args:
        config (dict): Pipeline config; reads ``pipeline.n_boxcar`` (missing or falsy
            means 1).

    Returns:
        int: Widest boxcar width in channels, ``2 ** (n_boxcar - 1)``.
    """
    n_boxcar = config.get('pipeline', {}).get('n_boxcar', 1) or 1
    return int(2 ** (int(n_boxcar) - 1))


def preset_config(name: str) -> dict:
    """Full config for a named preset (see PRESET_CHANGES).

    Args:
        name (str): Preset name, a key of PRESET_CHANGES (``'standard'``, ``'cadence'``,
            ``'gbt'``, ``'wideband'``).

    Returns:
        dict: New canonical config dictionary: DEFAULT_CONFIG with the preset's changes merged in.

    Raises:
        ValueError: If ``name`` is not a known preset.
    """
    if name not in PRESET_CHANGES:
        raise ValueError(f"Unknown preset '{name}'. Available presets: {sorted(PRESET_CHANGES)}")
    return _deep_merge(DEFAULT_CONFIG, PRESET_CHANGES[name])


# Full config for each named preset. 'standard' is DEFAULT_CONFIG.
CONFIG_PRESETS = {name: preset_config(name) for name in PRESET_CHANGES}


_OVERRIDE_PATHS = {
    'max_dd': ('dedoppler', 'max_dd'),
    'min_dd': ('dedoppler', 'min_dd'),
    'plan': ('dedoppler', 'plan'),
    'kernel': ('dedoppler', 'kernel'),
    'apply_smearing_corr': ('dedoppler', 'apply_smearing_corr'),
    'threshold': ('hitsearch', 'threshold'),
    'min_fdistance': ('hitsearch', 'min_fdistance'),
    'gulp_size': ('pipeline', 'gulp_size'),
    'n_overlap': ('pipeline', 'n_overlap'),
    'n_boxcar': ('pipeline', 'n_boxcar'),
    'merge_boxcar_trials': ('pipeline', 'merge_boxcar_trials'),
    'noise_model': ('preprocess', 'noise_model'),
}


def _apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply flat convenience overrides onto a canonical pipeline config dict."""
    for key, val in overrides.items():
        if val is None and key not in ('min_dd', 'min_fdistance', 'bandpass', 'screening'):
            continue
        if key == 'n_blank':
            if val is None:
                continue
            pl = cfg.setdefault('pipeline', {})
            ib = pl.setdefault('iterative_blanking', {'enabled': True, 'max_iter': 4, 'padding': 8})
            n_blank_int = int(val)
            if n_blank_int <= 1:
                ib['enabled'] = False
                ib['max_iter'] = 1
            else:
                ib['enabled'] = True
                ib['max_iter'] = n_blank_int
        elif key == 'bandpass':
            bp = cfg.setdefault('preprocess', {}).setdefault('bandpass', {})
            if isinstance(val, dict):
                bp.update(deepcopy(val))
            else:
                bp['method'] = val
        elif key == 'poly_fit':
            bp = cfg.setdefault('preprocess', {}).setdefault('bandpass', {})
            bp['poly_order'] = int(val)
            if val and 'bandpass' not in overrides:
                bp['method'] = 'poly'
        elif key == 'noise':
            cfg.setdefault('preprocess', {})['noise_model'] = val
        elif key == 'dc_spike':
            pp = cfg.setdefault('preprocess', {})
            if isinstance(val, dict):
                pp.setdefault('dc_spike', {}).update(deepcopy(val))
            else:
                pp.setdefault('dc_spike', {})['enabled'] = val
        elif key == 'sk_flag':
            pp = cfg.setdefault('preprocess', {})
            if isinstance(val, dict):
                pp.setdefault('sk_flag', {}).update(deepcopy(val))
            else:
                pp.setdefault('sk_flag', {})['enabled'] = bool(val)
        elif key in ('block_sk', 'blk_sk'):
            pp = cfg.setdefault('preprocess', {})
            if isinstance(val, dict):
                pp.setdefault('block_sk', {}).update(deepcopy(val))
            else:
                pp.setdefault('block_sk', {})['enabled'] = bool(val)
        elif key == 'blank_edges':
            pp = cfg.setdefault('preprocess', {})
            if isinstance(val, dict):
                be = deepcopy(val)
                if 'coarse_only' in be:
                    be.setdefault('mode', 'coarse' if be.pop('coarse_only') else 'gulp')
                pp.setdefault('blank_edges', {}).update(be)
            else:
                pp.setdefault('blank_edges', {})['n_chan'] = int(val) if val else 0
        elif key == 'screening':
            if val is None or val is False:
                cfg['screening'] = {'enabled': False, 'rules': None, 'telescope': AUTO,
                                    'drop': False, 'reject_nan': True}
            elif isinstance(val, str):
                cfg.setdefault('screening', {}).update({'enabled': True, 'rules': val, 'drop': False})
            elif isinstance(val, (list, tuple)):
                cfg.setdefault('screening', {}).update({'enabled': True, 'rules': list(val), 'drop': False})
            elif isinstance(val, dict):
                scr = deepcopy(val)
                if scr.get('rules') and 'enabled' not in scr:
                    scr['enabled'] = True
                cfg.setdefault('screening', {}).update(scr)
            else:
                raise ValueError(
                    f"screening override must be a rule name, list of names, dict, or None; "
                    f"got {type(val).__name__}"
                )
        elif key in _OVERRIDE_PATHS:
            section, leaf = _OVERRIDE_PATHS[key]
            cfg.setdefault(section, {})[leaf] = deepcopy(val)
        else:
            valid = sorted(
                list(_OVERRIDE_PATHS)
                + ['bandpass', 'poly_fit', 'noise', 'dc_spike', 'sk_flag',
                   'block_sk', 'blk_sk', 'blank_edges', 'n_blank', 'screening']
            )
            raise ValueError(f"Unknown config override '{key}'. Valid overrides: {valid}")
    return cfg


def default_config(preset: str = 'standard', **overrides) -> dict:
    """Return a ready-to-use canonical pipeline configuration dictionary from a named preset.

    Args:
        preset (str): Preset name: ``'standard'``, ``'cadence'``, ``'gbt'``, or ``'wideband'``.
        **overrides: Optional flat overrides such as ``max_dd``, ``min_dd``, ``threshold``,
            ``plan``, ``kernel``, ``apply_smearing_corr``, ``n_boxcar``, ``n_blank``,
            ``bandpass``, ``poly_fit``, ``noise_model``, ``dc_spike``, ``sk_flag``,
            ``block_sk``, ``blank_edges``, ``min_fdistance``, ``screening``.

    Returns:
        dict: Deep copy of the validated canonical pipeline config.
    """
    cfg = preset_config(preset)
    cfg = _apply_overrides(cfg, overrides)
    return merge_config(cfg)      # null overrides become 'auto'; validates


def load_config(filename: str | os.PathLike) -> dict:
    """Load a YAML config file.

    Args:
        filename (str or PathLike): Path to YAML configuration file.

    Returns:
        dict: Loaded configuration dictionary (empty dict for an empty YAML file).

    Raises:
        ValueError: If the YAML root is not a mapping.
    """
    with open(os.fspath(filename)) as fh:
        config = yaml.safe_load(fh)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Config file '{filename}' must contain a YAML mapping, got {type(config).__name__}")
    return config


def resolve_config(config: dict | str | os.PathLike | None = None, preset: str = 'standard',
                   set_values: dict[str, Any] | None = None, **overrides) -> dict:
    """Resolve a pipeline config from ``None``, a preset name, a YAML path, or a dict.

    Args:
        config (dict, str, PathLike, or None): Pipeline config dict, preset name, path to a
            YAML file, or ``None`` to use ``default_config(preset)``.
        preset (str): Preset used when ``config is None``.
        set_values (dict): Values to set by dotted path, applied after ``overrides``,
            e.g. ``{'preprocess.sk_flag.n_sigma_upper': 8}`` (see ``parse_set_values``
            for the ``--set KEY=VALUE`` command-line form).
        **overrides: Flat overrides applied on top of the resolved config (see
            default_config). ``None`` resets ``min_dd`` and ``min_fdistance`` to
            ``'auto'`` and clears ``bandpass`` and ``screening``; for the other
            overrides it keeps the configured value.

    Returns:
        dict: Resolved and validated canonical pipeline configuration dictionary.
    """
    if config is None:
        cfg = default_config(preset)
    elif isinstance(config, dict):
        cfg = migrate_config(config)
    elif isinstance(config, (str, os.PathLike)):
        s = os.fspath(config)
        if s in PRESET_CHANGES:
            cfg = default_config(s)
        elif os.path.exists(s):
            cfg = migrate_config(load_config(s))
        else:
            raise FileNotFoundError(
                f"Config '{s}' is neither a known preset {sorted(PRESET_CHANGES)} nor an existing YAML file."
            )
    else:
        raise TypeError(f"Expected dict, preset name, YAML path, or None; got {type(config).__name__}")

    if overrides:
        cfg = _apply_overrides(cfg, overrides)
    if set_values:
        # Migrate the set values on their own, so a legacy key (or a shorthand such as
        # 'preprocess.sk_flag=false') replaces the value already in the full config
        cfg = _deep_merge(cfg, migrate_config(apply_set_values({}, set_values)))
    return merge_config(cfg)
