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
  estimation (``normalize.method: 'mad'``), and the bandpass is flattened with a robust
  moving median (``normalize.bandpass.method: 'moving_median'``). Without flattening, the PFB roll-off at
  coarse-channel edges produces hundreds of false hits per coarse channel (Voyager 1:
  ~450 at S/N >= 10). The moving median can remove broadband signals of similar width to
  its window, which does not matter for a narrowband search.
* the DC spike at the centre of each coarse channel is replaced when the channelisation is
  known (``enabled: 'auto'``), and silently skipped when it is not. 32 channels at each
  coarse-channel edge are preflagged.
* the jetsum kernel is used, so every hit carries a drift-path spectral kurtosis for RFI
  screening, with a detection threshold of S/N 20 and up to four passes of iterative
  blanking with 8 channels of padding.
* gulps overlap by enough channels for any signal within ``max_dd`` to lie wholly inside
  one gulp (``n_overlap: 'auto'``), and each hit is kept only by the gulp that owns the
  midpoint of its drift path, so no signal is lost or duplicated at gulp edges.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Callable
import warnings

import yaml

CONFIG_SCHEMA_PATH = Path(__file__).parent / 'config_schema.yml'
_SCHEMA_CACHE: dict | None = None

DEFAULT_CONFIG: dict = {
    'pipeline': {
        'gulp_size': 'auto',             # Channels per gulp, or 'auto'
        'n_overlap': 'auto',             # Gulp overlap in channels, or 'auto'
    },
    'observation': {
        'telescope': 'auto',             # 'auto': file header telescope_id
        'nfpc': 'auto',                  # 'auto': from the header or BL channelisations
    },
    'preprocess': {                      # Steps in the order they run
        'preflag': {
            'enabled': True,
            'edges': {
                'n_chan': 32,            # Channels flagged at each edge (0: none)
                'mode': 'coarse',        # 'coarse' or 'gulp'
            },
            'file': None,                # Flag file(s): bundled name or path (YAML / CSV)
            'ranges': [],                # Inline [{f_lo: MHz, f_hi: MHz, name: str}]
        },
        'dc_spike': {
            'enabled': 'auto',           # 'auto' / True / False
            'n_chan': 'auto',            # 'auto': measure leakage via signal_extent, or int >= 1
            'padding': 2,                # Extra channels on each side when n_chan is 'auto'
            'n_avg': 4,
            'dc_bin': 'auto',            # 'auto': nfpc // 2
        },
        'flagging': {
            'enabled': True,             # Channels excluded from the noise statistics
            'method': 'sk',              # A method name, or a list of them
            'padding': 1,                # Channels added each side of a flag
            'action': 'mask',
            'max_flag_frac': 0.6,        # Skip gulp / drop hits with flag_frac > this (None: disable)
            'sk': {
                'n_sigma_upper': 10.0,
                'n_sigma_lower': 10.0,
                'flag_upper': True,
                'flag_lower': True,
            },
            'iqrm': {
                'statistic': 'sk',       # Per-channel statistic: 'sk' or 'cv'
                'radius': 'auto',        # Largest lag in channels ('auto': n_chan // 10)
                'threshold': 3.0,        # Outlier threshold, Gaussian sigma (IQR / 1.349)
            },
            'sumthreshold': {
                'axes': 'frequency',     # 'frequency', 'time' or 'both'
                'threshold': 6.0,        # chi_1, robust sigma
                'rho': 1.5,              # chi_M = threshold / rho ** log2(M)
                'window_sizes': [1, 2, 4, 8, 16, 32],
                'window_size': 'auto',   # Bandpass window, channels ('auto': ceil(10000 / n_time))
                'max_frac_chan': 0.5,    # Flag a channel above this fraction of flagged samples
            },
        },
        'normalize': {
            'enabled': True,             # Convert to S/N units
            'method': 'mad',             # 'mad' or 'std'
            'bandpass': {
                'enabled': True,         # False: constant level
                'method': 'moving_median',
                'moving_median': {
                    'n_points': 10000,
                    'window_size': 'auto',   # 'auto': ceil(n_points / n_time)
                },
                'moving_average': {
                    'n_points': 10000,
                    'window_size': 'auto',
                    'n_iter': 3,             # Sigma-clipping passes
                    'clip_sigma': 5.0,
                },
                'poly': {
                    'order': 0,
                },
            },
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
        'kernel': 'jetsum',              # 'jetsum', 'ddsk' or 'dedoppler'
        'max_dd': 10.0,                  # Hz/s
        'min_dd': 'auto',                # Hz/s ('auto': -|max_dd|)
        'plan': 'auto',                  # 'auto', 'hybrid', 'stepped' or 'optimal'
        'apply_smearing_corr': True,     # Recover S/N lost to drift within a time sample
        'smearing_width': 'next',        # Channels summed for it: 'floor', 'nearest' or 'next' (not by 'jetsum')
        'jetsum': {                      # Used by kernel 'jetsum' only
            'smearing': 'exact',         # 'exact' or 'boxcar' (as smearing_width 'floor')
            'planner': 'estimate',       # 'estimate', 'measure' or 'patient'
            'lorentzian': {
                'enabled': False,        # Broadened drifting signals (bliss-broadened-signals bank)
                'widths': [1, 3, 8, 20, 50, 120],
                'width_tol': 0.03,
            },
        },
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': 'auto',         # Channels ('auto': 1.25 * channels spanned at max_dd)
        'merge_duplicates': True,
        'boxcar_search': {
            'enabled': False,            # Mostly superseded by apply_smearing_corr
            'n_trials': 10,              # Widths 2**0 .. 2**(n_trials - 1)
        },
        'burst_search': {
            'enabled': False,            # Second search, for tones on for part of the scan
            'cut': 2.2,                  # Noise sigma a time sample must exceed to count
            'flatten': 128,              # Channels per block for removing broadband pulses (0: off)
            'threshold': 'auto',         # Gaussian sigma ('auto': as rare in noise as hitsearch.threshold)
        },
        'iterative_blanking': {
            'enabled': True,
            'max_iter': 4,
            'padding': 8,
        },
        'comb_blanking': {
            'enabled': True,
            'min_cluster_hits': 4,
            'drift_tol_steps': 1,
            'padding': 3,
            'max_tooth_extent': 48,
            'max_blank_frac': 0.35,
            'sk_gate': 4.0,
            'z_mod_gate': 3.0,
            'max_pack_gap_hz': 5000.0,
            'min_pack_coherence': 0.4,
        },
    },
    'classification': {
        'enabled': True,
        'catalogs': 'satellites',        # Bundled name, YAML/CSV path, dict, list, or None
        'drift_tol': 0.05,               # Hz/s tolerance for component grouping
        'comb_gap_mhz': 1.0,             # Max gap (MHz) for cross-gulp comb stitching
        'sparse_gap_khz': 50.0,          # Max separation (kHz) for sparse multi-tone groups
        'spacing_tol_hz': 15.0,          # Spacing tolerance (Hz) for cross-gulp comb stitching
    },
    'screening': {
        'enabled': False,
        'rules': None,                   # Bundled name, YAML path, dict, or list
        'drop': False,
        'reject_nan': True,
    },
    'output': {
        'rest_frame': 'barycentric',     # 'barycentric', 'lsrk' or 'topocentric'
        'stamps': {
            'enabled': False,            # Also write <stem>.stamps.h5
            'padding': 40,
            'normalized': False,
        },
        'hit_database': {
            'overwrite_obs': True,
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


def drift_plan(config: dict) -> str:
    """The drift plan of a config, with ``'auto'`` resolved from the kernel.

    ``'auto'`` is ``'hybrid'`` for the ``jetsum`` kernel, which shares sums between the trials of that
    plan. The other kernels sum every trial separately, so they get ``'stepped'``, which has about
    half as many trials.

    Args:
        config (dict): Pipeline config; reads ``dedoppler.plan`` and ``dedoppler.kernel``.

    Returns:
        str: ``'hybrid'``, ``'stepped'`` or ``'optimal'``.
    """
    dd_conf = config.get('dedoppler', {})
    plan = dd_conf.get('plan')
    if not is_auto(plan):
        return plan
    return 'hybrid' if dd_conf.get('kernel') == 'jetsum' else 'stepped'


def load_config_schema() -> dict:
    """Load the canonical YAML configuration schema (cached)."""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        with open(CONFIG_SCHEMA_PATH) as fh:
            _SCHEMA_CACHE = yaml.safe_load(fh)
    return deepcopy(_SCHEMA_CACHE)


#: Most boxcar widths that jetsum can search in one pass (its widest is 1024 channels)
JETSUM_MAX_BOXCARS = 11


def is_schema_node(spec: dict) -> bool:
    """True if a schema entry is a nested node (a step with ``fields`` and/or ``methods``)."""
    return 'fields' in spec or 'methods' in spec


def node_children(spec: dict) -> dict:
    """All keys a schema node accepts: its ``fields`` followed by its ``methods`` blocks."""
    return {**spec.get('fields', {}), **spec.get('methods', {})}


def field_types(fspec: dict) -> list[str]:
    """The ``type`` of a schema field as a list."""
    return fspec['type'] if isinstance(fspec['type'], list) else [fspec['type']]


def method_key(node: dict) -> str:
    """Key that selects the method blocks of a step: ``method``, or ``kernel`` in ``dedoppler``."""
    return 'kernel' if isinstance(node, dict) and 'kernel' in node else 'method'


def active_methods(node: dict) -> list[str]:
    """Method blocks selected by a step's ``method`` (or ``kernel``) value, a name or a list of names."""
    method = node.get(method_key(node)) if isinstance(node, dict) else None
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
        if not math.isfinite(val):
            errors.append(f"'{fpath}' must be finite, got {val}")
            return
        if 'min' in fspec and val < fspec['min']:
            errors.append(f"'{fpath}' must be >= {fspec['min']}, got {val}")
        if 'max' in fspec and val > fspec['max']:
            errors.append(f"'{fpath}' must be <= {fspec['max']}, got {val}")
        if 'gt' in fspec and val <= fspec['gt']:
            errors.append(f"'{fpath}' must be > {fspec['gt']}, got {val}")
    elif isinstance(val, dict):
        if 'dict' not in types:
            errors.append(f"'{fpath}' must be {types}, got dict")
    elif isinstance(val, list):
        if 'list' not in types:
            errors.append(f"'{fpath}' must be {types}, got list")
        elif 'items' in fspec:
            for i, item in enumerate(val):
                _check_item(item, fspec['items'], f"{fpath}[{i}]", errors)
    else:
        errors.append(f"'{fpath}' has unsupported type {type(val).__name__}")


def _check_item(item: object, ispec: dict, ipath: str, errors: list[str]) -> None:
    """Validate one element of a list field against its ``items`` spec.

    ``ispec`` is a field spec (``type``, ``min``, ``gt``, ``allowed``); for mapping items
    it may also give ``keys`` (a field spec per key, with ``required: true`` for keys that
    must be present). Unknown keys are errors.
    """
    n_errors = len(errors)
    _check_field(item, ispec, ipath, errors)
    if len(errors) > n_errors or not isinstance(item, dict) or 'keys' not in ispec:
        return
    keys = ispec['keys']
    for key in item:
        if key not in keys:
            errors.append(f"Unknown key '{ipath}.{key}' (valid: {sorted(keys)})")
    for key, kspec in keys.items():
        if key in item:
            _check_field(item[key], kspec, f"{ipath}.{key}", errors)
        elif kspec.get('required', False):
            errors.append(f"'{ipath}' needs '{key}'")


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
        strict (bool): Ignored, kept so existing calls work; unknown keys are always errors.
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
    pf = pp.get('preflag', {}) if isinstance(pp.get('preflag'), dict) else {}
    ranges = pf.get('ranges')
    for i, rng in enumerate(ranges if isinstance(ranges, list) else []):
        if (isinstance(rng, dict) and _is_number(rng.get('f_lo')) and _is_number(rng.get('f_hi'))
                and rng['f_lo'] > rng['f_hi']):
            errors.append(f"'preprocess.preflag.ranges[{i}]' needs f_lo <= f_hi, "
                          f"got f_lo={rng['f_lo']}, f_hi={rng['f_hi']}")

    dd = config.get('dedoppler', {}) if isinstance(config.get('dedoppler'), dict) else {}
    max_dd = dd.get('max_dd')
    min_dd = dd.get('min_dd')
    if _is_number(max_dd) and is_auto(min_dd) and float(max_dd) < 0:
        errors.append(
            f"'dedoppler.max_dd' ({max_dd}) must be >= 0 when 'dedoppler.min_dd' is 'auto'"
        )
    if _is_number(max_dd) and _is_number(min_dd) and float(min_dd) > float(max_dd):
        errors.append(f"'dedoppler.min_dd' ({min_dd}) must be <= 'dedoppler.max_dd' ({max_dd})")

    hs = config.get('hitsearch', {}) if isinstance(config.get('hitsearch'), dict) else {}
    bs = hs.get('boxcar_search', {}) if isinstance(hs.get('boxcar_search'), dict) else {}
    js = dd.get('jetsum', {}) if isinstance(dd.get('jetsum'), dict) else {}
    ls = js.get('lorentzian', {}) if isinstance(js.get('lorentzian'), dict) else {}
    if (dd.get('kernel') == 'jetsum' and bs.get('enabled') is True and _is_int(bs.get('n_trials'))
            and bs['n_trials'] > JETSUM_MAX_BOXCARS):
        errors.append(f"'hitsearch.boxcar_search.n_trials' ({bs['n_trials']}) must be <= {JETSUM_MAX_BOXCARS} "
                      f"(boxcars of up to {2**(JETSUM_MAX_BOXCARS - 1)} channels) with 'dedoppler.kernel: jetsum'")
    if dd.get('kernel') == 'jetsum' and ls.get('enabled') is True and bs.get('enabled') is True:
        errors.append("'dedoppler.jetsum.lorentzian' and 'hitsearch.boxcar_search' cannot both be enabled")
    ls_widths = ls.get('widths')
    if isinstance(ls_widths, list):
        if len(ls_widths) == 0:
            errors.append("'dedoppler.jetsum.lorentzian.widths' must not be empty")
        elif all(_is_int(w) for w in ls_widths) and ls_widths != sorted(set(ls_widths)):
            errors.append("'dedoppler.jetsum.lorentzian.widths' must be strictly increasing positive integers")
    ls_tol = ls.get('width_tol')
    if _is_number(ls_tol) and float(ls_tol) >= 1.0:
        errors.append(f"'dedoppler.jetsum.lorentzian.width_tol' ({ls_tol}) must be < 1")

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
# migrate_config() turns any accepted input into the canonical (schema v2) layout:
#   1. custom migrations of hyperseti 1.x keys that need more than a move;
#   2. SHORTHANDS: expand compact values (``sk_flag: false``, ``normalize: true``) into mappings;
#   3. LEGACY_MOVES: hyperseti 1.x keys renamed or moved into the schema v1 layout;
#   4. schema v1 -> v2: OBSERVATION_KEYS, the sk_flag and bandpass restructures, V1_MOVES;
#   5. shorthands again (for moved values), input-only shorthands (``sk.n_sigma``), then
#      null -> 'auto' for fields that take 'auto'.
# Each legacy key gives one DeprecationWarning. Every pass is idempotent, so a canonical
# config passes through unchanged.

def _warn_deprecated(msg: str) -> None:
    warnings.warn(msg, DeprecationWarning, stacklevel=4)


def _no_warn(msg: str) -> None:
    pass


@dataclass(frozen=True)
class Move:
    """A renamed or relocated config key.

    The value at dotted path ``old`` is moved to ``new`` (converted by ``transform`` if
    given), with a DeprecationWarning. A value already present at ``new`` wins (for two
    mappings, key by key).
    """
    old: str
    new: str
    transform: Callable[[Any], Any] | None = None
    hint: str | None = None     # Replacement named in the warning (default: 'new')


# hyperseti 1.x keys -> schema v1 layout (the v1 -> v2 moves below then apply)
LEGACY_MOVES: tuple[Move, ...] = (
    Move('preprocess.bandpass_n_points', 'preprocess.bandpass.n_points',
         hint="'preprocess.normalize.bandpass.<method>.n_points'"),
    Move('preprocess.bandpass_window', 'preprocess.bandpass.window_size',
         hint="'preprocess.normalize.bandpass.<method>.window_size'"),
    Move('preprocess.noise', 'preprocess.noise_model', hint="'preprocess.normalize.method'"),
    Move('preprocess.blank_edges.coarse_only', 'preprocess.blank_edges.mode',
         transform=lambda co: 'coarse' if co else 'gulp', hint="'preprocess.preflag.edges.mode: coarse|gulp'"),
    Move('preprocess.blk_sk', 'preprocess.block_sk'),          # (block_sk is current)
    Move('hitsearch.merge_boxcar_trials', 'pipeline.merge_boxcar_trials', hint="'hitsearch.merge_duplicates'"),
)


def _n_boxcar_to_search(n_boxcar: Any) -> dict:
    """``pipeline.n_boxcar: N`` -> ``hitsearch.boxcar_search`` (enabled when N > 1)."""
    n = 1 if n_boxcar is None else int(n_boxcar)
    if n == 1:
        return {'enabled': False}
    return {'enabled': n > 1, 'n_trials': n}       # n < 1 stays invalid (n_trials min 1)


# Schema v1 (hyperseti 2.0.0 development) -> v2
V1_MOVES: tuple[Move, ...] = (
    Move('preprocess.noise_model', 'preprocess.normalize.method'),
    Move('preprocess.blank_edges', 'preprocess.preflag.edges'),
    Move('pipeline.n_boxcar', 'hitsearch.boxcar_search', transform=_n_boxcar_to_search,
         hint="'hitsearch.boxcar_search: {enabled, n_trials}'"),
    Move('pipeline.merge_boxcar_trials', 'hitsearch.merge_duplicates'),
    Move('pipeline.iterative_blanking', 'hitsearch.iterative_blanking'),
    Move('output.barycentric', 'output.rest_frame',
         transform=lambda b: 'barycentric' if b else 'topocentric',
         hint="'output.rest_frame: barycentric|topocentric'"),
)

# observation.<key> <- the schema v1 copies of it; set copies must agree
OBSERVATION_KEYS: dict[str, tuple[str, ...]] = {
    'nfpc': ('preprocess.dc_spike.nfpc', 'preprocess.blank_edges.nfpc'),
    'telescope': ('output.telescope', 'screening.telescope'),
}

# Bandpass methods whose blocks hold a moving window (n_points, window_size)
_MOVING_BANDPASS = ('moving_median', 'moving_average')


def _switch(val: Any) -> Any:
    """Value of ``enabled`` for a scalar shorthand: null is off, anything but a bool fails validation."""
    return False if val is None else val


def _expand_enable(coerce: Callable[[Any], Any] = _switch, imply: bool = True) -> Callable[[Any], Any]:
    """Shorthand for a step with ``enabled``: a scalar sets it.

    With ``imply``, a non-empty mapping without ``enabled`` enables the step.
    """
    def expand(val: Any) -> Any:
        if not isinstance(val, dict):
            return {'enabled': coerce(val)}
        if imply and val and 'enabled' not in val:
            return {**val, 'enabled': True}
        return val
    return expand


def _expand_normalize(val: Any) -> Any:
    """As ``_expand_enable()``, and a name selects the method (``normalize: std``)."""
    if isinstance(val, str):
        return {'enabled': True, 'method': val}
    return _expand_enable()(val)


def _expand_blank_edges(val: Any) -> Any:
    if isinstance(val, dict):
        return val
    if val is True:         # the default number of channels
        return {}
    return {'n_chan': 0} if (val is False or val is None) else {'n_chan': int(val)}


def _expand_blank_extrema(val: Any) -> Any:
    if not isinstance(val, dict):
        if val is False or val is None:
            return {'enabled': False, 'threshold': None}
        if val is True:     # not a threshold: validation asks for one if it is unset
            return {'enabled': True}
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


def _expand_classification(val: Any) -> Any:
    if isinstance(val, (str, list)):
        return {'enabled': True, 'catalogs': deepcopy(val)}
    return _expand_enable()(val)


def _expand_method_step(val: Any) -> Any:
    """A step with methods: a name (or list) selects it, a bool or null switches it."""
    if isinstance(val, (str, list)):
        return {'enabled': True, 'method': deepcopy(val)}
    if not isinstance(val, dict):
        return {'enabled': _switch(val)}
    if 'method' in val and val['method'] is None:       # method is never null: null = off
        val = {k: v for k, v in val.items() if k != 'method'}
        return {**val, 'enabled': False}
    if 'method' in val and 'enabled' not in val:
        return {**val, 'enabled': True}
    return val


# Dotted path -> function expanding a shorthand value into its canonical form. The
# hyperseti 1.x / schema v1 paths are expanded first, so their migrations see mappings.
SHORTHANDS: dict[str, Callable[[Any], Any]] = {
    # schema v1 paths
    'preprocess.sk_flag': _expand_enable(coerce=bool),
    'preprocess.bandpass': lambda v: v if isinstance(v, dict) else {'method': v},
    'preprocess.blank_edges': _expand_blank_edges,
    'pipeline.n_boxcar': lambda v: 1 if v is None else v,
    'pipeline.iterative_blanking': _expand_enable(coerce=bool),
    # canonical paths
    'preprocess.preflag': _expand_enable(),
    'preprocess.preflag.edges': _expand_blank_edges,
    'preprocess.dc_spike': _expand_enable(coerce=lambda v: v),     # keeps 'auto'
    'preprocess.flagging': _expand_method_step,
    'preprocess.normalize': _expand_normalize,
    'preprocess.normalize.bandpass': _expand_method_step,
    'preprocess.blank_extrema': _expand_blank_extrema,
    'preprocess.block_sk': _expand_enable(),
    'dedoppler.jetsum.lorentzian': _expand_enable(),
    'hitsearch.boxcar_search': _expand_enable(),
    'hitsearch.iterative_blanking': _expand_enable(),
    'hitsearch.comb_blanking': _expand_enable(),
    'classification': _expand_classification,
    'screening': _expand_screening,
    'output.stamps': _expand_enable(imply=False),        # stamp options alone do not enable it
}

# Steps that a mapping of any of their options enables. Setting one option by its dotted key
# does not: 'hitsearch.iterative_blanking.padding' must not switch blanking back on.
_ENABLED_BY_MAPPING = (
    'preprocess.sk_flag', 'pipeline.iterative_blanking', 'preprocess.preflag', 'preprocess.dc_spike',
    'preprocess.normalize', 'preprocess.block_sk', 'dedoppler.jetsum.lorentzian', 'hitsearch.boxcar_search',
    'hitsearch.iterative_blanking', 'hitsearch.comb_blanking', 'classification',
)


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


def _pop(cfg: dict, path: str) -> tuple[bool, Any]:
    """Remove the value at a dotted path: (found, value)."""
    parent, leaf = _parent(cfg, path)
    if parent is None or leaf not in parent:
        return False, None
    return True, parent.pop(leaf)


def _put(cfg: dict, path: str, val: Any) -> None:
    """Set a dotted path, keeping a value already there (for two mappings, key by key)."""
    target, leaf = _parent(cfg, path, create=True)
    if isinstance(val, dict) and isinstance(target.get(leaf), dict):
        target[leaf] = _deep_merge(val, target[leaf])
    else:
        target.setdefault(leaf, val)


def _apply_shorthands(cfg: dict, option_only: frozenset[str] = frozenset()) -> None:
    """Expand SHORTHANDS in place; mappings at the ``option_only`` paths do not imply ``enabled``."""
    for path, expand in SHORTHANDS.items():
        parent, leaf = _parent(cfg, path)
        if parent is None or leaf not in parent:
            continue
        if path in option_only and isinstance(parent[leaf], dict):
            continue
        parent[leaf] = expand(parent[leaf])


def _steps_set_by_option(set_values: dict[str, Any]) -> frozenset[str]:
    """Steps in _ENABLED_BY_MAPPING that ``set_values`` reaches only through dotted option keys."""
    def _set_whole(step: str) -> bool:
        return any(step == key or step.startswith(key + '.') for key in set_values)
    return frozenset(step for step in _ENABLED_BY_MAPPING if not _set_whole(step))


def _quiet_if_produced(warn: Callable[[str], None], produced: set[str], path: str) -> Callable[[str], None]:
    """``warn``, or a no-op if ``path`` (or a key under it) was written by an earlier migration.

    A hyperseti 1.x key moved into the schema v1 layout is moved again to v2; its user has
    already had one warning naming the final key.
    """
    if any(p == path or p.startswith(path + '.') for p in produced):
        return _no_warn
    return warn


def _apply_moves(cfg: dict, moves: tuple[Move, ...], warn: Callable[[str], None],
                 produced: set[str] | None = None) -> None:
    """Apply ``moves`` in order; paths they write are added to ``produced`` (if given)."""
    for move in moves:
        found, val = _pop(cfg, move.old)
        if not found:
            continue
        _quiet_if_produced(warn, produced or set(), move.old)(
            f"'{move.old}' is deprecated; use {move.hint or repr(move.new)}.")
        _put(cfg, move.new, move.transform(val) if move.transform is not None else val)
        if produced is not None:
            produced.add(move.new)


def _migrate_top_level_sk_flag(cfg: dict, warn: Callable[[str], None]) -> None:
    """Top-level ``sk_flag`` section -> ``preprocess.sk_flag`` (merged with any existing one)."""
    legacy_sk = cfg.pop('sk_flag', None)
    if legacy_sk is None:
        return
    warn("Top-level 'sk_flag' section is deprecated; use 'preprocess.flagging'.")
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
    """``preprocess.poly_fit`` -> v1 ``bandpass.poly_order``, selecting ``method: poly`` if > 0 and unset."""
    pp = cfg.get('preprocess')
    if not isinstance(pp, dict) or 'poly_fit' not in pp:
        return
    warn("'preprocess.poly_fit' is deprecated; use 'preprocess.normalize.bandpass: {method: poly, poly: {order: N}}'.")
    pf = pp.pop('poly_fit')
    bp, _ = _parent(cfg, 'preprocess.bandpass.poly_order', create=True)
    bp.setdefault('poly_order', pf)
    if pf and 'method' not in bp:
        bp['method'] = 'poly'


def _migrate_blank_hits(cfg: dict, warn: Callable[[str], None]) -> None:
    """``pipeline.blank_hits`` / ``pipeline.n_blank`` -> v1 ``pipeline.iterative_blanking``."""
    pl = cfg.get('pipeline')
    if not isinstance(pl, dict):
        return
    has_n_blank = 'n_blank' in pl
    has_blank_hits = 'blank_hits' in pl
    if not (has_n_blank or has_blank_hits):
        return
    if has_blank_hits:
        warn("'pipeline.blank_hits' is deprecated; use 'hitsearch.iterative_blanking'.")
    if has_n_blank:
        warn("'pipeline.n_blank' is deprecated; use 'hitsearch.iterative_blanking.max_iter' / 'enabled'.")
    ib = pl.get('iterative_blanking')
    ib_dict = dict(ib) if isinstance(ib, dict) else {}
    blank_hits = pl.pop('blank_hits', None)
    n_blank = pl.pop('n_blank', None)
    if has_blank_hits and not blank_hits and not isinstance(blank_hits, dict):
        ib_dict.setdefault('enabled', False)
    else:
        options = blank_hits if isinstance(blank_hits, dict) else {}
        # blank_hits.n_blank took precedence over pipeline.n_blank
        if 'n_blank' in options:
            n_blank, has_n_blank = options['n_blank'], True
        if has_n_blank:
            max_iter = 1 if n_blank is None else int(n_blank)
            # blank_hits asked for blanking, so there n_blank only sets the number of passes
            ib_dict.setdefault('enabled', has_blank_hits or max_iter > 1)
            ib_dict.setdefault('max_iter', max_iter)
        elif has_blank_hits:
            ib_dict.setdefault('enabled', True)
        if 'padding' in options:
            ib_dict.setdefault('padding', int(options['padding']))
    pl['iterative_blanking'] = ib_dict


def _migrate_observation(cfg: dict, warn: Callable[[str], None]) -> None:
    """v1 copies of nfpc / telescope -> ``observation``; set copies must agree.

    Raises:
        ValueError: If two copies (or a copy and ``observation``) set different values.
    """
    for key, paths in OBSERVATION_KEYS.items():
        found: dict[str, Any] = {}
        for path in paths:
            ok, val = _pop(cfg, path)
            if not ok:
                continue
            warn(f"'{path}' is deprecated; use 'observation.{key}'.")
            if val is not None and not is_auto(val):
                found[path] = val
        if not found:
            continue
        current = (cfg.get('observation') or {}).get(key)
        if current is not None and not is_auto(current):
            found[f'observation.{key}'] = current
        if len({str(v) for v in found.values()}) > 1:
            listing = ', '.join(f"{p}={v!r}" for p, v in found.items())
            raise ValueError(f"Conflicting values for 'observation.{key}': {listing}")
        _parent(cfg, f'observation.{key}', create=True)[0][key] = next(iter(found.values()))


def _migrate_v1_sk_flag(cfg: dict, warn: Callable[[str], None], produced: set[str]) -> None:
    """v1 ``preprocess.sk_flag`` -> ``preprocess.flagging`` with the ``sk`` method block."""
    found, sk = _pop(cfg, 'preprocess.sk_flag')
    if not found:
        return
    _quiet_if_produced(warn, produced, 'preprocess.sk_flag')("'preprocess.sk_flag' is deprecated; use 'preprocess.flagging' (method 'sk', "
         "thresholds in 'preprocess.flagging.sk', pad_mask is 'padding').")
    sk = sk if isinstance(sk, dict) else {'enabled': bool(sk)}
    flagging: dict[str, Any] = {}
    if 'enabled' in sk:
        flagging['enabled'] = bool(sk['enabled'])
    if 'pad_mask' in sk:
        flagging['padding'] = 1 if sk['pad_mask'] else 0
    block = {k: sk[k] for k in ('n_sigma_upper', 'n_sigma_lower', 'flag_upper', 'flag_lower') if k in sk}
    if sk.get('n_sigma') is not None:      # overrode both bounds in v1
        block['n_sigma_upper'] = block['n_sigma_lower'] = sk['n_sigma']
    if block:
        flagging['sk'] = block
    _put(cfg, 'preprocess.flagging', flagging)


def v1_bandpass_to_v2(bp: dict, current_method: str | None = None) -> dict:
    """Convert a schema v1 ``preprocess.bandpass`` mapping to ``normalize.bandpass``.

    ``method: null`` becomes ``enabled: false``, or ``method: poly`` when ``poly_order``
    is above 0 (v1 fitted a polynomial then). Window options go to the block of the
    moving method in use (``bp['method']``, else ``current_method``, else the default),
    ``n_iter`` / ``clip_sigma`` to ``moving_average`` and ``poly_order`` to ``poly.order``.

    Args:
        bp (dict): v1 bandpass mapping (a subset of method, n_points, window_size,
            poly_order, n_iter, clip_sigma).
        current_method (str): Bandpass method of the config the result is merged into.

    Returns:
        dict: Partial ``preprocess.normalize.bandpass`` mapping.
    """
    out: dict[str, Any] = {}
    if 'method' in bp:
        if bp['method'] is None:
            if int(bp.get('poly_order') or 0) > 0:
                out.update(enabled=True, method='poly')
            else:
                out['enabled'] = False
        else:
            out.update(enabled=True, method=bp['method'])
    method = out.get('method') or current_method
    moving = method if method in _MOVING_BANDPASS else DEFAULT_CONFIG['preprocess']['normalize']['bandpass']['method']
    for key in ('n_points', 'window_size'):
        if key in bp:
            out.setdefault(moving, {})[key] = bp[key]
    for key in ('n_iter', 'clip_sigma'):
        if key in bp:
            out.setdefault('moving_average', {})[key] = bp[key]
    if 'poly_order' in bp:
        out['poly'] = {'order': bp['poly_order']}
    return out


def _migrate_v1_bandpass(cfg: dict, warn: Callable[[str], None], produced: set[str]) -> None:
    """v1 ``preprocess.bandpass`` -> ``preprocess.normalize.bandpass`` (one block per method)."""
    found, bp = _pop(cfg, 'preprocess.bandpass')
    if not found:
        return
    _quiet_if_produced(warn, produced, 'preprocess.bandpass')("'preprocess.bandpass' is deprecated; use 'preprocess.normalize.bandpass' (options go in a "
         "block named after the method, e.g. 'moving_median: {n_points: 10000}'; method null is 'enabled: false').")
    bp = bp if isinstance(bp, dict) else {'method': bp}
    _put(cfg, 'preprocess.normalize.bandpass', v1_bandpass_to_v2(bp))


def _expand_sk_n_sigma(cfg: dict) -> None:
    """Input-only shorthand ``flagging.sk.n_sigma`` sets both SK thresholds."""
    found, n_sigma = _pop(cfg, 'preprocess.flagging.sk.n_sigma')
    if found and n_sigma is not None:
        sk = cfg['preprocess']['flagging']['sk']
        sk['n_sigma_upper'] = sk['n_sigma_lower'] = n_sigma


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


def migrate_config(raw: dict | None, warn: bool = True, option_only: frozenset[str] = frozenset()) -> dict:
    """Expand shorthands and migrate legacy keys into the canonical (schema v2) layout.

    Accepts hyperseti 1.x keys and the schema v1 layout of 2.0.0 development builds as
    well as the current layout. Defaults are not filled in (see ``merge_config``). The
    input is not modified, and a canonical config is returned unchanged.

    Args:
        raw (dict): Partial or full config, in any accepted (current or legacy) form.
        warn (bool): Emit a DeprecationWarning for each legacy key (False for configs
            read back from hit databases, which cannot be edited).
        option_only (frozenset of str): Paths of steps for which a mapping without
            ``enabled`` leaves the step on or off as it was, instead of enabling it (used
            for single options set by dotted key).

    Returns:
        dict: New config dictionary in the canonical layout.

    Raises:
        ValueError: If legacy copies of ``observation.nfpc`` or ``observation.telescope``
            disagree, or a key that must hold a mapping holds something else.
    """
    cfg = deepcopy(raw) if raw else {}
    warn_fn = _warn_deprecated if warn else _no_warn
    # hyperseti 1.x -> schema v1; 'produced' collects the paths these steps write, so
    # moving them on to v2 does not warn a second time
    produced: set[str] = set()
    v1_paths = ['preprocess.sk_flag', 'preprocess.bandpass', *(m.old for m in V1_MOVES)]
    written = {path for path in v1_paths if _pop(deepcopy(cfg), path)[0]}    # keys the user wrote
    if 'sk_flag' in cfg:
        produced.add('preprocess.sk_flag')
    _migrate_top_level_sk_flag(cfg, warn_fn)
    _apply_shorthands(cfg, option_only)
    _apply_moves(cfg, LEGACY_MOVES, warn_fn, produced)
    if isinstance(cfg.get('preprocess'), dict) and 'poly_fit' in cfg['preprocess']:
        produced.add('preprocess.bandpass.poly_order')
    _migrate_poly_fit(cfg, warn_fn)
    if isinstance(cfg.get('pipeline'), dict) and ({'n_blank', 'blank_hits'} & set(cfg['pipeline'])):
        produced.add('pipeline.iterative_blanking')
    _migrate_blank_hits(cfg, warn_fn)
    _apply_shorthands(cfg, option_only)
    produced = {p for p in produced if not any(p == w or p.startswith(w + '.') for w in written)}
    # schema v1 -> v2
    _migrate_observation(cfg, warn_fn)
    _migrate_v1_sk_flag(cfg, warn_fn, produced)
    _migrate_v1_bandpass(cfg, warn_fn, produced)
    _apply_moves(cfg, V1_MOVES, warn_fn, produced)
    _apply_shorthands(cfg, option_only)
    _expand_sk_n_sigma(cfg)
    sections = load_config_schema()['sections']
    for sec, spec in sections.items():
        if isinstance(cfg.get(sec), dict):
            _nulls_to_auto(cfg[sec], spec)
    for sec in list(cfg):       # sections emptied by the moves (e.g. 'pipeline: {n_boxcar: 4}')
        if cfg[sec] == {} and isinstance(raw, dict) and raw.get(sec):
            del cfg[sec]
    return cfg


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
    parser.add_argument("--plan", choices=["hybrid", "stepped", "optimal"], default=None,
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
                out.append(f"'{path}{name}' is changed but not used: "
                           f"'{path}{method_key(node)}' is {node.get(method_key(node))!r}")
    for key, child in spec.get('fields', {}).items():
        if is_schema_node(child) and key in node:
            _inactive_method_warnings(node[key], (default or {}).get(key, {}), child, f"{path}{key}.", out)


def _disabled_step_warnings(node: dict, default: dict, spec: dict, path: str, out: list[str]) -> None:
    """Warn about changed options of steps switched off with ``enabled: false``."""
    if not isinstance(node, dict):
        return
    if node.get('enabled') is False:
        changed = [k for k in node if k != 'enabled' and node[k] != default.get(k)]
        if path == 'hitsearch.iterative_blanking.' and node.get('max_iter') == 1:
            changed.remove('max_iter')      # one pass means no blanking (n_blank=1 sets both)
        if changed:
            out.append(f"'{path.rstrip('.')}' is disabled, so {', '.join(repr(k) for k in changed)} "
                       f"{'has' if len(changed) == 1 else 'have'} no effect")
        return
    for key, child in node_children(spec).items():
        if is_schema_node(child) and key in node:
            _disabled_step_warnings(node[key], (default or {}).get(key, {}), child, f"{path}{key}.", out)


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
    norm = pp.get('normalize', {})
    if isinstance(norm, dict) and norm.get('enabled') is False:
        if pp.get('flagging', {}) != dpp.get('flagging', {}) and pp.get('flagging', {}).get('enabled'):
            out.append("'preprocess.flagging' is set but only used when 'preprocess.normalize.enabled' is true")
        if pp.get('block_sk', {}).get('enabled'):
            out.append("'preprocess.block_sk' is enabled but needs 'preprocess.normalize.enabled: true'; "
                       "it will be skipped")
    for sec, spec in schema['sections'].items():
        _disabled_step_warnings(config.get(sec, {}), defaults.get(sec, {}), spec, f"{sec}.", out)

    fl = pp.get('flagging', {})
    if isinstance(fl, dict) and fl.get('enabled') and (not isinstance(norm, dict) or norm.get('enabled')):
        methods = active_methods(fl)
        if {'sk', 'iqrm'} <= set(methods) and (fl.get('iqrm') or {}).get('statistic', 'sk') == 'sk':
            out.append("'preprocess.flagging' runs both 'sk' and 'iqrm' on SK: two thresholds on the same "
                       "statistic, mostly redundant (try iqrm.statistic: cv, or one of them)")
        if 'sumthreshold' in methods and (fl.get('sumthreshold') or {}).get('axes', 'frequency') != 'frequency':
            out.append("'preprocess.flagging.sumthreshold.axes' sums along time, which also flags channels "
                       "crossed by slowly drifting signals (their flag_frac rises); 'frequency' does not")

    dd, ddd = config.get('dedoppler', {}), defaults.get('dedoppler', {})
    if (dd.get('kernel') == 'jetsum' and not dd.get('apply_smearing_corr')
            and (dd.get('jetsum') or {}).get('smearing') != ddd.get('jetsum', {}).get('smearing')):
        out.append("'dedoppler.jetsum.smearing' is changed but only used when 'dedoppler.apply_smearing_corr' is true")

    hs = config.get('hitsearch', {})
    ib, cb = hs.get('iterative_blanking') or {}, hs.get('comb_blanking') or {}
    if (cb.get('enabled') and cb != defaults.get('hitsearch', {}).get('comb_blanking')
            and not (ib.get('enabled') and ib.get('max_iter', 1) > 1)):
        out.append("'hitsearch.comb_blanking' is changed but only used when "
                   "'hitsearch.iterative_blanking' is enabled with max_iter above 1")

    scr = config.get('screening', {})
    if isinstance(scr, dict) and scr.get('enabled') and scr.get('rules'):
        from .screening import load_rules
        try:
            loaded = load_rules(scr['rules'])
        except (OSError, ValueError, TypeError, yaml.YAMLError):    # reported by check_config_files
            loaded = []
        limits = _find_keys(loaded, ('blk_sk_limit', 'hit_sk_limit'))
        if 'blk_sk_limit' in limits and not (pp.get('block_sk') or {}).get('enabled'):
            out.append("screening rules use 'blk_sk_limit' but 'preprocess.block_sk' is disabled, "
                       "so that check is skipped")
        if 'hit_sk_limit' in limits and config.get('dedoppler', {}).get('kernel') not in ('ddsk', 'jetsum'):
            out.append("screening rules use 'hit_sk_limit' but 'dedoppler.kernel' is not 'ddsk' or 'jetsum', "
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
        'hitsearch': {'boxcar_search': {'enabled': True, 'n_trials': 10}},
    },
}


def merge_config(config: dict | None = None, validate: bool = True) -> dict:
    """Return a canonical pipeline config: ``DEFAULT_CONFIG`` overridden by ``config``.

    Expands shorthand forms (e.g. ``normalize: false``, ``bandpass: poly``) and migrates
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


def boxcar_widths(config: dict) -> list[int]:
    """Boxcar trial widths (channels) for a canonical config.

    Args:
        config (dict): Pipeline config; reads ``hitsearch.boxcar_search``.

    Returns:
        list[int]: ``[1]`` when the boxcar search is off, else ``[1, 2, 4, ...,
        2 ** (n_trials - 1)]``.
    """
    bs = config.get('hitsearch', {}).get('boxcar_search', {}) or {}
    n_trials = int(bs.get('n_trials', 1) or 1) if bs.get('enabled') else 1
    return [2 ** ii for ii in range(n_trials)]


def max_boxcar(config: dict) -> int:
    """Widest boxcar trial (channels) for a canonical config (see ``boxcar_widths``)."""
    return boxcar_widths(config)[-1]


def lorentzian_widths(config: dict) -> list[int] | None:
    """Lorentzian template FWHM widths (channels) when ``dedoppler.jetsum.lorentzian`` is active, else None.

    Args:
        config (dict): Pipeline config; reads ``dedoppler.kernel`` and ``dedoppler.jetsum.lorentzian``.

    Returns:
        list[int] | None: Width list when ``dedoppler.kernel == 'jetsum'`` and Lorentzian search is enabled,
        else ``None``.
    """
    dd = config.get('dedoppler', {}) or {}
    if dd.get('kernel') != 'jetsum':
        return None
    ls = (dd.get('jetsum', {}) or {}).get('lorentzian', {}) or {}
    if not ls.get('enabled'):
        return None
    return [int(w) for w in ls.get('widths', [1, 3, 8, 20, 50, 120])]


def max_search_width(config: dict) -> int:
    """Effective widest intrinsic filter width (channels) for gulp overlap and injection spacing.

    Returns ``max_boxcar(config)`` for boxcar searches, or ``4 * max(lorentzian_widths)`` when
    the Lorentzian bank is active (covering >95% of a Lorentzian profile's energy).
    """
    lw = lorentzian_widths(config)
    if lw is not None:
        return max(max_boxcar(config), 4 * max(lw))
    return max_boxcar(config)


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


def default_config(preset: str = 'standard', **overrides) -> dict:
    """Return a ready-to-use canonical pipeline configuration dictionary from a named preset.

    Args:
        preset (str): Preset name: ``'standard'``, ``'cadence'``, ``'gbt'``, or ``'wideband'``.
        **overrides: Optional flat overrides such as ``max_dd``, ``min_dd``, ``threshold``,
            ``plan``, ``kernel``, ``apply_smearing_corr``, ``n_boxcar``, ``n_blank``,
            ``bandpass``, ``poly_fit``, ``noise_model``, ``dc_spike``, ``sk_flag``,
            ``block_sk``, ``blank_edges``, ``min_fdistance``, ``rest_frame``, ``stamps``,
            ``screening``. Shorthand forms work as in a config file (``sk_flag=False``,
            ``n_boxcar=4``); for any other option use ``resolve_config(set_values=...)``.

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
            e.g. ``{'preprocess.flagging.sk.n_sigma_upper': 8}`` (see ``parse_set_values``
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
        cfg = _deep_merge(cfg, migrate_config(apply_set_values({}, set_values),
                                              option_only=_steps_set_by_option(set_values)))
    return merge_config(cfg)


# Config overrides that are also arguments of find_et(), which resolves them against the data
_FIND_ET_ARGUMENTS = ('gulp_size', 'n_overlap')


def _split_config_overrides(kwargs: dict) -> tuple[dict, dict]:
    """Split find_et keyword arguments into (config overrides, everything else)."""
    names = {*_OVERRIDE_PATHS, *_SHORTHAND_OVERRIDES, 'bandpass', 'poly_fit', 'screening'}
    names -= set(_FIND_ET_ARGUMENTS)
    overrides = {k: v for k, v in kwargs.items() if k in names}
    return overrides, {k: v for k, v in kwargs.items() if k not in names}


def on_off_configs(pipeline_config: dict | str | os.PathLike | None, off_threshold: float | None,
                   find_et_kwargs: dict) -> tuple[dict, dict, dict]:
    """Configs for the ON and OFF scans of a cadence search.

    Config overrides and ``set_values`` in ``find_et_kwargs`` are applied here, before the
    OFF threshold. Left in the keyword arguments they would be applied again by ``find_et``
    to every scan, and a ``threshold`` override would replace ``off_threshold``.

    Args:
        pipeline_config (dict, str, PathLike, or None): As for ``resolve_config``; ``None``
            is the ``'cadence'`` preset.
        off_threshold (float): S/N threshold for OFF scans. ``None`` means the ON threshold.
        find_et_kwargs (dict): Keyword arguments given for ``find_et`` (not modified).

    Returns:
        tuple[dict, dict, dict]: ``(on_config, off_config, remaining_kwargs)``: two
        independent canonical configs, and the keyword arguments still to pass to ``find_et``.

    Raises:
        ValueError: If the resulting config is invalid.
    """
    overrides, remaining = _split_config_overrides(find_et_kwargs)
    set_values = remaining.pop('set_values', None)
    on_config = resolve_config(resolve_config(pipeline_config, preset='cadence'),
                               set_values=set_values, **overrides)
    off_config = resolve_config(on_config, threshold=off_threshold)
    return on_config, off_config, remaining


def check_config_files(config: dict) -> None:
    """Check the files and names a config refers to, so mistakes show up before a search.

    Loads the preflag file(s) and ranges, carrier catalogs and screening rules of the steps
    that are enabled, and looks up ``observation.telescope``.

    Args:
        config (dict): Canonical config (from ``merge_config`` or ``resolve_config``).

    Raises:
        ValueError: If a file cannot be found or read, its content is invalid, or the
            telescope is unknown. The message lists every problem.
    """
    from .classify import load_catalog
    from .preflag import preflag_ranges
    from .screening import check_telescope, load_rules

    def _check_catalogs(catalogs: Any) -> None:
        for catalog in load_catalog(catalogs):
            check_telescope(catalog.get('telescope'))

    preflag = config.get('preprocess', {}).get('preflag', {})
    classification = config.get('classification', {})
    screening = config.get('screening', {})
    checks: list[tuple[str, Callable[[Any], Any], Any]] = [
        ('observation.telescope', check_telescope,
         none_if_auto(config.get('observation', {}).get('telescope'))),
    ]
    if preflag.get('enabled'):
        checks.append(('preprocess.preflag', preflag_ranges, preflag))
    if classification.get('enabled'):
        checks.append(('classification.catalogs', _check_catalogs, classification.get('catalogs')))
    if screening.get('enabled') and screening.get('rules'):
        checks.append(('screening.rules', load_rules, screening['rules']))

    errors = []
    for key, check, value in checks:
        try:
            check(value)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, yaml.YAMLError) as exc:
            detail = '; '.join(line.strip() for line in str(exc).splitlines())
            errors.append(f"'{key}': {detail}")
    if errors:
        raise ValueError("Invalid hyperseti config:\n  - " + "\n  - ".join(errors))
