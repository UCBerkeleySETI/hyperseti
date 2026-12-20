""" Pipeline configuration defaults, presets, schema validation, loading, and overrides

Every search option has one default, defined here and described exhaustively in
``hyperseti/config_schema.yml``. A user config only needs the keys it changes:
``merge_config()`` expands shorthands, migrates legacy keys (with ``DeprecationWarning``),
fills in defaults, and validates the result against the schema.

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
import os
from pathlib import Path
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
            'nfpc': None,
            'dc_bin': None,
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
            'window_size': None,         # Overrides n_points when set
            'poly_order': 0,             # Polynomial degree when method is 'poly'
            'n_iter': 3,                 # Sigma-clipping passes (moving_average)
            'clip_sigma': 5.0,           # Residual clipping sigma (moving_average)
        },
        'noise_model': 'mad',            # 'mad' or 'std'
        'blank_edges': {
            'n_chan': 32,                # Channels to blank at each edge (0 disables)
            'mode': 'coarse',            # 'coarse' or 'gulp'
            'nfpc': None,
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
        'min_dd': None,                  # Hz/s (default -|max_dd|)
        'apply_smearing_corr': True,     # Recover S/N lost to drift within a time sample
        'plan': 'stepped',               # 'stepped' or 'optimal'
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': None,           # Channels (None: channels spanned at max_dd)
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
        'telescope': None,
        'drop': False,
        'reject_nan': True,
    },
    'output': {
        'barycentric': True,
        'telescope': None,
        'stamps': {
            'padding': 40,
            'normalized': False,
        },
    },
}


def load_config_schema() -> dict:
    """Load the canonical YAML configuration schema (cached)."""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        with open(CONFIG_SCHEMA_PATH) as fh:
            _SCHEMA_CACHE = yaml.safe_load(fh)
    return deepcopy(_SCHEMA_CACHE)


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_node(node: dict, spec: dict, path: str, errors: list[str]) -> None:
    """Recursively validate a mapping ``node`` against schema ``spec``."""
    fields = spec['fields']
    for key in node:
        if key not in fields:
            errors.append(f"Unknown config key '{path}{key}' (valid: {sorted(fields)})")

    for key, fspec in fields.items():
        if key not in node:
            continue
        val = node[key]
        fpath = f"{path}{key}"
        if 'fields' in fspec:
            if not isinstance(val, dict):
                errors.append(f"'{fpath}' must be a mapping, got {type(val).__name__}")
                continue
            _validate_node(val, fspec, f"{fpath}.", errors)
            continue

        types = fspec['type'] if isinstance(fspec['type'], list) else [fspec['type']]
        if val is None:
            if 'null' not in types:
                errors.append(f"'{fpath}' cannot be null")
            continue

        if 'allowed' in fspec and val not in fspec['allowed']:
            # Check exact type for booleans vs ints (True == 1 in Python)
            if not any((type(val) is type(a) and val == a) for a in fspec['allowed']):
                errors.append(f"'{fpath}' must be one of {fspec['allowed']}, got {val!r}")
                continue

        if isinstance(val, str):
            if 'str' not in types:
                errors.append(f"'{fpath}' must be {types}, got str ({val!r})")
                continue
            if 'allowed_str' in fspec and val not in fspec['allowed_str']:
                errors.append(f"'{fpath}' string value must be one of {fspec['allowed_str']}, got {val!r}")
                continue
        elif isinstance(val, bool):
            if 'bool' not in types:
                errors.append(f"'{fpath}' must be {types}, got bool ({val!r})")
                continue
        elif isinstance(val, int):
            if 'int' not in types and 'number' not in types:
                errors.append(f"'{fpath}' must be {types}, got int ({val!r})")
                continue
            if 'min' in fspec and val < fspec['min']:
                errors.append(f"'{fpath}' must be >= {fspec['min']}, got {val}")
            if 'gt' in fspec and val <= fspec['gt']:
                errors.append(f"'{fpath}' must be > {fspec['gt']}, got {val}")
        elif isinstance(val, float):
            if 'number' not in types:
                errors.append(f"'{fpath}' must be {types}, got float ({val!r})")
                continue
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


def validate_config(config: dict, strict: bool = True) -> dict:
    """Validate a canonical pipeline config dict against ``config_schema.yml``.

    Args:
        config (dict): Canonical configuration dictionary (typically from ``merge_config``).
        strict (bool): Unused placeholder retained for API clarity; unknown keys always error.

    Returns:
        dict: The validated config dictionary (unchanged).

    Raises:
        ValueError: If any section, key, type, allowed value, bound, or cross-field
            constraint fails validation.
    """
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping, got {type(config).__name__}")

    schema = load_config_schema()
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
    if _is_number(max_dd) and min_dd is None and float(max_dd) < 0:
        errors.append(
            f"'dedoppler.max_dd' ({max_dd}) must be >= 0 when 'dedoppler.min_dd' is null"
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


def _warn_deprecated(msg: str) -> None:
    warnings.warn(msg, DeprecationWarning, stacklevel=3)


def _normalize_config_input(raw: dict) -> dict:
    """Expand shorthands and migrate legacy config keys into the canonical nested schema."""
    cfg = deepcopy(raw) if raw else {}

    # Top-level legacy sk_flag section -> preprocess.sk_flag
    legacy_sk = cfg.pop('sk_flag', None)
    if legacy_sk is not None:
        _warn_deprecated("Top-level 'sk_flag' section is deprecated; use 'preprocess.sk_flag'.")
        pp = cfg.setdefault('preprocess', {})
        existing = pp.get('sk_flag')
        if existing is None:
            pp['sk_flag'] = deepcopy(legacy_sk)
        elif existing is True and isinstance(legacy_sk, dict):
            pp['sk_flag'] = {'enabled': True, **deepcopy(legacy_sk)}
        elif isinstance(existing, dict) and isinstance(legacy_sk, dict):
            pp['sk_flag'] = {**deepcopy(legacy_sk), **existing}

    # preprocess section
    if isinstance(cfg.get('preprocess'), dict):
        pp = cfg['preprocess']

        # dc_spike shorthand
        if 'dc_spike' in pp:
            if not isinstance(pp['dc_spike'], dict):
                pp['dc_spike'] = {'enabled': pp['dc_spike']}
            elif pp['dc_spike'] and 'enabled' not in pp['dc_spike']:
                pp['dc_spike']['enabled'] = True

        # sk_flag shorthand
        if 'sk_flag' in pp:
            if not isinstance(pp['sk_flag'], dict):
                pp['sk_flag'] = {'enabled': bool(pp['sk_flag'])}
            elif pp['sk_flag'] and 'enabled' not in pp['sk_flag']:
                pp['sk_flag']['enabled'] = True

        # bandpass shorthand and legacy flat keys
        legacy_bp_keys = ('bandpass_n_points', 'bandpass_window', 'poly_fit')
        has_legacy_bp = any(k in pp for k in legacy_bp_keys)
        if 'bandpass' in pp and not isinstance(pp['bandpass'], dict):
            pp['bandpass'] = {'method': pp['bandpass']}
        if has_legacy_bp:
            bp = pp.setdefault('bandpass', {})
            if 'bandpass_n_points' in pp:
                _warn_deprecated("'preprocess.bandpass_n_points' is deprecated; use 'preprocess.bandpass.n_points'.")
                bp.setdefault('n_points', pp.pop('bandpass_n_points'))
            if 'bandpass_window' in pp:
                _warn_deprecated("'preprocess.bandpass_window' is deprecated; use 'preprocess.bandpass.window_size'.")
                bp.setdefault('window_size', pp.pop('bandpass_window'))
            if 'poly_fit' in pp:
                _warn_deprecated("'preprocess.poly_fit' is deprecated; use 'preprocess.bandpass.poly_order'.")
                pf = pp.pop('poly_fit')
                bp.setdefault('poly_order', pf)
                if pf and 'method' not in bp:
                    bp['method'] = 'poly'

        # noise -> noise_model
        if 'noise' in pp:
            _warn_deprecated("'preprocess.noise' is deprecated; use 'preprocess.noise_model'.")
            nm = pp.pop('noise')
            pp.setdefault('noise_model', nm)

        # blank_edges shorthand and coarse_only alias
        if 'blank_edges' in pp:
            be = pp['blank_edges']
            if isinstance(be, dict):
                if 'coarse_only' in be:
                    _warn_deprecated("'preprocess.blank_edges.coarse_only' is deprecated; use 'mode: coarse|gulp'.")
                    co = be.pop('coarse_only')
                    be.setdefault('mode', 'coarse' if co else 'gulp')
            elif be is False or be is None:
                pp['blank_edges'] = {'n_chan': 0}
            else:
                pp['blank_edges'] = {'n_chan': int(be)}

        # blank_extrema shorthand
        if 'blank_extrema' in pp:
            if not isinstance(pp['blank_extrema'], dict):
                bx = pp['blank_extrema']
                if bx is False or bx is None:
                    pp['blank_extrema'] = {'enabled': False, 'threshold': None}
                else:
                    pp['blank_extrema'] = {'enabled': True, 'threshold': float(bx)}
            elif pp['blank_extrema'].get('threshold') is not None and 'enabled' not in pp['blank_extrema']:
                pp['blank_extrema']['enabled'] = True

        # blk_sk -> block_sk and shorthand
        if 'blk_sk' in pp:
            _warn_deprecated("'preprocess.blk_sk' is deprecated; use 'preprocess.block_sk'.")
            bsk = pp.pop('blk_sk')
            pp.setdefault('block_sk', bsk)
        if 'block_sk' in pp:
            if not isinstance(pp['block_sk'], dict):
                pp['block_sk'] = {'enabled': bool(pp['block_sk'])}
            elif pp['block_sk'] and 'enabled' not in pp['block_sk']:
                pp['block_sk']['enabled'] = True

    # hitsearch stale merge_boxcar_trials
    if isinstance(cfg.get('hitsearch'), dict) and 'merge_boxcar_trials' in cfg['hitsearch']:
        _warn_deprecated("'hitsearch.merge_boxcar_trials' is deprecated; use 'pipeline.merge_boxcar_trials'.")
        mv = cfg['hitsearch'].pop('merge_boxcar_trials')
        cfg.setdefault('pipeline', {}).setdefault('merge_boxcar_trials', mv)

    # pipeline section
    if isinstance(cfg.get('pipeline'), dict):
        pl = cfg['pipeline']
        if pl.get('n_boxcar') is None and 'n_boxcar' in pl:
            pl['n_boxcar'] = 1

        # blank_hits / n_blank -> iterative_blanking
        has_n_blank = 'n_blank' in pl
        has_blank_hits = 'blank_hits' in pl
        if has_n_blank or has_blank_hits:
            if has_blank_hits:
                _warn_deprecated("'pipeline.blank_hits' is deprecated; use 'pipeline.iterative_blanking'.")
            if has_n_blank:
                _warn_deprecated("'pipeline.n_blank' is deprecated; use 'pipeline.iterative_blanking.max_iter' / 'enabled'.")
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
        elif 'iterative_blanking' in pl and not isinstance(pl['iterative_blanking'], dict):
            pl['iterative_blanking'] = {'enabled': bool(pl['iterative_blanking'])}

    # screening shorthand / auto-enable when rules provided without enabled
    if 'screening' in cfg:
        scr = cfg['screening']
        if scr is None or scr is False:
            cfg['screening'] = {'enabled': False, 'rules': None}
        elif isinstance(scr, (str, list)):
            cfg['screening'] = {'enabled': True, 'rules': deepcopy(scr)}
        elif isinstance(scr, dict):
            if scr.get('rules') and 'enabled' not in scr:
                scr['enabled'] = True

    return cfg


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
    normalized = _normalize_config_input(config or {})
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
                cfg['screening'] = {'enabled': False, 'rules': None, 'telescope': None,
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
    validate_config(cfg)
    return cfg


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
                   **overrides) -> dict:
    """Resolve a pipeline config from ``None``, a preset name, a YAML path, or a dict.

    Args:
        config (dict, str, PathLike, or None): Pipeline config dict, preset name, path to a
            YAML file, or ``None`` to use ``default_config(preset)``.
        preset (str): Preset used when ``config is None``.
        **overrides: Flat overrides applied on top of the resolved config (see
            default_config). ``None`` clears the setting for ``min_dd``,
            ``min_fdistance``, ``bandpass`` and ``screening``; for the other overrides it
            keeps the configured value.

    Returns:
        dict: Resolved and validated canonical pipeline configuration dictionary.
    """
    if config is None:
        cfg = default_config(preset)
    elif isinstance(config, dict):
        cfg = _normalize_config_input(config)
    elif isinstance(config, (str, os.PathLike)):
        s = os.fspath(config)
        if s in PRESET_CHANGES:
            cfg = default_config(s)
        elif os.path.exists(s):
            cfg = _normalize_config_input(load_config(s))
        else:
            raise FileNotFoundError(
                f"Config '{s}' is neither a known preset {sorted(PRESET_CHANGES)} nor an existing YAML file."
            )
    else:
        raise TypeError(f"Expected dict, preset name, YAML path, or None; got {type(config).__name__}")

    if overrides:
        cfg = _apply_overrides(cfg, overrides)
    return merge_config(cfg)
