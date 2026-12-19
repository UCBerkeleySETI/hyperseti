""" Pipeline configuration defaults, presets, loading, and overrides

Every search option has one default, defined here. A user config only needs the keys it
changes: merge_config() fills in the rest. To turn a default-on step off, set it to False
(e.g. ``{'preprocess': {'sk_flag': False}}``).

The defaults aim to give a calibrated, low-false-positive narrowband search on Breakthrough
Listen-style filterbank data without tuning:

* normalisation to S/N is on, with spectral kurtosis flagging of the statistics, and the
  bandpass is flattened with a robust moving average. Without flattening, the PFB roll-off
  at coarse-channel edges produces hundreds of false hits per coarse channel (Voyager 1:
  ~450 at S/N >= 10). The moving average can remove broadband signals of similar width to
  its window, which does not matter for a narrowband search.
* the DC spike at the centre of each coarse channel is replaced when the channelisation is
  known (``'auto'``), and silently skipped when it is not. 32 channels at each coarse-channel
  edge are blanked.
* the DDSK kernel is used, so every hit carries a drift-path spectral kurtosis for RFI
  screening, with a detection threshold of S/N 20 and four passes of hit blanking.
* gulps overlap by enough channels for any signal within ``max_dd`` to lie wholly inside
  one gulp (``n_overlap: 'auto'``), and each hit is kept only by the gulp that owns the
  midpoint of its drift path, so no signal is lost or duplicated at gulp edges.
"""
from __future__ import annotations

from copy import deepcopy
import os

import yaml

DEFAULT_CONFIG = {
    'preprocess': {
        'dc_spike': 'auto',              # True / False / 'auto' (only when nfpc is known), or dict of options
        'sk_flag': True,                 # SK flagging of channels excluded from noise statistics
        'normalize': True,               # Convert to S/N units
        'bandpass': 'moving_average',    # None / 'poly' / 'moving_average'
        'bandpass_n_points': 10000,
        'bandpass_window': None,
        'poly_fit': 0,                   # Polynomial degree when bandpass is 'poly'
        'noise': 'std',                  # 'std' or 'mad'
        'blank_edges': {'n_chan': 32},   # Channels to blank at each coarse-channel edge (int or dict)
        'blank_extrema': False,          # Blank samples brighter than this S/N
        'blk_sk': False,                 # Block SK / broadband detection columns
    },
    'sk_flag': {},                       # Options for kurtosis.sk_flag
    'dedoppler': {
        'kernel': 'ddsk',                # 'dedoppler' or 'ddsk'
        'max_dd': 10.0,                  # Hz/s
        'min_dd': None,                  # Hz/s (default -max_dd)
        'apply_smearing_corr': True,     # Recover S/N lost to drift within a time sample
        'plan': 'stepped',               # 'stepped' or 'optimal'
    },
    'hitsearch': {
        'threshold': 20.0,
        'min_fdistance': None,           # None: channels spanned at max_dd
    },
    'pipeline': {
        'n_boxcar': 1,                   # Boxcar trials of width 2**0 .. 2**(n_boxcar - 1)
        'n_blank': 1,                    # Iterative blanking passes
        'merge_boxcar_trials': True,
        'blank_hits': {'n_blank': 4, 'padding': 16},   # Iterative hit blanking, or None
        'n_overlap': 'auto',             # Gulp overlap in channels, or 'auto'
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a deep copy of base with override merged in, recursing into nested dicts."""
    out = deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


# Named presets, as changes to DEFAULT_CONFIG (which is the 'standard' preset)
PRESET_CHANGES = {
    'standard': {},
    # Multi-scan cadences: broadband flagging and the exact drift grid
    'cadence': {
        'preprocess': {'blk_sk': True},
        'dedoppler': {'plan': 'optimal'},
    },
    # GBT cadences: as 'cadence', plus seticore-style RFI screening rules
    'gbt': {
        'preprocess': {'blk_sk': True},
        'dedoppler': {'plan': 'optimal'},
        'screening': {'rules': 'gbt_seticore2', 'drop': False},
    },
    # Signals wider than a channel: boxcar trials up to 512 channels
    'wideband': {
        'pipeline': {'n_boxcar': 10},
    },
}


def merge_config(config: dict | None = None) -> dict:
    """Return a full pipeline config: DEFAULT_CONFIG overridden by config.

    A config that sets ``preprocess.poly_fit > 0`` without naming a bandpass method keeps
    its polynomial bandpass (older configs selected it that way). The input is not modified.

    Args:
        config (dict): Partial pipeline config. Nested dicts are merged key by key; any
            other value (including False or None) replaces the default. None or ``{}``
            gives DEFAULT_CONFIG.

    Returns:
        dict: New, fully populated config dictionary.
    """
    config = config or {}
    merged = _deep_merge(DEFAULT_CONFIG, config)
    pp_user = config.get('preprocess', {}) or {}
    if pp_user.get('poly_fit', 0) and 'bandpass' not in pp_user:
        merged['preprocess']['bandpass'] = 'poly'
    pl_user = config.get('pipeline', {}) or {}
    if 'n_blank' in pl_user and 'blank_hits' not in pl_user:
        n_blank_val = pl_user['n_blank']
        n_blank_int = 1 if n_blank_val is None else int(n_blank_val)
        if n_blank_int <= 1:
            merged['pipeline']['blank_hits'] = None
        else:
            bh = merged['pipeline'].get('blank_hits')
            pad = bh.get('padding', 16) if isinstance(bh, dict) else 16
            merged['pipeline']['blank_hits'] = {'n_blank': n_blank_int, 'padding': pad}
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
        dict: New config dictionary: DEFAULT_CONFIG with the preset's changes merged in.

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
    'n_boxcar': ('pipeline', 'n_boxcar'),
    'merge_boxcar_trials': ('pipeline', 'merge_boxcar_trials'),
    'bandpass': ('preprocess', 'bandpass'),
    'poly_fit': ('preprocess', 'poly_fit'),
    'dc_spike': ('preprocess', 'dc_spike'),
    'sk_flag': ('preprocess', 'sk_flag'),
    'blk_sk': ('preprocess', 'blk_sk'),
    'blank_edges': ('preprocess', 'blank_edges'),
}


def _apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply flat convenience overrides onto a pipeline config dict."""
    for key, val in overrides.items():
        if val is None and key not in ('min_dd', 'min_fdistance', 'bandpass', 'screening'):
            continue
        if key == 'n_blank':
            if val is None:
                continue
            pl = cfg.setdefault('pipeline', {})
            n_blank_int = int(val)
            if n_blank_int <= 1:
                pl['n_blank'] = 1
                pl['blank_hits'] = None
            else:
                bh = pl.get('blank_hits')
                pad = bh.get('padding', 16) if isinstance(bh, dict) else 16
                pl['n_blank'] = n_blank_int
                pl['blank_hits'] = {'n_blank': n_blank_int, 'padding': pad}
        elif key == 'screening':
            if val is None:
                cfg.pop('screening', None)
            elif isinstance(val, str):
                cfg['screening'] = {'rules': val, 'drop': False}
            elif isinstance(val, (list, tuple)):
                cfg['screening'] = {'rules': list(val), 'drop': False}
            elif isinstance(val, dict):
                cfg['screening'] = deepcopy(val)
            else:
                raise ValueError(
                    f"screening override must be a rule name, list of names, dict, or None; "
                    f"got {type(val).__name__}"
                )
        elif key in _OVERRIDE_PATHS:
            section, leaf = _OVERRIDE_PATHS[key]
            cfg.setdefault(section, {})[leaf] = deepcopy(val)
        else:
            valid = sorted(list(_OVERRIDE_PATHS) + ['n_blank', 'screening'])
            raise ValueError(f"Unknown config override '{key}'. Valid overrides: {valid}")
    if overrides.get('poly_fit') and 'bandpass' not in overrides:
        cfg.setdefault('preprocess', {})['bandpass'] = 'poly'
    return cfg


def default_config(preset: str = 'standard', **overrides) -> dict:
    """Return a ready-to-use pipeline configuration dictionary from a named preset.

    Args:
        preset (str): Preset name: ``'standard'`` (hyperseti.config.DEFAULT_CONFIG:
            moving-average bandpass, DC-spike removal, SK flagging, DDSK dedoppler with
            smearing correction and stepped plan), ``'cadence'`` (``plan='optimal'`` and
            ``blk_sk=True`` for multi-scan cadences), ``'gbt'`` (adds ``gbt_seticore2``
            screening rules), or ``'wideband'`` (boxcar trials, ``n_boxcar=10``).
        **overrides: Optional flat overrides such as ``max_dd``, ``min_dd``, ``threshold``,
            ``plan``, ``kernel``, ``apply_smearing_corr``, ``n_boxcar``, ``n_blank``,
            ``bandpass``, ``poly_fit``, ``dc_spike``, ``sk_flag``, ``blk_sk``,
            ``blank_edges``, ``min_fdistance``, ``screening``.

    Returns:
        dict: Deep copy of the resolved pipeline config.

    Raises:
        ValueError: If ``preset`` or an override name is unknown, or a ``screening``
            override is not a rule name, list of names, dict or None.
    """
    cfg = preset_config(preset)
    return _apply_overrides(cfg, overrides)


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
        config (dict, str, PathLike, or None): Pipeline config dict, preset name
            (``'standard'``, ``'cadence'``, ``'gbt'``, ``'wideband'``), path to a
            YAML file, or ``None`` to use ``default_config(preset)``.
        preset (str): Preset used when ``config is None``.
        **overrides: Flat overrides applied on top of the resolved config (see
            default_config). ``None`` clears the setting for ``min_dd``,
            ``min_fdistance``, ``bandpass`` and ``screening`` (screening off); for the
            other overrides it means "keep the configured value".

    Returns:
        dict: Resolved pipeline configuration dictionary, with any keys the config
        leaves out filled from DEFAULT_CONFIG (merge_config).

    Raises:
        FileNotFoundError: If ``config`` is a string that is neither a preset name nor
            an existing file.
        TypeError: If ``config`` is of any other type.
        ValueError: If ``preset`` or an override name is unknown.
    """
    if config is None:
        cfg = default_config(preset)
    elif isinstance(config, dict):
        # Keys the dict leaves out take the defaults (merge_config below)
        cfg = deepcopy(config)
    elif isinstance(config, (str, os.PathLike)):
        s = os.fspath(config)
        if s in PRESET_CHANGES:
            cfg = default_config(s)
        elif os.path.exists(s):
            cfg = load_config(s)
        else:
            raise FileNotFoundError(
                f"Config '{s}' is neither a known preset {sorted(PRESET_CHANGES)} nor an existing YAML file."
            )
    else:
        raise TypeError(f"Expected dict, preset name, YAML path, or None; got {type(config).__name__}")

    if overrides:
        # _apply_overrides decides per key whether None clears the value or is skipped
        cfg = _apply_overrides(cfg, overrides)
    return merge_config(cfg)
