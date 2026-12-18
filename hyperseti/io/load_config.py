from __future__ import annotations

from copy import deepcopy
import os
import yaml


CONFIG_PRESETS = {
    'standard': {
        'preprocess': {
            'dc_spike': True,
            'sk_flag': True,
            'normalize': True,
            'bandpass': 'moving_average',
            'blank_edges': {'n_chan': 32},
        },
        'dedoppler': {
            'kernel': 'ddsk',
            'max_dd': 10.0,
            'min_dd': None,
            'apply_smearing_corr': True,
            'plan': 'stepped',
        },
        'hitsearch': {
            'threshold': 20.0,
            'min_fdistance': None,
        },
        'pipeline': {
            'n_boxcar': 1,
            'merge_boxcar_trials': True,
            'blank_hits': {'n_blank': 4, 'padding': 16},
        },
    },
    'cadence': {
        'preprocess': {
            'dc_spike': True,
            'sk_flag': True,
            'normalize': True,
            'bandpass': 'moving_average',
            'blk_sk': True,
            'blank_edges': {'n_chan': 32},
        },
        'dedoppler': {
            'kernel': 'ddsk',
            'max_dd': 10.0,
            'min_dd': None,
            'apply_smearing_corr': True,
            'plan': 'optimal',
        },
        'hitsearch': {
            'threshold': 20.0,
            'min_fdistance': None,
        },
        'pipeline': {
            'n_boxcar': 1,
            'merge_boxcar_trials': True,
            'blank_hits': {'n_blank': 4, 'padding': 16},
        },
    },
    'gbt': {
        'preprocess': {
            'dc_spike': True,
            'sk_flag': True,
            'normalize': True,
            'bandpass': 'moving_average',
            'blk_sk': True,
            'blank_edges': {'n_chan': 32},
        },
        'dedoppler': {
            'kernel': 'ddsk',
            'max_dd': 10.0,
            'min_dd': None,
            'apply_smearing_corr': True,
            'plan': 'optimal',
        },
        'hitsearch': {
            'threshold': 20.0,
            'min_fdistance': None,
        },
        'pipeline': {
            'n_boxcar': 1,
            'merge_boxcar_trials': True,
            'blank_hits': {'n_blank': 4, 'padding': 16},
        },
        'screening': {
            'rules': 'gbt_seticore2',
            'drop': False,
        },
    },
    'wideband': {
        'preprocess': {
            'dc_spike': True,
            'sk_flag': True,
            'normalize': True,
            'bandpass': 'moving_average',
            'blank_edges': {'n_chan': 32},
        },
        'dedoppler': {
            'kernel': 'ddsk',
            'max_dd': 10.0,
            'min_dd': None,
            'apply_smearing_corr': False,
            'plan': 'stepped',
        },
        'hitsearch': {
            'threshold': 20.0,
            'min_fdistance': None,
        },
        'pipeline': {
            'n_boxcar': 10,
            'merge_boxcar_trials': True,
            'blank_hits': {'n_blank': 4, 'padding': 16},
        },
    },
}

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
            if int(val) <= 1:
                pl['n_blank'] = 1
                pl.pop('blank_hits', None)
            else:
                bh = pl.get('blank_hits')
                pad = bh.get('padding', 16) if isinstance(bh, dict) else 16
                pl['blank_hits'] = {'n_blank': int(val), 'padding': pad}
        elif key == 'screening':
            if val is None:
                cfg.pop('screening', None)
            elif isinstance(val, str):
                cfg['screening'] = {'rules': val, 'drop': False}
            elif isinstance(val, dict):
                cfg['screening'] = deepcopy(val)
            else:
                raise ValueError(f"screening override must be a rule name, dict, or None; got {type(val).__name__}")
        elif key in _OVERRIDE_PATHS:
            section, leaf = _OVERRIDE_PATHS[key]
            cfg.setdefault(section, {})[leaf] = deepcopy(val)
        else:
            valid = sorted(list(_OVERRIDE_PATHS) + ['n_blank', 'screening'])
            raise ValueError(f"Unknown config override '{key}'. Valid overrides: {valid}")
    return cfg


def default_config(preset: str = 'standard', **overrides) -> dict:
    """Return a ready-to-use pipeline configuration dictionary from a named preset.

    Args:
        preset (str): Preset name: ``'standard'`` (moving-average bandpass, DC-spike
            removal, SK flagging, DDSK dedoppler with smearing correction and stepped
            plan), ``'cadence'`` (``plan='optimal'`` and ``blk_sk=True`` for multi-scan
            cadences), ``'gbt'`` (adds ``gbt_seticore2`` screening rules), or
            ``'wideband'`` (disables smearing correction and enables ``n_boxcar=10``).
        **overrides: Optional flat overrides such as ``max_dd``, ``min_dd``, ``threshold``,
            ``plan``, ``kernel``, ``apply_smearing_corr``, ``n_boxcar``, ``n_blank``,
            ``bandpass``, ``poly_fit``, ``dc_spike``, ``sk_flag``, ``blk_sk``,
            ``blank_edges``, ``min_fdistance``, ``screening``.

    Returns:
        dict: Deep copy of the resolved pipeline config.
    """
    if preset not in CONFIG_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available presets: {sorted(CONFIG_PRESETS)}")
    cfg = deepcopy(CONFIG_PRESETS[preset])
    return _apply_overrides(cfg, overrides)


def load_config(filename: str) -> dict:
    """Load a YAML config file.

    Args:
        filename (str): Path to YAML configuration file.

    Returns:
        dict: Loaded configuration dictionary.
    """
    with open(os.fspath(filename)) as fh:
        config = yaml.safe_load(fh)
    return config


def resolve_config(config=None, preset: str = 'standard', **overrides) -> dict:
    """Resolve a pipeline config from ``None``, a preset name, a YAML path, or a dict.

    Args:
        config (dict, str, PathLike, or None): Pipeline config dict, preset name
            (``'standard'``, ``'cadence'``, ``'gbt'``, ``'wideband'``), path to a
            YAML file, or ``None`` to use ``default_config(preset)``.
        preset (str): Preset used when ``config is None``.
        **overrides: Flat overrides applied on top of the resolved config.

    Returns:
        dict: Resolved pipeline configuration dictionary.
    """
    if config is None:
        cfg = default_config(preset)
    elif isinstance(config, dict):
        cfg = deepcopy(config)
    elif isinstance(config, (str, os.PathLike)):
        s = os.fspath(config)
        if s in CONFIG_PRESETS:
            cfg = default_config(s)
        elif os.path.exists(s):
            cfg = load_config(s)
        else:
            raise FileNotFoundError(
                f"Config '{s}' is neither a known preset {sorted(CONFIG_PRESETS)} nor an existing YAML file."
            )
    else:
        raise TypeError(f"Expected dict, preset name, YAML path, or None; got {type(config).__name__}")

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    if clean_overrides:
        cfg = _apply_overrides(cfg, clean_overrides)
    return cfg
