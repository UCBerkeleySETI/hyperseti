from __future__ import annotations

from copy import deepcopy
import os
import yaml


from ..config import PRESET_CHANGES, merge_config, preset_config

# Full config for each named preset. 'standard' is hyperseti.config.DEFAULT_CONFIG.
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
            override is not a rule name, dict or None.
    """
    if preset not in CONFIG_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available presets: {sorted(CONFIG_PRESETS)}")
    cfg = deepcopy(CONFIG_PRESETS[preset])
    return _apply_overrides(cfg, overrides)


def load_config(filename: str | os.PathLike) -> dict:
    """Load a YAML config file.

    Args:
        filename (str or PathLike): Path to YAML configuration file.

    Returns:
        dict: Loaded configuration dictionary.
    """
    with open(os.fspath(filename)) as fh:
        config = yaml.safe_load(fh)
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

    if overrides:
        # _apply_overrides decides per key whether None clears the value or is skipped
        cfg = _apply_overrides(cfg, overrides)
    return merge_config(cfg)
