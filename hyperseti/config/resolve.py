"""Building the full config of a search from a file, preset or dict, with overrides."""
from __future__ import annotations

import os
from typing import Any

import yaml

from .defaults import DEFAULT_CONFIG, PRESET_CHANGES, _deep_merge, preset_config
from .migration import migrate_config, _steps_set_by_option
from .overrides import _apply_overrides, apply_set_values, _split_config_overrides
from .validation import validate_config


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
