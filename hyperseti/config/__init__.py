""" Pipeline configuration defaults, presets, schema validation, loading, and overrides

Every search option has one default, defined in ``DEFAULT_CONFIG`` and described exhaustively in
``hyperseti/config/config_schema.yml``. A user config only needs the keys it changes:
``merge_config()`` expands shorthands, migrates legacy keys (with ``DeprecationWarning``,
see ``migrate_config``), fills in defaults, and validates the result against the schema.
Values derived from the data or the file header are ``'auto'`` (null is accepted as an
input alias for them).

Import from ``hyperseti.config`` rather than from its modules:

* ``defaults``: ``DEFAULT_CONFIG`` and the presets
* ``schema``, ``validation``: the YAML schema, and checking a config against it
* ``migration``: older layouts and shorthands
* ``overrides``, ``resolve``: from a file, preset or dict plus overrides to a full config
* ``values``: reading ``'auto'`` and derived values
* ``checks``: options without effect, and missing files
"""
from __future__ import annotations

from .checks import config_warnings, check_config_files
from .defaults import DEFAULT_CONFIG, PRESET_CHANGES, preset_config, CONFIG_PRESETS
from .migration import Move, LEGACY_MOVES, V1_MOVES, OBSERVATION_KEYS, SHORTHANDS, v1_bandpass_to_v2, migrate_config
from .overrides import parse_set_values, apply_set_values, add_override_args, overrides_from_args
from .resolve import merge_config, default_config, load_config, resolve_config, on_off_configs
from .schema import (CONFIG_SCHEMA_PATH, load_config_schema, is_schema_node, node_children, field_types, method_key,
                     active_methods, schema_node, schema_defaults)
from .validation import validate_config
from .values import (AUTO, is_auto, none_if_auto, drift_plan, JETSUM_MAX_BOXCARS, boxcar_widths, max_boxcar,
                     lorentzian_widths, max_search_width, comb_blanking_active)

__all__ = [
    'AUTO', 'is_auto', 'none_if_auto', 'drift_plan', 'JETSUM_MAX_BOXCARS', 'boxcar_widths', 'max_boxcar',
    'lorentzian_widths', 'max_search_width', 'comb_blanking_active', 'CONFIG_SCHEMA_PATH', 'load_config_schema', 'is_schema_node',
    'node_children', 'field_types', 'method_key', 'active_methods', 'schema_node', 'schema_defaults',
    'DEFAULT_CONFIG', 'PRESET_CHANGES', 'preset_config', 'CONFIG_PRESETS', 'validate_config', 'Move',
    'LEGACY_MOVES', 'V1_MOVES', 'OBSERVATION_KEYS', 'SHORTHANDS', 'v1_bandpass_to_v2', 'migrate_config',
    'parse_set_values', 'apply_set_values', 'add_override_args', 'overrides_from_args', 'merge_config',
    'default_config', 'load_config', 'resolve_config', 'on_off_configs', 'config_warnings',
    'check_config_files',
]
