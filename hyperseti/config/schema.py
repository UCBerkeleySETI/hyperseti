"""The config schema (``config_schema.yml``): loading it and looking up its sections, steps and fields."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

CONFIG_SCHEMA_PATH = Path(__file__).parent / 'config_schema.yml'
_SCHEMA_CACHE: dict | None = None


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
