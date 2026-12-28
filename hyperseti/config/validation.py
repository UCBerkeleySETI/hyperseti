"""Validation of a config against the schema."""
from __future__ import annotations

import math

from .schema import field_types, is_schema_node, load_config_schema, node_children
from .values import AUTO, JETSUM_MAX_BOXCARS, is_auto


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
