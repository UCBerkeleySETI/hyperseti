"""Checks beyond the schema: options without effect, and files or names that do not exist."""
from __future__ import annotations

from typing import Any, Callable

import yaml

from .defaults import DEFAULT_CONFIG
from .schema import active_methods, is_schema_node, load_config_schema, method_key, node_children
from .values import none_if_auto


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
    elif isinstance(norm, dict):
        bp = norm.get('bandpass') or {}
        if (norm.get('noise_cap') != dpp.get('normalize', {}).get('noise_cap')
                and (norm.get('method', 'mad') != 'mad'
                     or not bp.get('enabled', True)
                     or bp.get('method') not in ('moving_median', 'moving_average'))):
            out.append("'preprocess.normalize.noise_cap' is changed but only used when "
                       "'preprocess.normalize.method' is 'mad' with a moving bandpass")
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
        from ..processing.screening import load_rules
        try:
            loaded = load_rules(scr['rules'])
        except (OSError, ValueError, TypeError, yaml.YAMLError):    # reported by check_config_files
            loaded = []
        limits = _find_keys(loaded, ('blk_sk_limit',))
        if 'blk_sk_limit' in limits and not (pp.get('block_sk') or {}).get('enabled'):
            out.append("screening rules use 'blk_sk_limit' but 'preprocess.block_sk' is disabled, "
                       "so that check is skipped")
    return out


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
    from ..processing.classification import load_catalog
    from ..processing.preprocess import preflag_ranges
    from ..observation.telescopes import check_telescope
    from ..processing.screening import load_rules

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
