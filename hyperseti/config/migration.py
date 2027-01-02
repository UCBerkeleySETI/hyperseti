"""Migration of older config layouts and expansion of shorthands (see ``migrate_config``)."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable
import warnings

from .defaults import DEFAULT_CONFIG, _deep_merge
from .schema import field_types, is_schema_node, load_config_schema, node_children
from .values import AUTO, is_auto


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
    """``pipeline.n_boxcar: N`` -> ``dedoppler.boxcar_search`` (enabled when N > 1)."""
    n = 1 if n_boxcar is None else int(n_boxcar)
    if n == 1:
        return {'enabled': False}
    return {'enabled': n > 1, 'n_trials': n}       # n < 1 stays invalid (n_trials min 1)


# Schema v1 and early schema v2 (both hyperseti 2.0.0 development) -> v2
V1_MOVES: tuple[Move, ...] = (
    Move('preprocess.noise_model', 'preprocess.normalize.method'),
    Move('preprocess.blank_edges', 'preprocess.preflag.edges'),
    Move('pipeline.n_boxcar', 'dedoppler.boxcar_search', transform=_n_boxcar_to_search,
         hint="'dedoppler.boxcar_search: {enabled, n_trials}'"),
    Move('hitsearch.boxcar_search', 'dedoppler.boxcar_search'),     # its place in early schema v2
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
    'hitsearch.boxcar_search': _expand_enable(),
    # canonical paths
    'preprocess.preflag': _expand_enable(),
    'preprocess.preflag.edges': _expand_blank_edges,
    'preprocess.dc_spike': _expand_enable(coerce=lambda v: v),     # keeps 'auto'
    'preprocess.flagging': _expand_method_step,
    'preprocess.normalize': _expand_normalize,
    'preprocess.normalize.bandpass': _expand_method_step,
    'preprocess.blank_extrema': _expand_blank_extrema,
    'preprocess.block_sk': _expand_enable(),
    'dedoppler.boxcar_search': _expand_enable(),
    'dedoppler.jetsum.lorentzian': _expand_enable(),
    'hitsearch.iterative_blanking': _expand_enable(),
    'hitsearch.comb_blanking': _expand_enable(),
    'classification': _expand_classification,
    'screening': _expand_screening,
    'output.stamps': _expand_enable(imply=False),        # stamp options alone do not enable it
}

# Steps that a mapping of any of their options enables. Setting one option by its dotted key
# does not: 'hitsearch.iterative_blanking.padding' must not switch blanking back on.
_ENABLED_BY_MAPPING = (
    'preprocess.sk_flag', 'pipeline.iterative_blanking', 'hitsearch.boxcar_search', 'preprocess.preflag',
    'preprocess.dc_spike', 'preprocess.normalize', 'preprocess.block_sk', 'dedoppler.boxcar_search',
    'dedoppler.jetsum.lorentzian', 'hitsearch.iterative_blanking', 'hitsearch.comb_blanking', 'classification',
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
