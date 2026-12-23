""" Hit screening: telescope-aware RFI rules applied to hit tables

A rule set (YAML file or dict) has the form:

    name: gbt_seticore2
    telescope: GBT              # rule set only applies to this telescope (name, sigproc ID, or list)
    defaults:                   # parameters applied to every hit
      blk_sk_limit: 2.0         #   reject if blk_sk >= limit
      hit_sk_limit: 15.0        #   reject if hit_sk >= limit
      zero_drift_low: -0.1      #   zero-drift veto range (Hz/s), applied in broadband
      zero_drift_high: 0.1      #   segments and inside any matching region
      drop_zero_drift: false    #   reject |drift_rate| < zero_drift_tol everywhere (bliss)
      zero_drift_tol: 1.0e-6
      max_flag_frac: null       #   reject if flag_frac > value (bliss-style flag counts)
    regions:                    # frequency ranges (MHz, inclusive, on lowest hit frequency)
      - {name: blc47, f_lo: 790, f_hi: 880, hit_sk_limit: 3.0}
      - {name: bad, f_lo: 2245, f_hi: 2255, reject: true}
      - {name: x, f_lo: 1, f_hi: 2, telescope: GBT}   # regions may also restrict by telescope
                                                       # (omitting top-level telescope lets multi-telescope
                                                       # rule sets apply different regions per telescope)
    multibeam:                  # optional, for multi-beam hit tables (see multibeam_coincidence)
      min_beams: 3              #   reject if seen in >= min_beams beams at the same frequency/drift
      freq_tol_hz: 10.0         #   |f_start difference| tolerance (Hz)
      drift_tol: 0.05           #   |drift_rate difference| tolerance (Hz/s)
      min_snr_contrast: null    #   reject if snr < min_snr_contrast * max S/N in another beam
      group_by: null            #   column(s) separating observations in a combined table

Matching regions override the defaults in file order, so list specific sub-ranges
after the wider range they sit in. Rule sets shipped with hyperseti are in
hyperseti/rules/ and can be given by name (e.g. 'gbt_seticore2'). A list of rule sets
applies each one and combines their flags (e.g. ['gbt_seticore2', 'multibeam']).

The multibeam checks look across hits rather than at one hit: a signal from a point on
the sky is strongest in the beam pointing at it, while interference entering through
the sidelobes appears in many beams at the same frequency and drift rate.

screen_hits() adds:
    screen_pass (bool): hit passed every rule
    screen_flags (int32): bitmask of failed checks (see SCREEN_FLAGS)
    mb_n_beams, mb_snr_contrast: only when the rule set has a multibeam section
"""
import re
import os
import yaml
import numpy as np
import pandas as pd

from .coarse_channel import telescope_id
from .log import get_logger
logger = get_logger('hyperseti.screening')

RULES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rules')

# Bit values for screen_flags
SCREEN_FLAGS = {
    'region_reject': 1,      # hit lies in a region marked reject: true
    'blk_sk':        2,      # block SK of hit's subband >= blk_sk_limit
    'zero_drift_bb': 4,      # near-zero drift in broadband segment / special region
    'hit_sk':        8,      # SK along drift path >= hit_sk_limit
    'zero_drift':    16,     # |drift_rate| < zero_drift_tol (drop_zero_drift)
    'flag_frac':     32,     # fraction of path on flagged channels > max_flag_frac
    'multibeam':     64,     # same frequency and drift detected in >= min_beams beams
    'beam_contrast': 128,    # S/N not >= min_snr_contrast x S/N in every other beam
}

MULTIBEAM_DEFAULTS = {
    'min_beams': None,
    'freq_tol_hz': 10.0,
    'drift_tol': 0.05,
    'min_snr_contrast': None,
    'group_by': None,
}

DEFAULT_PARAMS = {
    'blk_sk_limit': None,
    'hit_sk_limit': None,
    'zero_drift_low': None,
    'zero_drift_high': None,
    'drop_zero_drift': False,
    'zero_drift_tol': 1e-6,
    'max_flag_frac': None,
    'reject': False,
}

_FLOAT_PARAMS = (
    'blk_sk_limit',
    'hit_sk_limit',
    'zero_drift_low',
    'zero_drift_high',
    'zero_drift_tol',
    'max_flag_frac',
)
_BOOL_PARAMS = ('drop_zero_drift', 'reject')


# Keys a rule set and a region may hold
_RULE_SET_KEYS = {'name', 'telescope', 'defaults', 'regions', 'multibeam', 'description'}
_REGION_KEYS = {*DEFAULT_PARAMS, 'name', 'telescope', 'f_lo', 'f_hi'}


def check_telescope(tel) -> None:
    """ Check a telescope name, sigproc ID, or list of these

    Args:
        tel (str, int, list, tuple or None): telescope(s) as given in a rule set, a carrier
            catalog or the config. None is allowed.

    Raises:
        ValueError: If a name is not in coarse_channel.TELESCOPE_IDS.
    """
    for t in tel if isinstance(tel, (list, tuple)) else [tel]:
        _parse_tel_id(t)


def _multibeam_params(mb: dict | None) -> dict:
    """ A rule set's multibeam section with defaults filled in (ValueError if it is invalid) """
    if mb is not None and not isinstance(mb, dict):
        raise ValueError(f"multibeam section must be a mapping, got {type(mb).__name__}")
    params = {**MULTIBEAM_DEFAULTS, **(mb or {})}
    unknown = set(params) - set(MULTIBEAM_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown multibeam rule parameters {sorted(unknown)} "
                         f"(known: {sorted(MULTIBEAM_DEFAULTS)})")
    if params['min_beams'] is not None and int(params['min_beams']) < 2:
        raise ValueError("multibeam min_beams must be >= 2")
    return params


def _check_rule_set(rules: object, source: str) -> dict:
    """ Return a rule set after checking its structure; ``source`` names it in errors """
    if not isinstance(rules, dict):
        raise ValueError(f"{source} must be a mapping, got {type(rules).__name__}")
    unknown = set(rules) - _RULE_SET_KEYS
    if unknown:
        logger.warning(f"{source}: ignoring unknown key(s) {sorted(map(str, unknown))} "
                       f"(known: {sorted(_RULE_SET_KEYS)})")
    if not isinstance(rules.get('defaults') or {}, dict):
        raise ValueError(f"{source}: defaults must be a mapping")
    regions = rules.get('regions') or []
    if not isinstance(regions, (list, tuple)):
        raise ValueError(f"{source}: regions must be a list")
    for reg in regions:
        if not isinstance(reg, dict) or reg.get('f_lo') is None or reg.get('f_hi') is None:
            raise ValueError(f"{source}: a region needs f_lo and f_hi (MHz), got {reg!r}")
        check_telescope(reg.get('telescope'))
    check_telescope(rules.get('telescope'))
    _multibeam_params(rules.get('multibeam'))
    return rules


def load_rules(rules: dict | str | os.PathLike | list | tuple) -> dict | list[dict]:
    """ Load a rule set from a dict, a YAML file path, or the name of a bundled rule set

    Args:
        rules (dict, str, PathLike, list or tuple): a rule set dict (returned as is), a
            path to a YAML file, the name of a rule set in RULES_DIR (with or without
            ``.yaml``), or a list / tuple of any of these.

    Returns:
        dict or list of dict: the rule set, or a list of rule sets for list input.

    Raises:
        FileNotFoundError: If a path or name matches neither an existing file nor a
            bundled rule set.
        ValueError: If a rule set is not a mapping, or has an invalid region, multibeam
            section or telescope.
    """
    if isinstance(rules, dict):
        return _check_rule_set(rules, f"Rule set '{rules.get('name', 'rules')}'")
    if isinstance(rules, (list, tuple)):
        return [load_rules(r) for r in rules]
    path = os.fspath(rules)
    if not os.path.isfile(path):
        path = os.path.join(RULES_DIR, path if path.endswith('.yaml') else path + '.yaml')
    if not os.path.isfile(path):
        bundled = sorted(f[:-5] for f in os.listdir(RULES_DIR) if f.endswith('.yaml'))
        raise FileNotFoundError(f"Rule set '{rules}' not found (bundled: {bundled})")
    with open(path) as fh:
        return _check_rule_set(yaml.safe_load(fh), f"Rule set '{rules}'")


def _parse_tel_id(t) -> int | None:
    """Parse a telescope name or sigproc ID into an int ID, or None if missing (None, NaN or blank)."""
    if t is None or pd.isna(t) or (isinstance(t, str) and not t.strip()):
        return None
    return telescope_id(t)


def _extract_tel_ids(hits: pd.DataFrame, telescope, n: int) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Extract per-hit integer telescope IDs, validity mask, and first valid ID."""
    if telescope is not None:
        tid = _parse_tel_id(telescope)
        if tid is None:
            return np.full(n, -1, dtype='int64'), np.zeros(n, dtype=bool), None
        return np.full(n, tid, dtype='int64'), np.ones(n, dtype=bool), tid

    if 'telescope_id' in hits.columns:
        col = hits['telescope_id']
        if pd.api.types.is_integer_dtype(col.dtype) and not col.isna().any():
            tel_ids_arr = col.to_numpy(dtype='int64')
            tel_valid = np.ones(n, dtype=bool)
            first_tid = int(tel_ids_arr[0]) if n > 0 else None
            return tel_ids_arr, tel_valid, first_tid

        tel_ids_arr = np.full(n, -1, dtype='int64')
        tel_valid = np.zeros(n, dtype=bool)
        cache = {}
        raw = col.to_numpy()
        for idx in range(n):
            val = raw[idx]
            try:
                if val in cache:
                    parsed = cache[val]
                else:
                    parsed = _parse_tel_id(val)
                    cache[val] = parsed
            except TypeError:
                parsed = _parse_tel_id(val)
            if parsed is not None:
                tel_ids_arr[idx] = parsed
                tel_valid[idx] = True
        valid_idx = np.flatnonzero(tel_valid)
        first_tid = int(tel_ids_arr[valid_idx[0]]) if valid_idx.size else None
        return tel_ids_arr, tel_valid, first_tid

    return np.full(n, -1, dtype='int64'), np.zeros(n, dtype=bool), None


def _applies_mask(tel, tel_ids_arr: np.ndarray, tel_valid: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of hits whose telescope matches ``tel``."""
    if tel is None:
        return np.ones(n, dtype=bool)
    tels = tel if isinstance(tel, (list, tuple)) else [tel]
    allowed = [parsed for t in tels if (parsed := _parse_tel_id(t)) is not None]
    if not allowed:
        return np.zeros(n, dtype=bool)
    return tel_valid & np.isin(tel_ids_arr, allowed)


_PATH_SNR_RE = re.compile(r'^b(\d+)_path_snr$')


def multibeam_coincidence(hits: pd.DataFrame, freq_tol_hz: float = 10.0, drift_tol: float = 0.05,
                          group_by: str | list[str] | None = None,
                          chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """ Count the beams each hit is seen in, and its S/N contrast against the other beams

    Two hits coincide if |f_start_i - f_start_j| <= freq_tol_hz and
    |drift_rate_i - drift_rate_j| <= drift_tol (and they share the group_by values).

    Args:
        hits (pd.DataFrame): hit table with f_start (MHz), drift_rate, snr and beam_idx
        freq_tol_hz (float): frequency tolerance (Hz)
        drift_tol (float): drift rate tolerance (Hz/s)
        group_by (str or list): columns that separate observations in a combined table
            (None: the whole table is one observation)
        chunk (int): hits processed per batch (bounds memory)

    Returns:
        (np.ndarray, np.ndarray): (n_beams, snr_contrast), where

        n_beams (np.ndarray of int): number of distinct beams (including the hit's own) with
            a coinciding hit; 1 for a hit seen in one beam only
        snr_contrast (np.ndarray of float): snr / (largest S/N of a coinciding hit in another
            beam); inf if there is none. If the table has per-beam path S/N columns
            b{k}_path_snr (S/N along the hit's drift path in beam k), those are used
            instead: b{beam}_path_snr / max over k != beam of b{k}_path_snr.
    """
    n = len(hits)
    n_beams = np.ones(n, dtype='int64')
    contrast = np.full(n, np.inf)
    if n == 0:
        return n_beams, contrast
    f = hits['f_start'].to_numpy(dtype='float64')
    d = hits['drift_rate'].to_numpy(dtype='float64')
    s = hits['snr'].to_numpy(dtype='float64')
    b = hits['beam_idx'].to_numpy(dtype='int64') if 'beam_idx' in hits.columns else np.zeros(n, 'int64')
    _, b_inv = np.unique(b, return_inverse=True)
    nb_key = int(b_inv.max()) + 1 if n else 1
    tol_mhz = float(freq_tol_hz) / 1e6

    if group_by is None:
        groups = [np.arange(n)]
    else:
        groups = list(hits.reset_index(drop=True).groupby(group_by, sort=False).indices.values())

    for idx in groups:
        valid = np.isfinite(f[idx]) & np.isfinite(d[idx])
        idx_v = idx[valid]
        if idx_v.size == 0:
            continue
        order = idx_v[np.argsort(f[idx_v], kind='stable')]
        fs = f[order]
        lo = np.searchsorted(fs, fs - tol_mhz, side='left')
        hi = np.searchsorted(fs, fs + tol_mhz, side='right')
        for start in range(0, len(order), chunk):
            stop = min(start + chunk, len(order))
            cnt = hi[start:stop] - lo[start:stop]
            ii = np.repeat(np.arange(start, stop), cnt)                 # positions in 'order'
            first = np.repeat(np.cumsum(cnt) - cnt, cnt)
            jj = np.arange(cnt.sum()) - first + np.repeat(lo[start:stop], cnt)
            gi, gj = order[ii], order[jj]                                # rows in hits
            keep = np.abs(d[gi] - d[gj]) <= drift_tol
            gi, gj = gi[keep], gj[keep]
            ii_loc = ii[keep] - start
            # Distinct beams per hit
            pair = np.unique(ii_loc * nb_key + b_inv[gj])
            chunk_beams = np.zeros(stop - start, dtype='int64')
            np.add.at(chunk_beams, pair // nb_key, 1)
            sel = order[start:stop]
            n_beams[sel] = np.maximum(chunk_beams, 1)
            # Strongest coinciding hit in another beam
            other = (b[gj] != b[gi]) & np.isfinite(s[gj])
            chunk_best = np.zeros(stop - start, dtype='float64')
            np.maximum.at(chunk_best, ii_loc[other], s[gj[other]])
            has = chunk_best > 0
            contrast[sel[has]] = s[sel[has]] / chunk_best[has]

    # Per-beam path S/N columns, if the pipeline provided them, give a direct contrast
    path_cols = {int(m.group(1)): c for c in hits.columns if (m := _PATH_SNR_RE.match(str(c)))}
    if len(path_cols) > 1:
        beams = sorted(path_cols)
        p = np.stack([hits[path_cols[k]].to_numpy(dtype='float64') for k in beams], axis=1)   # (n, K)
        col_of = {k: j for j, k in enumerate(beams)}
        own_j = np.array([col_of.get(int(bb), -1) for bb in b])
        ok = own_j >= 0
        own = np.where(ok, p[np.arange(n), np.clip(own_j, 0, None)], s)
        others = p.copy()
        others[np.arange(n)[ok], own_j[ok]] = np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            mx = np.nanmax(np.where(np.isnan(others), -np.inf, others), axis=1)
            path_contrast = np.where(ok & np.isfinite(mx) & (mx > 0), own / mx, np.inf)
            contrast = np.where(ok, path_contrast, contrast)
    return n_beams, contrast


def _apply_multibeam(hits: pd.DataFrame, mb: dict, flags: np.ndarray) -> None:
    """ Multibeam checks from a rule set's multibeam section; adds ``mb_*`` columns, sets flags bits in place """
    cfg = _multibeam_params(mb)
    n_beams, contrast = multibeam_coincidence(hits, float(cfg['freq_tol_hz']), float(cfg['drift_tol']),
                                              group_by=cfg['group_by'])
    hits['mb_n_beams'] = n_beams
    hits['mb_snr_contrast'] = contrast
    if cfg['min_beams'] is not None:
        flags[n_beams >= int(cfg['min_beams'])] |= SCREEN_FLAGS['multibeam']
    if cfg['min_snr_contrast'] is not None:
        flags[contrast < float(cfg['min_snr_contrast'])] |= SCREEN_FLAGS['beam_contrast']


def _region_params(rules: dict, f_lo_hit: np.ndarray, tel_ids_arr: np.ndarray,
                   tel_valid: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """ Rule parameters for each hit: the defaults, overridden by matching regions in file order

    Args:
        rules (dict): rule set.
        f_lo_hit (np.ndarray): lowest frequency touched by each hit (MHz).
        tel_ids_arr (np.ndarray): telescope ID of each hit.
        tel_valid (np.ndarray): False where the telescope is unknown.

    Returns:
        (params, in_region): one array per parameter in DEFAULT_PARAMS (NaN where a float
        parameter is unset), and a mask of the hits that lie in any region.
    """
    n = len(f_lo_hit)
    defaults = rules.get('defaults') or {}
    unknown = set(defaults) - set(DEFAULT_PARAMS)
    if unknown:
        logger.warning(f"screen_hits: ignoring unknown rule defaults key(s) {sorted(unknown)}")
    base = {**DEFAULT_PARAMS, **defaults}
    params = {k: np.full(n, np.nan if base[k] is None else float(base[k])) for k in _FLOAT_PARAMS}
    params.update({k: np.full(n, bool(base[k])) for k in _BOOL_PARAMS})

    in_region = np.zeros(n, dtype=bool)
    for reg in rules.get('regions') or []:
        unknown = set(reg) - _REGION_KEYS
        if unknown:
            logger.warning(f"screen_hits: ignoring unknown region key(s) {sorted(unknown)} "
                           f"in region {reg.get('name', '<unnamed>')}")
        sel = (f_lo_hit >= reg['f_lo']) & (f_lo_hit <= reg['f_hi'])
        if reg.get('telescope') is not None:
            sel &= _applies_mask(reg['telescope'], tel_ids_arr, tel_valid, n)
        in_region |= sel
        for k in _FLOAT_PARAMS:
            if k in reg:
                params[k][sel] = np.nan if reg[k] is None else float(reg[k])
        for k in _BOOL_PARAMS:
            if k in reg:
                params[k][sel] = bool(reg[k])
    return params, in_region


def screen_hits(
    hits: pd.DataFrame,
    rules: dict | str | os.PathLike | list,
    telescope: str | int | None = None,
    drop: bool = False,
    reject_nan: bool = True,
) -> pd.DataFrame:
    """ Apply a screening rule set to a hit table

    Args:
        hits (pd.DataFrame): hit table (needs f_start, drift_rate; uses f_end, hit_sk,
                             blk_sk, in_bb_segment, flag_frac if present)
        rules (dict, str or list): rule set, YAML path, or bundled rule set name, or a
            list of these (see load_rules)
        telescope (str or int): observing telescope (name or sigproc ID). If None,
                                the hits' telescope_id column is used if present.
        drop (bool): if True, return only hits that pass
        reject_nan (bool): if True (default), treat NaN values in blk_sk, hit_sk, or
                           flag_frac as failing when a limit is configured.

    Rules may be a list of rule sets: each is applied and the flags are combined.

    Returns:
        hits (pd.DataFrame): copy with screen_pass and screen_flags columns added
                             (and mb_n_beams, mb_snr_contrast if a multibeam section is used)

    Raises:
        FileNotFoundError: If a rule set cannot be found (see load_rules).
        ValueError: If a rule set is invalid (see load_rules) or a telescope name is unknown.
    """
    rules = load_rules(rules)
    if isinstance(rules, list):
        out = hits.copy()
        flags = np.zeros(len(out), dtype='int32')
        for r in rules:
            res = screen_hits(out, r, telescope=telescope, drop=False, reject_nan=reject_nan)
            flags |= res['screen_flags'].to_numpy(dtype='int32')
            for c in ('mb_n_beams', 'mb_snr_contrast'):
                if c in res.columns:
                    out[c] = res[c].to_numpy()
        out['screen_pass'] = flags == 0
        out['screen_flags'] = flags
        if drop:
            out = out[out['screen_pass']]
        return out
    hits = hits.copy()
    n = len(hits)
    flags = np.zeros(n, dtype='int32')

    # Observing telescope for each hit (-1 / tel_valid=False if unknown)
    tel_ids_arr, tel_valid, first_tid = _extract_tel_ids(hits, telescope, n)

    # A rule set naming a telescope only applies to hits from that telescope
    applies = _applies_mask(rules.get('telescope'), tel_ids_arr, tel_valid, n)
    if n > 0 and not applies.any():
        logger.warning(f"screen_hits: rule set '{rules.get('name')}' is for telescope "
                       f"{rules.get('telescope')}, observation telescope_id={first_tid}: not applied")

    # Lowest frequency touched by each hit (seticore2 matches on freq_MHz1)
    f_lo_hit = hits['f_start'].to_numpy(dtype='float64')
    if 'f_end' in hits.columns:
        f_lo_hit = np.minimum(f_lo_hit, hits['f_end'].to_numpy(dtype='float64'))
    drift = hits['drift_rate'].to_numpy(dtype='float64')

    params, special = _region_params(rules, f_lo_hit, tel_ids_arr, tel_valid)

    def _limit(name):
        """(set, limit) for a per-hit parameter: set is False and limit inf where it is None."""
        v = params[name]
        has = ~np.isnan(v)
        return has, np.where(has, v, np.inf)

    def _check_limit(column, limit, flag, inclusive=True):
        """Set ``flag`` where ``column`` reaches (or, if not inclusive, exceeds) its limit."""
        has, lim = _limit(limit)
        if column not in hits.columns:
            if n > 0 and has.any():
                logger.warning(f"screen_hits: no {column} column, skipping {limit} check")
            return
        values = hits[column].to_numpy(dtype='float64')
        bad = has & ((values >= lim) if inclusive else (values > lim))
        if reject_nan:
            bad |= has & np.isnan(values)
        flags[bad] |= SCREEN_FLAGS[flag]

    flags[params['reject']] |= SCREEN_FLAGS['region_reject']
    _check_limit('blk_sk', 'blk_sk_limit', 'blk_sk')
    _check_limit('hit_sk', 'hit_sk_limit', 'hit_sk')
    _check_limit('flag_frac', 'max_flag_frac', 'flag_frac', inclusive=False)

    has_bb_col = 'in_bb_segment' in hits.columns
    # Tables without block_sk leave NaN here when combined with ones that have it: not flagged
    in_bb = hits['in_bb_segment'].eq(True).fillna(False).to_numpy(dtype=bool) if has_bb_col else np.zeros(n, dtype=bool)
    has_lo, lo = _limit('zero_drift_low')
    has_hi, hi = _limit('zero_drift_high')
    if not has_bb_col and n > 0 and (has_lo | has_hi).any():
        logger.warning("screen_hits: no in_bb_segment column, skipping broadband zero-drift check")
    lo_val = np.where(has_lo, lo, 0.0)
    hi_val = np.where(has_hi, hi, 0.0)
    above_lo = np.where(has_lo, drift > lo_val, drift >= 0.0)
    below_hi = np.where(has_hi, drift < hi_val, drift <= 0.0)
    veto = (in_bb | special) & (has_lo | has_hi) & above_lo & below_hi
    flags[veto] |= SCREEN_FLAGS['zero_drift_bb']

    dz = params['drop_zero_drift']
    tol_raw = params['zero_drift_tol']
    tol = np.where(np.isnan(tol_raw), DEFAULT_PARAMS['zero_drift_tol'], tol_raw)
    flags[dz & (np.abs(drift) < tol)] |= SCREEN_FLAGS['zero_drift']

    if rules.get('multibeam', None) is not None and n > 0 and applies.any():
        if applies.all():
            _apply_multibeam(hits, rules['multibeam'], flags)
        else:
            sub_hits = hits.loc[applies].copy()
            sub_flags = flags[applies].copy()
            _apply_multibeam(sub_hits, rules['multibeam'], sub_flags)
            flags[applies] = sub_flags
            hits['mb_n_beams'] = np.ones(n, dtype='int64')
            hits['mb_snr_contrast'] = np.full(n, np.inf)
            hits.loc[applies, 'mb_n_beams'] = sub_hits['mb_n_beams'].to_numpy()
            hits.loc[applies, 'mb_snr_contrast'] = sub_hits['mb_snr_contrast'].to_numpy()

    flags[~applies] = 0
    hits['screen_pass'] = flags == 0
    hits['screen_flags'] = flags
    logger.info(f"screen_hits ({rules.get('name', 'rules')}): {int((flags == 0).sum())}/{n} hits pass")
    if drop:
        hits = hits[hits['screen_pass']]
    return hits


def describe_flags(flags: int) -> list[str]:
    """ Names of the checks a screen_flags value failed

    Args:
        flags (int): a screen_flags bitmask (see SCREEN_FLAGS).

    Returns:
        list of str: SCREEN_FLAGS keys whose bits are set, in SCREEN_FLAGS order.
    """
    return [k for k, v in SCREEN_FLAGS.items() if flags & v]
