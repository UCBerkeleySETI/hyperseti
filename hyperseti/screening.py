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

Matching regions override the defaults in file order, so list specific sub-ranges
after the wider range they sit in. Rule sets shipped with hyperseti are in
hyperseti/rules/ and can be given by name (e.g. 'gbt_seticore2').

screen_hits() adds:
    screen_pass (bool): hit passed every rule
    screen_flags (int32): bitmask of failed checks (see SCREEN_FLAGS)
"""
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


def load_rules(rules) -> dict:
    """ Load a rule set from a dict, a YAML file path, or the name of a bundled rule set """
    if isinstance(rules, dict):
        return rules
    path = rules
    if not os.path.exists(path):
        path = os.path.join(RULES_DIR, rules if rules.endswith('.yaml') else rules + '.yaml')
    if not os.path.exists(path):
        bundled = sorted(f[:-5] for f in os.listdir(RULES_DIR) if f.endswith('.yaml'))
        raise FileNotFoundError(f"Rule set '{rules}' not found (bundled: {bundled})")
    with open(path) as fh:
        return yaml.safe_load(fh)


def _applies(tel, obs_tel_id) -> bool:
    """ True if a rule's telescope matches the observation (rules without one always apply) """
    if tel is None:
        return True
    if obs_tel_id is None:
        return False
    tels = tel if isinstance(tel, (list, tuple)) else [tel]
    return any(telescope_id(t) == obs_tel_id for t in tels)


def _parse_tel_id(t):
    """Parse a telescope name or sigproc ID into an int ID, or None if missing/NaN."""
    if t is None:
        return None
    try:
        if pd.isna(t):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(t, (float, np.floating)):
        if float(t).is_integer():
            return int(t)
        raise ValueError(f"Unknown telescope '{t}'")
    if isinstance(t, str):
        s = t.strip()
        if not s:
            return None
        if s.lstrip('+-').isdigit():
            return int(s)
    return telescope_id(t)


def _extract_tel_ids(hits: pd.DataFrame, telescope, n: int):
    """Extract per-hit integer telescope IDs, validity mask, and first valid ID."""
    if telescope is not None:
        tid = _parse_tel_id(telescope)
        if tid is None:
            return np.full(n, -1, dtype='int64'), np.zeros(n, dtype=bool), None
        return np.full(n, tid, dtype='int64'), np.ones(n, dtype=bool), tid

    if 'telescope_id' in hits.columns:
        col = hits['telescope_id']
        if np.issubdtype(col.dtype, np.integer):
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
        first_tid = int(tel_ids_arr[0]) if (n > 0 and tel_valid[0]) else None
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


def screen_hits(
    hits: pd.DataFrame,
    rules,
    telescope=None,
    drop: bool = False,
    reject_nan: bool = True,
) -> pd.DataFrame:
    """ Apply a screening rule set to a hit table

    Args:
        hits (pd.DataFrame): hit table (needs f_start, drift_rate; uses f_end, hit_sk,
                             blk_sk, in_bb_segment, flag_frac if present)
        rules (dict or str): rule set, YAML path, or bundled rule set name
        telescope (str or int): observing telescope (name or sigproc ID). If None,
                                the hits' telescope_id column is used if present.
        drop (bool): if True, return only hits that pass
        reject_nan (bool): if True (default), treat NaN values in blk_sk, hit_sk, or
                           flag_frac as failing when a limit is configured.

    Returns:
        hits (pd.DataFrame): copy with screen_pass and screen_flags columns added
    """
    rules = load_rules(rules)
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

    # Per-hit parameters: typed vectors initialized from defaults, then matching regions in order
    base = dict(DEFAULT_PARAMS)
    base.update(rules.get('defaults', {}) or {})
    params = {}
    for k in _FLOAT_PARAMS:
        val = np.nan if base[k] is None else float(base[k])
        params[k] = np.full(n, val, dtype='float64')
    for k in _BOOL_PARAMS:
        params[k] = np.full(n, bool(base[k]), dtype=bool)

    special = np.zeros(n, dtype=bool)
    for reg in rules.get('regions', []) or []:
        tel = reg.get('telescope', None)
        sel = (f_lo_hit >= reg['f_lo']) & (f_lo_hit <= reg['f_hi'])
        if tel is not None:
            sel &= _applies_mask(tel, tel_ids_arr, tel_valid, n)
        if not sel.any():
            continue
        special |= sel
        for k in _FLOAT_PARAMS:
            if k in reg:
                params[k][sel] = np.nan if reg[k] is None else float(reg[k])
        for k in _BOOL_PARAMS:
            if k in reg:
                params[k][sel] = bool(reg[k])

    def _col(name):
        if name in hits.columns:
            return hits[name].to_numpy(dtype='float64')
        return None

    def _limit(name):
        v = params[name]
        has = ~np.isnan(v)
        return has, np.where(has, v, np.inf)

    flags[params['reject']] |= SCREEN_FLAGS['region_reject']

    blk = _col('blk_sk')
    has, lim = _limit('blk_sk_limit')
    if blk is not None:
        bad = has & (blk >= lim)
        if reject_nan:
            bad |= has & np.isnan(blk)
        flags[bad] |= SCREEN_FLAGS['blk_sk']
    elif has.any():
        logger.debug("screen_hits: no blk_sk column, skipping block SK check")

    hsk = _col('hit_sk')
    has, lim = _limit('hit_sk_limit')
    if hsk is not None:
        bad = has & (hsk >= lim)
        if reject_nan:
            bad |= has & np.isnan(hsk)
        flags[bad] |= SCREEN_FLAGS['hit_sk']
    elif has.any():
        logger.debug("screen_hits: no hit_sk column, skipping hit SK check")

    in_bb = hits['in_bb_segment'].to_numpy(dtype=bool) if 'in_bb_segment' in hits.columns else np.zeros(n, dtype=bool)
    has_lo, lo = _limit('zero_drift_low')
    has_hi, hi = _limit('zero_drift_high')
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

    ff = _col('flag_frac')
    has, lim = _limit('max_flag_frac')
    if ff is not None:
        bad = has & (ff > lim)
        if reject_nan:
            bad |= has & np.isnan(ff)
        flags[bad] |= SCREEN_FLAGS['flag_frac']

    flags[~applies] = 0
    hits['screen_pass'] = flags == 0
    hits['screen_flags'] = flags
    logger.info(f"screen_hits ({rules.get('name', 'rules')}): {int((flags == 0).sum())}/{n} hits pass")
    if drop:
        hits = hits[hits['screen_pass']]
    return hits


def describe_flags(flags: int) -> list:
    """ Names of the checks a screen_flags value failed """
    return [k for k, v in SCREEN_FLAGS.items() if flags & v]
