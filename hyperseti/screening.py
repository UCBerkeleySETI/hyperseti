""" Hit screening: telescope-aware RFI rules applied to hit tables

A rule set (YAML file or dict) has the form:

    name: gbt_seticore2
    telescope: GBT              # rule set only applies to this telescope (name or sigproc ID)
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
      - {name: x, f_lo: 1, f_hi: 2, telescope: ATA}   # a region may name its own telescope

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


def screen_hits(hits: pd.DataFrame, rules, telescope=None, drop: bool=False) -> pd.DataFrame:
    """ Apply a screening rule set to a hit table

    Args:
        hits (pd.DataFrame): hit table (needs f_start, drift_rate; uses f_end, hit_sk,
                             blk_sk, in_bb_segment, flag_frac if present)
        rules (dict or str): rule set, YAML path, or bundled rule set name
        telescope (str or int): observing telescope (name or sigproc ID). If None,
                                the hits' telescope_id column is used if present.
        drop (bool): if True, return only hits that pass

    Returns:
        hits (pd.DataFrame): copy with screen_pass and screen_flags columns added
    """
    rules = load_rules(rules)
    hits = hits.copy()
    n = len(hits)
    flags = np.zeros(n, dtype='int32')

    # Observing telescope for each hit (None if unknown)
    if telescope is not None:
        tel_ids = [telescope_id(telescope)] * n
    elif 'telescope_id' in hits.columns:
        tel_ids = [int(t) for t in hits['telescope_id'].to_numpy()]
    else:
        tel_ids = [None] * n

    # A rule set naming a telescope only applies to hits from that telescope
    applies = np.array([_applies(rules.get('telescope'), t) for t in tel_ids], dtype=bool)
    if n > 0 and not applies.any():
        logger.warning(f"screen_hits: rule set '{rules.get('name')}' is for telescope "
                       f"{rules.get('telescope')}, observation telescope_id={tel_ids[0]}: not applied")

    # Lowest frequency touched by each hit (seticore2 matches on freq_MHz1)
    f_lo_hit = hits['f_start'].to_numpy()
    if 'f_end' in hits.columns:
        f_lo_hit = np.minimum(f_lo_hit, hits['f_end'].to_numpy())
    drift = hits['drift_rate'].to_numpy()

    # Per-hit parameters: defaults, then each matching region in order
    base = dict(DEFAULT_PARAMS)
    base.update(rules.get('defaults', {}) or {})
    params = {k: np.array([base[k]] * n, dtype=object) for k in DEFAULT_PARAMS}
    special = np.zeros(n, dtype=bool)
    for reg in rules.get('regions', []) or []:
        tel = reg.get('telescope', None)
        sel = (f_lo_hit >= reg['f_lo']) & (f_lo_hit <= reg['f_hi'])
        if tel is not None:
            sel &= np.array([_applies(tel, t) for t in tel_ids], dtype=bool)
        if not sel.any():
            continue
        special |= sel
        for k in DEFAULT_PARAMS:
            if k in reg:
                params[k][sel] = reg[k]

    def _col(name):
        if name in hits.columns:
            return hits[name].to_numpy()
        return None

    def _limit(name):
        v = params[name]
        has = np.array([x is not None for x in v], dtype=bool)
        return has, np.array([np.inf if x is None else x for x in v], dtype='float64')

    flags[params['reject'].astype(bool)] |= SCREEN_FLAGS['region_reject']

    blk = _col('blk_sk')
    has, lim = _limit('blk_sk_limit')
    if blk is not None:
        flags[has & (blk >= lim)] |= SCREEN_FLAGS['blk_sk']
    elif has.any():
        logger.debug("screen_hits: no blk_sk column, skipping block SK check")

    hsk = _col('hit_sk')
    has, lim = _limit('hit_sk_limit')
    if hsk is not None:
        flags[has & (hsk >= lim)] |= SCREEN_FLAGS['hit_sk']
    elif has.any():
        logger.debug("screen_hits: no hit_sk column, skipping hit SK check")

    in_bb = _col('in_bb_segment')
    in_bb = np.zeros(n, dtype=bool) if in_bb is None else in_bb.astype(bool)
    has_lo, lo = _limit('zero_drift_low')
    has_hi, hi = _limit('zero_drift_high')
    lo[~has_lo], hi[~has_hi] = 0.0, 0.0
    veto = (in_bb | special) & (has_lo | has_hi) & (drift > lo) & (drift < hi)
    flags[veto] |= SCREEN_FLAGS['zero_drift_bb']

    dz = params['drop_zero_drift'].astype(bool)
    tol = params['zero_drift_tol'].astype('float64')
    flags[dz & (np.abs(drift) < tol)] |= SCREEN_FLAGS['zero_drift']

    ff = _col('flag_frac')
    has, lim = _limit('max_flag_frac')
    if ff is not None:
        flags[has & (ff > lim)] |= SCREEN_FLAGS['flag_frac']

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
